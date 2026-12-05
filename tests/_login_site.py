"""A small local site with logins, for the site-login tests and the live run.

One server per loopback address, all on one port, so each address is its own
"site" (the session and credential stores key on the host, not the port):

* ``one``      one page: user name and password in one form.
* ``two``      two steps: the user name page, then the password page.
* ``totp``     one page, then a one-time-code page.
* ``captcha``  one page; the submit is answered with a "confirm it is you" page.

Every site has ``/`` (a home page with a "Sign in" link), ``/login``,
``/members`` (redirects to ``/login`` when logged out) and ``/logout``.
``Site.expire()`` ends every session on the server, which is what a session
cookie that expired looks like from outside. ``Site.posts`` counts password
submissions, so a test can prove a password was sent exactly once.
"""

from __future__ import annotations

import html
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from searchio.net import credstore

MEMBERS_MARK = "MEMBERS-ONLY-CONTENT-4242"
FILLER = " ".join(f"Line {i} of the members area report, with enough words to read as a page."
                  for i in range(40))


def _page(title: str, body: str) -> bytes:
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"</head><body><h1>{html.escape(title)}</h1>{body}</body></html>").encode()


class Site:
    """One site: a mode, one account, and the sessions it has given out."""

    def __init__(self, mode: str, username: str, password: str, totp_secret: str = "") -> None:
        self.mode = mode
        self.username = username
        self.password = password
        self.totp_secret = totp_secret
        self.sessions: set[str] = set()
        self.pending: dict[str, str] = {}   # two-step / totp: token -> stage
        self.posts = 0                      # password submissions seen
        self.user_posts = 0
        self.otp_posts = 0
        self.lock = threading.Lock()
        self.host = ""
        self.port = 0

    @property
    def base(self) -> str:
        return f"http://{self.host}:{self.port}"

    def expire(self) -> None:
        with self.lock:
            self.sessions.clear()

    # -- pages ----------------------------------------------------------------

    def login_form(self, error: str = "") -> bytes:
        err = f"<p class='error' role='alert'>{html.escape(error)}</p>" if error else ""
        if self.mode == "two":
            return _page("Sign in", err + (
                "<form method='post' action='/login'>"
                "<label for='u'>Email</label><input id='u' name='username' type='email' required>"
                "<button type='submit'>Next</button></form>"))
        return _page("Sign in", err + (
            "<form method='post' action='/login'>"
            "<label for='u'>Email</label><input id='u' name='username' type='email' required>"
            "<label for='p'>Password</label><input id='p' name='password' type='password' required>"
            "<button type='submit'>Sign in</button></form>"))

    def password_form(self, error: str = "") -> bytes:
        err = f"<p class='error' role='alert'>{html.escape(error)}</p>" if error else ""
        return _page("Enter your password", err + (
            "<form method='post' action='/login/password'>"
            "<label for='p'>Password</label><input id='p' name='password' type='password' required>"
            "<button type='submit'>Sign in</button></form>"))

    def otp_form(self, error: str = "") -> bytes:
        err = f"<p class='error' role='alert'>{html.escape(error)}</p>" if error else ""
        return _page("Two-step verification", err + (
            "<p>Enter the code from your authenticator app.</p>"
            "<form method='post' action='/login/totp'>"
            "<label for='c'>Code</label>"
            "<input id='c' name='otp' type='text' inputmode='numeric' autocomplete='one-time-code' required>"
            "<button type='submit'>Verify</button></form>"))


class _Handler(BaseHTTPRequestHandler):
    site: Site  # set per server class
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:  # quiet
        pass

    # -- helpers --------------------------------------------------------------

    def _cookies(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for part in (self.headers.get("Cookie") or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k:
                out[k] = v
        return out

    def _send(self, status: int, body: bytes = b"", headers: list[tuple[str, str]] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in headers or []:
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _redirect(self, to: str, headers: list[tuple[str, str]] | None = None) -> None:
        self._send(302, b"", [("Location", to)] + (headers or []))

    def _form(self) -> dict[str, str]:
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n).decode("utf-8", "replace") if n else ""
        return {k: v[0] for k, v in parse_qs(raw, keep_blank_values=True).items()}

    def _signed_in(self) -> bool:
        sid = self._cookies().get("sid", "")
        with self.site.lock:
            return bool(sid) and sid in self.site.sessions

    def _grant(self) -> None:
        sid = secrets.token_hex(12)
        with self.site.lock:
            self.site.sessions.add(sid)
        self._redirect("/members", [("Set-Cookie", f"sid={sid}; Path=/; HttpOnly; Max-Age=86400")])

    def _stage(self, stage: str) -> tuple[str, str]:
        tok = secrets.token_hex(8)
        with self.site.lock:
            self.site.pending[tok] = stage
        return tok, f"pre={tok}; Path=/; HttpOnly"

    def _pending(self) -> str:
        with self.site.lock:
            return self.site.pending.get(self._cookies().get("pre", ""), "")

    # -- routes ---------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        site, path = self.site, urlsplit(self.path).path
        if path == "/":
            self._send(200, _page("Example club", (
                "<p>Welcome to the club. Members read the monthly report.</p>"
                "<p><a href='/login'>Sign in</a> <a href='/about'>About</a></p>"
                f"<p>{FILLER}</p>")))
        elif path == "/login":
            if self._signed_in():
                self._redirect("/members")
            else:
                self._send(200, site.login_form())
        elif path == "/login/password":
            self._send(200, site.password_form() if self._pending() in ("password", "bad")
                       else site.login_form())
        elif path == "/login/totp":
            self._send(200, site.otp_form() if self._pending() == "totp" else site.login_form())
        elif path == "/members":
            if self._signed_in():
                self._send(200, _page("Members area", (
                    f"<p>{MEMBERS_MARK}</p><p><a href='/logout'>Sign out</a></p><p>{FILLER}</p>")))
            else:
                self._redirect("/login")
        elif path == "/logout":
            sid = self._cookies().get("sid", "")
            with site.lock:
                site.sessions.discard(sid)
            self._redirect("/", [("Set-Cookie", "sid=; Path=/; Max-Age=0")])
        else:
            self._send(404, _page("Not found", "<p>No such page.</p>"))

    def do_POST(self) -> None:  # noqa: N802
        site, path = self.site, urlsplit(self.path).path
        form = self._form()
        if path == "/login" and site.mode == "two":
            with site.lock:
                site.user_posts += 1
            # A real site does not say the user is unknown: the password page
            # shows either way, and only a known user's password can pass.
            _, cookie = self._stage("password" if form.get("username") == site.username else "bad")
            self._redirect("/login/password", [("Set-Cookie", cookie)])
        elif path in ("/login", "/login/password"):
            with site.lock:
                site.posts += 1
            user_ok = form.get("username") == site.username if path == "/login" else self._pending() == "password"
            if not user_ok or form.get("password") != site.password:
                page = site.login_form if path == "/login" else site.password_form
                self._send(200, page("Invalid email or password."))
            elif site.mode == "captcha":
                self._send(200, _page("Security check", (
                    "<p>We noticed unusual activity. Please confirm it's you before you continue.</p>"
                    "<div class='g-recaptcha' data-sitekey='x'></div>")))
            elif site.mode == "totp":
                _, cookie = self._stage("totp")
                self._redirect("/login/totp", [("Set-Cookie", cookie)])
            else:
                self._grant()
        elif path == "/login/totp":
            with site.lock:
                site.otp_posts += 1
            now = time.time()
            good = {credstore.totp(site.totp_secret, at=now), credstore.totp(site.totp_secret, at=now - 30)}
            if self._pending() == "totp" and form.get("otp", "").strip() in good:
                self._grant()
            else:
                self._send(200, site.otp_form("That code is not right."))
        else:
            self._send(404, _page("Not found", "<p>No such page.</p>"))


class Sites:
    """The running servers. ``sites["one"].base`` is a site's URL."""

    def __init__(self, sites: dict[str, Site], port: int = 0) -> None:
        self.sites = sites
        self._servers: list[ThreadingHTTPServer] = []
        for i, (name, site) in enumerate(sites.items()):
            host = f"127.0.0.{i + 1}"
            handler = type(f"H_{name}", (_Handler,), {"site": site})
            srv = ThreadingHTTPServer((host, port), handler)
            srv.daemon_threads = True
            port = port or srv.server_address[1]
            site.host, site.port = host, srv.server_address[1]
            threading.Thread(target=srv.serve_forever, name=f"login-site-{name}", daemon=True).start()
            self._servers.append(srv)

    def __getitem__(self, name: str) -> Site:
        return self.sites[name]

    def close(self) -> None:
        for srv in self._servers:
            srv.shutdown()
            srv.server_close()
