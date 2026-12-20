"""Delegated headed login handoff (firing 40) — the agent never touches credentials.

Design 3 of the agent-driven gap designs: when a loaded session hits a
gate only a real login clears (Facebook Marketplace's silent
``feed_units: null`` is the measured case — see
:mod:`searchio.providers.facebook`), the recovery is not a scripted
credential submission. Scripted login from a fresh automation profile is
the single most reliable way to earn a checkpoint, and a checkpointed
account returns LESS than no account. So the flow is delegated and
human-executed:

1. the agent detects the gate (``session_gate == "empty_feed"`` on the
   fallback items — detection already exists in the provider);
2. :func:`request_human_login` opens a HEADED browser on the login page —
   a window a human can type into, which the engine (no rasterizer, no
   input path) deliberately is not;
3. a human logs in by hand. The poll loop watches for the session cookie;
   it never sees a password, and neither does any artifact;
4. :func:`apply_to_engine` injects the exported Playwright
   ``storage_state`` artifact into the engine/sidecar via the existing
   ``storage_state_set`` verb (cookies + per-origin localStorage) and
   optionally persists it with ``session_save``;
5. headless work resumes with a session the risk engine trusts.

The whole thing is one awaitable tool call an agent can park on: pass an
``asyncio.Event`` as ``cancel`` to abort (human walked away), and a small
``timeout_s`` for tests. The headed browser is patchright — the same
Chromium SwarmIO's sidecar drives — imported lazily so searchio's venv
keeps working without it; a missing backend raises
:class:`~searchio.errors.LoginHandoffUnavailable` with the actionable
reason instead of an import error at startup.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Protocol

from ..errors import LoginHandoffCancelled, LoginHandoffError, LoginHandoffTimeout, LoginHandoffUnavailable

DEFAULT_LOGIN_URL = "https://www.facebook.com/login"
DEFAULT_TIMEOUT_S = 300.0
DEFAULT_POLL_INTERVAL_S = 2.0
CLOSE_TIMEOUT_S = 10.0
EXPORT_TIMEOUT_S = 30.0


@dataclass
class HandoffResult:
    """What a completed handoff produced. ``state`` is the Playwright
    ``storage_state`` artifact: cookies (httpOnly included) + per-origin
    localStorage. It contains session proof, never credentials."""

    state: dict[str, Any]
    login_url: str
    elapsed_s: float

    @property
    def cookies(self) -> int:
        return len(self.state.get("cookies") or [])

    @property
    def origins(self) -> int:
        return len(self.state.get("origins") or [])


class HeadedDriver(Protocol):
    """The seam the handoff talks to. Duck-typed on purpose: tests script a
    fake (open/poll/export/close), production uses :class:`PatchrightDriver`.
    Anything with these four methods is a valid driver."""

    async def open(self, url: str) -> None: ...
    async def poll_logged_in(self) -> bool: ...
    async def export_state(self) -> dict[str, Any]: ...
    async def close(self) -> None: ...


async def request_human_login(
    *,
    driver: HeadedDriver | None = None,
    login_url: str = DEFAULT_LOGIN_URL,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
    cancel: asyncio.Event | None = None,
) -> HandoffResult:
    """Open a headed login window and wait for a human to log in by hand.

    Returns the exported session artifact once the probe cookie appears.
    Raises :class:`LoginHandoffTimeout` when nobody logged in within
    ``timeout_s``, :class:`LoginHandoffCancelled` when ``cancel`` is set,
    and always closes the browser on the way out (the window is for the
    human, not a resource to leak).
    """
    drv: HeadedDriver = driver if driver is not None else PatchrightDriver()
    started = time.monotonic()
    deadline = started + timeout_s

    def remaining() -> float:
        return max(deadline - time.monotonic(), 0.01)

    try:
        # Every driver call is bounded by the same deadline (bug 83): the
        # deadline used to bite only BETWEEN polls, so an open() on a wedged
        # browser or a poll that never returned hung the handoff forever.
        try:
            await asyncio.wait_for(drv.open(login_url), remaining())
        except asyncio.TimeoutError:
            raise LoginHandoffTimeout(
                f"login page did not open within {timeout_s:.0f}s: {login_url}"
            ) from None
        while True:
            if cancel is not None and cancel.is_set():
                raise LoginHandoffCancelled(f"login handoff cancelled at {login_url}")
            try:
                if await asyncio.wait_for(drv.poll_logged_in(), remaining()):
                    break
            except asyncio.TimeoutError:
                pass  # the deadline check below reports it
            except LoginHandoffError:
                # The driver's own verdict (the person closed the window) is
                # final: waiting out the deadline on a window that is gone
                # helps nobody.
                raise
            except Exception:
                # A probe that hiccups while the page navigates mid-login is
                # not terminal — the deadline is the only timeout that bites.
                pass
            if time.monotonic() >= deadline:
                raise LoginHandoffTimeout(
                    f"no login within {timeout_s:.0f}s of opening {login_url}"
                )
            await asyncio.sleep(min(poll_interval_s, remaining()))
        try:
            state = await asyncio.wait_for(drv.export_state(), EXPORT_TIMEOUT_S)
        except asyncio.TimeoutError:
            raise LoginHandoffError("logged in, but the session export did not "
                                    f"complete within {EXPORT_TIMEOUT_S:.0f}s") from None
        # The export is what gets injected: a state without the session
        # cookie (a race with the jar, a driver bug) is not a success.
        if cancel is not None and cancel.is_set():
            raise LoginHandoffCancelled(f"login handoff cancelled at {login_url}")
        state_ok = getattr(drv, "state_ok", None)
        # A driver without its own check still cannot call an empty export a
        # session (bug 156): no cookies is nothing to inject.
        valid = state_ok(state) if state_ok is not None else bool(
            isinstance(state, dict) and state.get("cookies"))
        if not valid:
            raise LoginHandoffError(
                "logged in, but the exported state carries no session cookie "
                "for the login host -- nothing to inject")
        return HandoffResult(
            state=state, login_url=login_url, elapsed_s=time.monotonic() - started
        )
    finally:
        try:
            # Bounded (bug 156 rider): a wedged browser used to hold the
            # handoff open long after its deadline.
            await asyncio.wait_for(drv.close(), CLOSE_TIMEOUT_S)
        except Exception:
            pass  # the window is best-effort cleanup; never mask the result


async def apply_to_engine(
    sidecar: Any,
    state: dict[str, Any],
    *,
    save_path: str = "",
    allowed_dir: str | Any = None,
) -> dict[str, Any]:
    """Inject a handoff artifact into an engine/sidecar session and resume.

    ``sidecar`` is anything with ``SidecarClient.call`` — the Rust engine
    and the patchright sidecar speak the same verb. ``storage_state_set``
    loads cookies (httpOnly included) and per-origin localStorage into the
    LIVE jar; ``session_save`` persists the artifact to disk when a path
    is given (operator-managed session files survive a sidecar restart).
    """
    target_path = save_path
    if save_path:
        if "\x00" in save_path or ".." in save_path.replace("\\", "/").split("/"):
            raise LoginHandoffError("invalid save_path: path traversal is not allowed")
        if allowed_dir is not None:
            from pathlib import Path
            base = Path(allowed_dir).expanduser().resolve()
            p = Path(save_path)
            cand = (base / p).resolve() if not p.is_absolute() else p.resolve()
            try:
                cand.relative_to(base)
            except ValueError:
                raise LoginHandoffError("invalid save_path: must stay inside allowed_dir") from None
            target_path = str(cand)
    res = await sidecar.call("storage_state_set", {"storage_state": state})
    if not res.get("ok"):
        raise LoginHandoffError(f"engine rejected the session: {res.get('error')}")
    out: dict[str, Any] = {"applied": res, "saved": None}
    if target_path:
        saved = await sidecar.call("session_save", {"path": target_path})
        if not saved.get("ok"):
            raise LoginHandoffError(f"session did not persist: {saved.get('error')}")
        out["saved"] = saved
    return out


def empty_feed_gated(items: Any) -> bool:
    """Whether a search result set carries the silent empty-feed gate tag.

    Accepts provider ``Item`` models (``it.meta``) and plain dicts
    (``it["meta"]``) so an agent working over raw envelopes can use it too.
    """
    for it in items or []:
        meta = getattr(it, "meta", None)
        if meta is None and isinstance(it, dict):
            meta = it.get("meta")
        if isinstance(meta, dict) and meta.get("session_gate") == "empty_feed":
            return True
    return False


class PatchrightDriver:
    """The production driver: a headed patchright Chromium the human types into.

    patchright is imported lazily at :meth:`open` — searchio's own venv
    usually lacks it (SwarmIO's does), and the module must stay importable
    without. ``probe_cookie``/``probe_host`` decide what "logged in" means;
    the defaults are Facebook's session cookie, which appears the moment a
    login succeeds and never appears for a logged-out visit.
    """

    def __init__(
        self,
        *,
        probe_cookie: str = "c_user",
        probe_host: str = "facebook.com",
        proxy: str = "",
        launch_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self._probe_cookie = probe_cookie
        self._probe_host = probe_host
        self._proxy = proxy
        self._launch_kwargs = dict(launch_kwargs or {})
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None

    async def open(self, url: str) -> None:
        try:
            from patchright.async_api import async_playwright
        except ImportError as exc:
            raise LoginHandoffUnavailable(
                "patchright is not importable in this interpreter — run the "
                "handoff under the environment that drives SwarmIO's sidecar "
                "(it has patchright + Chromium), or pass driver= to "
                "request_human_login"
            ) from exc
        self._pw = await async_playwright().start()
        try:
            kwargs: dict[str, Any] = {"headless": False, **self._launch_kwargs}
            if self._proxy:
                from urllib.parse import urlsplit
                p = urlsplit(self._proxy)
                if p.username or p.password:
                    hostport = p.hostname or ""
                    if ":" in hostport:
                        hostport = f"[{hostport}]"
                    if p.port:
                        hostport = f"{hostport}:{p.port}"
                    proxy_cfg: dict[str, str] = {"server": f"{p.scheme}://{hostport}"}
                    if p.username:
                        proxy_cfg["username"] = p.username
                    if p.password:
                        proxy_cfg["password"] = p.password
                    kwargs["proxy"] = proxy_cfg
                else:
                    kwargs["proxy"] = {"server": self._proxy}
            self._browser = await self._pw.chromium.launch(**kwargs)
            self._context = await self._browser.new_context()
            page = await self._context.new_page()
            await page.goto(url)
        except BaseException:
            try:
                await self.close()
            except Exception:  # noqa: BLE001
                pass
            raise

    async def poll_logged_in(self) -> bool:
        cookies = await self._context.cookies()
        return any(
            c.get("name") == self._probe_cookie
            and _host_matches(c.get("domain") or "", self._probe_host)
            for c in cookies
        )

    async def export_state(self) -> dict[str, Any]:
        return await self._context.storage_state()

    def state_ok(self, state: dict[str, Any]) -> bool:
        """The export carries the probe cookie for the probe host."""
        return any(
            c.get("name") == self._probe_cookie
            and _host_matches(c.get("domain") or "", self._probe_host)
            for c in (state.get("cookies") or [])
        )

    async def close(self) -> None:
        # Both halves always run: a hung browser.close() is bounded so
        # playwright.stop() still runs inside CLOSE_TIMEOUT_S, while real
        # browser close errors still surface after pw.stop() completes.
        try:
            if self._browser is not None:
                try:
                    await asyncio.wait_for(self._browser.close(), timeout=5.0)
                except asyncio.TimeoutError:
                    pass
        finally:
            self._browser = None
            self._context = None
            if self._pw is not None:
                pw, self._pw = self._pw, None
                await pw.stop()


# -- any site: the window on a sidecar browser (searchio.login) ---------------

class LoginWindowClosed(LoginHandoffError):
    """The person closed the window before a sign-in was seen."""


def display_available(environ: Any = None) -> bool:
    """Whether a window can be shown here. Windows and macOS sessions have a
    desktop; anywhere else a display server must be named."""
    import os
    import sys

    if sys.platform in ("win32", "darwin"):
        return True
    env = os.environ if environ is None else environ
    return bool(str(env.get("DISPLAY") or "").strip() or str(env.get("WAYLAND_DISPLAY") or "").strip())


#: One read of the page a sign-in is judged on. ``text`` stays in this
#: process: it is matched against the site's probe and never returned.
PAGE_FACTS_JS = (
    "(() => { const vis = (el) => { try { const r = el.getBoundingClientRect();"
    " const s = getComputedStyle(el); return r.width > 0 && r.height > 0 &&"
    " s.visibility !== 'hidden' && s.display !== 'none'; } catch (e) { return false; } };"
    " const q = (sel) => Array.from(document.querySelectorAll(sel)).some(vis);"
    " return { url: location.href, ready: document.readyState, ua: navigator.userAgent,"
    " password: q('input[type=password]'),"
    " otp: q('input[autocomplete=\"one-time-code\"],input[name*=\"otp\" i],input[id*=\"otp\" i],"
    "input[name*=\"totp\" i],input[id*=\"totp\" i],input[name*=\"2fa\" i],input[name*=\"mfa\" i],"
    "input[name*=\"verification\" i]'),"
    " text: (document.body ? (document.body.innerText || '') : '').slice(0, 6000) }; })()"
)


async def page_facts(client: Any, tab_id: str, *, timeout: float = 20.0) -> dict | None:
    """``{url, ready, ua, password, otp, text}`` for the tab, or None when
    the tab holds no page (closed, crashed, never loaded)."""
    reply = await client.call("eval", {"tab_id": tab_id, "js": PAGE_FACTS_JS}, timeout=timeout)
    if not isinstance(reply, dict) or reply.get("blank_page") or reply.get("ok") is False:
        return None
    res = reply.get("result")
    if not isinstance(res, dict) or not isinstance(res.get("url"), str):
        return None
    return {"url": res["url"], "ready": str(res.get("ready") or ""), "ua": str(res.get("ua") or ""),
            "password": res.get("password") is True, "otp": res.get("otp") is True,
            "text": str(res.get("text") or "")}


async def site_cookies(client: Any, site: str, *, timeout: float = 20.0) -> list[dict]:
    """The browser's live cookies for ``site`` and its subdomains."""
    reply = await client.call("cookies_get", {}, timeout=timeout)
    raw = reply.get("cookies") if isinstance(reply, dict) else None
    now = time.time()
    out: list[dict] = []
    for c in raw if isinstance(raw, list) else []:
        if not isinstance(c, dict) or not c.get("name"):
            continue
        if not _host_matches(str(c.get("domain") or ""), site):
            continue
        exp = c.get("expires")
        if isinstance(exp, (int, float)) and 0 <= exp <= now:
            continue
        out.append(c)
    return out


class SidecarDriver:
    """A :class:`HeadedDriver` on a sidecar browser the caller already
    started with a visible window, for any site.

    ``judge(facts, cookies)`` says whether the page is signed in. With
    ``stable`` above 1 that answer must hold for that many polls in a row
    (the rule for a site with no probe: one page between two login steps
    must not count). ``done`` is the person saying "I am finished": it ends
    the wait as soon as the site has set any cookie. A tab that holds no
    page on two polls in a row is a closed window.

    The caller owns the browser: :meth:`close` only closes the tab, so the
    caller can still read the user agent and flush the profile.
    """

    def __init__(self, client: Any, *, site: str, judge: Any, tab_id: str = "login",
                 stable: int = 1, done: asyncio.Event | None = None, on_open: Any = None) -> None:
        self._client = client
        self._site = site
        self._judge = judge
        self.tab_id = tab_id
        self._stable = max(1, int(stable))
        self._done = done
        #: ``on_open(client, tab_id)``: started as a task once the page is
        #: up. A test drives the visible page with it, standing in for the
        #: person; the CLI uses it to say the window is ready.
        self._on_open = on_open
        self._on_open_task: asyncio.Task | None = None
        self._hits = 0
        self._blank = 0
        self.user_agent = ""
        self.last_url = ""

    async def open(self, url: str) -> None:
        kind = await self._client.backend_kind()
        if kind != "patchright":
            raise LoginHandoffUnavailable(
                "the login window needs the patchright browser sidecar "
                f"(this backend is {kind or 'not answering'})")
        reply = await self._client.call(
            "goto", {"tab_id": self.tab_id, "url": url, "timeout_ms": 30000}, timeout=180.0)
        if isinstance(reply, dict) and reply.get("ok") is False and not reply.get("bot_detected"):
            # A page that loads slowly or shows a wall is still a window a
            # person can use; a tab with no page at all is not.
            if await page_facts(self._client, self.tab_id) is None:
                raise LoginHandoffError("the login page did not open")
        if self._on_open is not None:
            out = self._on_open(self._client, self.tab_id)
            if asyncio.iscoroutine(out):
                self._on_open_task = asyncio.get_running_loop().create_task(out)
                self._on_open_task.add_done_callback(_swallow)

    async def poll_logged_in(self) -> bool:
        facts = await page_facts(self._client, self.tab_id)
        if facts is None:
            self._blank += 1
            if self._blank >= 2:
                raise LoginWindowClosed("the login window was closed before a sign-in was seen")
            return False
        self._blank = 0
        self.user_agent = facts["ua"] or self.user_agent
        self.last_url = facts["url"]
        cookies = await site_cookies(self._client, self._site)
        if self._done is not None and self._done.is_set():
            if cookies:
                return True
            raise LoginHandoffError("the site set no cookie: there is no session to save")
        if self._judge(facts, cookies):
            self._hits += 1
        else:
            self._hits = 0
        return self._hits >= self._stable

    async def export_state(self) -> dict[str, Any]:
        reply = await self._client.call("storage_state_get", {}, timeout=EXPORT_TIMEOUT_S)
        state = reply.get("storage_state") if isinstance(reply, dict) else None
        return state if isinstance(state, dict) else {}

    def state_ok(self, state: dict[str, Any]) -> bool:
        return any(_host_matches(str(c.get("domain") or ""), self._site)
                   for c in (state.get("cookies") or []) if isinstance(c, dict))

    async def close(self) -> None:
        task, self._on_open_task = self._on_open_task, None
        if task is not None and not task.done():
            task.cancel()
        try:
            await self._client.call("close_tab", {"tab_id": self.tab_id}, timeout=15.0)
        except Exception:  # noqa: BLE001 -- the caller closes the browser next
            pass


def _swallow(task: "asyncio.Task") -> None:
    """A finished hook task's exception is read, so it is never reported as
    unretrieved; the hook is a convenience and decides nothing."""
    if not task.cancelled():
        task.exception()


def _host_matches(cookie_domain: str, probe_host: str) -> bool:
    """``.facebook.com`` / ``m.facebook.com`` match ``facebook.com``;
    ``facebook.com.evil.test`` and ``notfacebook.com`` do not (a substring
    test counted any cookie whose domain merely CONTAINED the host)."""
    d = cookie_domain.lstrip(".").lower()
    h = probe_host.lstrip(".").lower()
    return d == h or d.endswith("." + h)
