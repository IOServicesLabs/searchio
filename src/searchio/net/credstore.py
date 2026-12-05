"""Sign-in details for the sites the user listed, and nothing else.

A scripted sign-in is allowed only for a site that has an entry here. An
entry comes from one of two places:

* the secrets file ``<state_dir>/logins.json`` (written by ``searchio login
  add``), or
* environment variables ``SEARCHIO_LOGIN_<SITE>_USER``, ``_PASSWORD``,
  ``_TOTP_SECRET``, ``_URL`` and ``_SITE``, where ``<SITE>`` is the site name
  in capitals with every other character turned into ``_``
  (``example.com`` -> ``EXAMPLE_COM``).

The file format (version 1)::

    {
      "version": 1,
      "sites": {
        "example.com": {
          "username": "me@example.com",
          "password": "...",
          "totp": "BASE32SECRET or otpauth://totp/...",
          "login_url": "https://example.com/login",
          "fields": {"username": "Email", "password": "Password", "totp": "Code"},
          "probe": {"cookie": "sid", "url": "/account", "text": "Sign out",
                    "logged_out_text": "Please sign in", "logged_out_url": "/login"},
          "flow": "example-login",
          "captcha": "stop",
          "max_age_s": 0
        }
      }
    }

Only ``username`` and ``password`` are required. An environment entry wins
over a file entry for the same site.

What protects the secrets:

* By default the file is plain text. It is written with owner-only permissions
  (mode 0600 on POSIX; on Windows the inherited access rules are removed and
  only the current user is granted access, when ``icacls`` allows it).
* ``searchio login encrypt`` replaces the plaintext document with an
  AES-256-GCM envelope. The random key lives in the OS credential vault, or in
  ``SEARCHIO_LOGIN_KEY`` for unattended installations. The key is never written
  to the file. The vault limits access to the OS account, not to one process.
* A secret lives in a :class:`Secret`, whose ``repr`` and ``str`` are
  ``***``. Nothing in this module logs, prints or raises with a value.
* The environment names end in ``_PASSWORD``, ``_TOTP_SECRET`` or ``_KEY`` so
  that ``net.sidecar.child_env`` drops them: a browser process never inherits
  them.

TOTP codes (RFC 6238) are computed here with the standard library.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import struct
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import parse_qs, unquote, urlsplit

from .filelock import InterProcessLock

log = logging.getLogger(__name__)

__all__ = ["Secret", "LoginEntry", "CredStore", "CredentialError", "totp", "site_name",
           "env_key", "FILE_NAME", "ENV_PREFIX"]

FILE_NAME = "logins.json"
ENV_PREFIX = "SEARCHIO_LOGIN_"
MASK = "***"
#: Suffixes of the environment names, longest first so ``_TOTP_SECRET`` is
#: not read as a site that ends in ``_TOTP``.
_ENV_FIELDS = (("_TOTP_SECRET", "totp"), ("_PASSWORD", "password"), ("_USER", "username"),
               ("_SITE", "site"), ("_URL", "login_url"), ("_FLOW", "flow"))
_SITE_RE = re.compile(r"^[a-z0-9]([a-z0-9.-]{0,251}[a-z0-9])?$")
_PROBE_KEYS = ("cookie", "url", "text", "logged_out_text", "logged_out_url")
_FIELD_KEYS = ("username", "password", "totp", "submit")
#: How often the file's mtime is looked at (a long-lived server picks up
#: ``searchio login add`` from another process without a restart).
_STAT_EVERY_S = 2.0


class CredentialError(Exception):
    """A sign-in entry is missing or malformed. The message never holds a
    secret value."""


class Secret:
    """A value that does not print. ``reveal()`` is the only way out."""

    __slots__ = ("_v",)

    def __init__(self, value: Any = "") -> None:
        self._v = "" if value is None else str(value)

    def reveal(self) -> str:
        return self._v

    def __bool__(self) -> bool:
        return bool(self._v)

    def __repr__(self) -> str:
        return MASK if self._v else "''"

    __str__ = __repr__

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Secret) and hmac.compare_digest(self._v, other._v)

    def __hash__(self) -> int:  # pragma: no cover - never used as a key
        return 0

    def __reduce__(self):  # a pickle is a way out too
        raise TypeError("a Secret is not serializable")


def site_name(value: str) -> str:
    """A site as the store keys it: the host, lower case, no ``www.``, no
    port. Accepts a host or a URL. Empty when it is not a host."""
    v = (value or "").strip().lower()
    if not v:
        return ""
    if "//" in v:
        try:
            v = urlsplit(v).hostname or ""
        except ValueError:
            return ""
    else:
        v = v.split("/", 1)[0]
        if v.count(":") == 1:  # host:port (an IPv6 literal has more colons)
            v = v.rsplit(":", 1)[0]
    v = v.strip(".").removeprefix("www.") if v.count(".") >= 2 else v.strip(".")
    return v if _SITE_RE.match(v) else ""


def env_key(site: str) -> str:
    """``example.com`` -> ``EXAMPLE_COM`` (the middle of the variable name)."""
    return re.sub(r"[^A-Z0-9]", "_", site_name(site).upper())


def _host_in_site(host: str, site: str) -> bool:
    return host == site or host.endswith("." + site)


# -- TOTP (RFC 6238 over RFC 4226) -------------------------------------------

_ALGOS = {"sha1": hashlib.sha1, "sha256": hashlib.sha256, "sha512": hashlib.sha512}


def _totp_params(secret: str) -> tuple[bytes, int, int, str]:
    """``(key, digits, period, algorithm)`` from a base32 secret or an
    ``otpauth://totp/...`` URI. Raises :class:`CredentialError` (no value in
    the message)."""
    raw = (secret or "").strip()
    digits, period, algo = 6, 30, "sha1"
    if raw.lower().startswith("otpauth://"):
        try:
            parts = urlsplit(raw)
            q = {k.lower(): v[0] for k, v in parse_qs(parts.query).items() if v}
        except ValueError:
            raise CredentialError("the TOTP entry is not a valid otpauth URI") from None
        if parts.netloc.lower() != "totp":
            raise CredentialError("only otpauth://totp entries are supported")
        raw = unquote(q.get("secret", ""))
        try:
            digits = int(q.get("digits", digits))
            period = int(q.get("period", period))
        except ValueError:
            raise CredentialError("the TOTP entry has a bad digits or period value") from None
        algo = q.get("algorithm", algo).lower()
    if algo not in _ALGOS:
        raise CredentialError("the TOTP algorithm must be SHA1, SHA256 or SHA512")
    if not 6 <= digits <= 10 or not 5 <= period <= 600:
        raise CredentialError("the TOTP digits or period is out of range")
    b32 = re.sub(r"[\s-]", "", raw).upper().rstrip("=")
    if not b32:
        raise CredentialError("the TOTP secret is empty")
    try:
        key = base64.b32decode(b32 + "=" * (-len(b32) % 8))
    except Exception:  # noqa: BLE001 -- binascii.Error and friends; never echo the value
        raise CredentialError("the TOTP secret is not valid base32") from None
    return key, digits, period, algo


def totp(secret: str, at: float | None = None) -> str:
    """The current time-based one-time code for ``secret``."""
    key, digits, period, algo = _totp_params(secret)
    counter = int((time.time() if at is None else at) // period)
    mac = hmac.new(key, struct.pack(">Q", counter), _ALGOS[algo]).digest()
    off = mac[-1] & 0x0F
    code = (struct.unpack(">I", mac[off:off + 4])[0] & 0x7FFFFFFF) % (10 ** digits)
    return str(code).zfill(digits)


def totp_remaining(secret: str, at: float | None = None) -> float:
    """Seconds until the current code changes."""
    _, _, period, _ = _totp_params(secret)
    now = time.time() if at is None else at
    return period - (now % period)


# -- entries ------------------------------------------------------------------

def _str_map(raw: Any, keys: tuple[str, ...], limit: int = 300) -> dict[str, str]:
    out: dict[str, str] = {}
    if isinstance(raw, dict):
        for k in keys:
            v = raw.get(k)
            if isinstance(v, str) and v.strip():
                out[k] = v.strip()[:limit]
    return out


@dataclass
class LoginEntry:
    """One site's sign-in details. ``repr`` shows no secret."""

    site: str
    username: str = ""
    password: Secret = field(default_factory=Secret)
    totp: Secret = field(default_factory=Secret)
    login_url: str = ""
    fields: dict[str, str] = field(default_factory=dict)
    probe: dict[str, str] = field(default_factory=dict)
    flow: str = ""
    captcha: str = "stop"       # stop | ignore: what a CAPTCHA on the login page means
    max_age_s: float = 0.0      # 0 = the global setting
    source: str = "file"        # file | env

    def public(self) -> dict[str, Any]:
        """What a listing may show: the site and the user name, never a secret."""
        out: dict[str, Any] = {"site": self.site, "username": self.username, "source": self.source,
                               "totp": bool(self.totp)}
        if self.login_url:
            out["login_url"] = self.login_url
        if self.flow:
            out["flow"] = self.flow
        if self.probe:
            out["probe"] = sorted(self.probe)
        return out

    def secrets(self) -> list[str]:
        """Every value that must never appear in a result, a log or an error."""
        out = [self.password.reveal()]
        raw = self.totp.reveal()
        if raw:
            out.append(raw)
            if raw.lower().startswith("otpauth://"):
                try:
                    q = parse_qs(urlsplit(raw).query)
                    out.extend(v for v in q.get("secret", []) if v)
                except ValueError:
                    pass
        return [v for v in out if v]

    def fingerprint(self, salt: bytes) -> str:
        """A salted, slow hash of the entry. It only answers "did the entry
        change since the last failure"; it is not a way back to the password."""
        blob = "\x00".join((self.site, self.username, self.password.reveal(),
                            self.totp.reveal(), self.login_url, self.flow)).encode("utf-8")
        try:
            digest = hashlib.scrypt(blob, salt=salt, n=2 ** 14, r=8, p=1, dklen=24)
        except (AttributeError, ValueError):  # an OpenSSL without scrypt
            digest = hashlib.pbkdf2_hmac("sha256", blob, salt, 200_000, dklen=24)
        return digest.hex()

    def _file_doc(self) -> dict[str, Any]:
        doc: dict[str, Any] = {"username": self.username, "password": self.password.reveal()}
        if self.totp:
            doc["totp"] = self.totp.reveal()
        if self.login_url:
            doc["login_url"] = self.login_url
        if self.fields:
            doc["fields"] = dict(self.fields)
        if self.probe:
            doc["probe"] = dict(self.probe)
        if self.flow:
            doc["flow"] = self.flow
        if self.captcha != "stop":
            doc["captcha"] = self.captcha
        if self.max_age_s:
            doc["max_age_s"] = self.max_age_s
        return doc


def _entry_from_doc(site: str, doc: Any, source: str) -> LoginEntry | None:
    if not isinstance(doc, dict):
        return None
    user, pw = doc.get("username"), doc.get("password")
    if not isinstance(user, str) or not isinstance(pw, str) or not user or not pw:
        return None
    url = doc.get("login_url")
    url = url.strip() if isinstance(url, str) else ""
    if url and urlsplit(url).scheme not in ("http", "https"):
        url = ""
    try:
        max_age = max(0.0, float(doc.get("max_age_s") or 0))
    except (TypeError, ValueError):
        max_age = 0.0
    tot = doc.get("totp")
    flow = doc.get("flow")
    return LoginEntry(
        site=site, username=user, password=Secret(pw),
        totp=Secret(tot if isinstance(tot, str) else ""),
        login_url=url[:2000],
        fields=_str_map(doc.get("fields"), _FIELD_KEYS),
        probe=_str_map(doc.get("probe"), _PROBE_KEYS),
        flow=flow.strip()[:120] if isinstance(flow, str) else "",
        captcha="ignore" if str(doc.get("captcha") or "").strip().lower() == "ignore" else "stop",
        max_age_s=max_age, source=source)


def restrict_file(path: Path) -> bool:
    """Owner-only access for ``path``. True when the OS took the change."""
    if os.name != "nt":
        try:
            os.chmod(path, 0o600)
            return True
        except OSError:
            return False
    user = os.environ.get("USERNAME") or ""
    domain = os.environ.get("USERDOMAIN") or ""
    if not user:
        return False
    who = f"{domain}\\{user}" if domain else user
    try:
        done = subprocess.run(
            ["icacls", str(path), "/inheritance:r", "/grant:r", f"{who}:F"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
            timeout=15, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return done.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


class CredStore:
    """The sign-in entries: the secrets file plus the environment."""

    def __init__(self, state_dir: Path | str, environ: Mapping[str, str] | None = None) -> None:
        self.path = Path(state_dir) / FILE_NAME
        self._environ = environ
        self._lock = threading.RLock()
        self._file: dict[str, LoginEntry] = {}
        self._mtime: float | None = None
        self._checked = float("-inf")
        #: True when the last write could restrict the file's permissions.
        self.protected: bool | None = None
        self.errors = 0
        self.last_error = ""
        self._load_failed = False
        self._encrypted: bool | None = None
        self._key_source = ""
        self._write_lock = InterProcessLock(self.path.with_name(self.path.name + ".lock"))

    def __repr__(self) -> str:
        return f"CredStore(sites={len(self.sites())})"

    # -- reading --------------------------------------------------------------

    def _env(self) -> Mapping[str, str]:
        return os.environ if self._environ is None else self._environ

    def _load_file(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and self._mtime is not None and now - self._checked < _STAT_EVERY_S:
            return
        self._checked = now
        try:
            mtime = self.path.stat().st_mtime
        except FileNotFoundError:
            self._file, self._mtime = {}, -1.0
            self._encrypted = None
            self._key_source = ""
            self.last_error = ""
            self._load_failed = False
            return
        except OSError as exc:
            # Permission, I/O and transient stat errors are not an absent file.
            # Fail closed: a later add must not replace an unreadable vault.
            self._file, self._mtime = {}, None
            self._load_failed = True
            self.last_error = f"{self.path.name} could not be inspected ({type(exc).__name__})"
            self.errors += 1
            return
        if not force and mtime == self._mtime:
            return
        self._mtime = mtime
        entries: dict[str, LoginEntry] = {}
        self.last_error = ""
        self._load_failed = False
        try:
            from .credcrypt import VaultError, decrypt_document, is_envelope

            raw_doc = json.loads(self.path.read_text(encoding="utf-8"))
            self._encrypted = is_envelope(raw_doc)
            doc, self._key_source = decrypt_document(raw_doc, self._env())
            sites = doc.get("sites")
            if not isinstance(sites, dict):
                raise ValueError("no sites object")
            for raw_site, body in sites.items():
                site = site_name(str(raw_site))
                if site and site in entries:
                    self.errors += 1
                    self._load_failed = True
                    if not self.last_error:
                        self.last_error = (f"{self.path.name} has duplicate entries for {site}; "
                                           "merge them before changing the store")
                    log.warning("logins: skipping a duplicate entry (%s)", site)
                    continue
                entry = _entry_from_doc(site, body, "file") if site else None
                if entry is None:
                    self.errors += 1
                    self._load_failed = True
                    if not self.last_error:
                        self.last_error = (f"{self.path.name} has a malformed entry "
                                           f"({site or 'unnamed'}); fix it before changing the store")
                    # The site name only: the body holds the secrets.
                    log.warning("logins: skipping a malformed entry (%s)", site or "unnamed")
                    continue
                entries[site] = entry
        except (OSError, ValueError, VaultError) as exc:
            self.errors += 1
            self._load_failed = True
            self.last_error = (str(exc) if isinstance(exc, VaultError) else
                               f"{self.path.name} is unreadable ({type(exc).__name__})")
            # The type only: a JSON error message quotes the text around it.
            log.warning("logins: %s is unreadable (%s)", self.path.name, type(exc).__name__)
        self._file = entries

    def _env_entries(self) -> dict[str, LoginEntry]:
        groups: dict[str, dict[str, str]] = {}
        for name, value in self._env().items():
            up = name.upper()
            if not up.startswith(ENV_PREFIX) or not value:
                continue
            rest = up[len(ENV_PREFIX):]
            for suffix, key in _ENV_FIELDS:
                if rest.endswith(suffix) and len(rest) > len(suffix):
                    groups.setdefault(rest[:-len(suffix)], {})[key] = value
                    break
        out: dict[str, LoginEntry] = {}
        for key, vals in groups.items():
            site = site_name(vals.get("site", "")) or site_name(key.lower().replace("_", "."))
            if not site:
                continue
            entry = _entry_from_doc(site, vals, "env")
            if entry is not None:
                out[site] = entry
        return out

    def _all(self) -> dict[str, LoginEntry]:
        with self._lock:
            self._load_file()
            merged = dict(self._file)
        merged.update(self._env_entries())
        return merged

    def refresh(self) -> None:
        """Look at the file again on the next read, not in a couple of
        seconds (an explicit sign-in must see an entry changed a moment ago)."""
        with self._lock:
            self._checked = float("-inf")
            if self._load_failed:
                self._mtime = None

    def sites(self) -> list[str]:
        return sorted(self._all())

    def get(self, site: str) -> LoginEntry | None:
        """The entry for exactly this site name."""
        return self._all().get(site_name(site))

    def for_host(self, host: str) -> LoginEntry | None:
        """The entry whose site covers ``host`` (the site or a subdomain of
        it). The longest site wins."""
        h = site_name(host)
        if not h:
            return None
        entries = self._all()
        hit = entries.get(h)
        if hit is not None:
            return hit
        best = ""
        for site in entries:
            if _host_in_site(h, site) and len(site) > len(best):
                best = site
        return entries.get(best) if best else None

    def listing(self) -> list[dict[str, Any]]:
        """Every entry as ``public()`` shows it."""
        return [e.public() for _, e in sorted(self._all().items())]

    def storage(self) -> dict[str, Any]:
        """The file's protection state, never its entries or key material."""
        with self._lock:
            self._load_file()
            protected = self.protected
            if protected is None and os.name != "nt":
                try:
                    protected = (self.path.stat().st_mode & 0o077) == 0
                except OSError:
                    pass
            return {
                "path": str(self.path),
                "exists": self.path.exists(),
                "encrypted": self._encrypted,
                "key_source": self._key_source,
                "protected": protected,
                "error": self.last_error,
            }

    def _require_writable(self) -> None:
        if self._load_failed:
            raise CredentialError(self.last_error or "the login store is unreadable; fix it first")

    # -- writing (the file only) ----------------------------------------------

    def _write(self, entries: dict[str, LoginEntry], *, encrypted: bool | None = None) -> None:
        from .credcrypt import VaultError, encrypt_document

        doc: dict[str, Any] = {"version": 1, "sites": {s: e._file_doc() for s, e in sorted(entries.items())}}
        use_encryption = self._encrypted is True if encrypted is None else encrypted
        key_source = ""
        if use_encryption:
            try:
                doc, key_source = encrypt_document(doc, self._env())
            except VaultError as exc:
                raise CredentialError(str(exc)) from None
        data = json.dumps(doc, indent=2, ensure_ascii=False).encode("utf-8")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + f".tmp-{os.getpid()}")
        try:
            # Created owner-only from the first byte (POSIX); never world-readable
            # for the moment between the write and a chmod.
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            ok = restrict_file(tmp)
            os.replace(tmp, self.path)
            if os.name == "nt":
                ok = restrict_file(self.path)
            self.protected = ok
            self._encrypted = use_encryption
            self._key_source = key_source
        finally:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass

    def add(self, entry: LoginEntry) -> None:
        """Add or replace a file entry. Raises :class:`CredentialError` for
        an entry that cannot be used (never quoting a value)."""
        site = site_name(entry.site)
        if not site:
            raise CredentialError("the site must be a host name such as example.com")
        if not entry.username or not entry.password:
            raise CredentialError("a user name and a password are both required")
        if entry.totp:
            _totp_params(entry.totp.reveal())
        if entry.login_url and urlsplit(entry.login_url).scheme not in ("http", "https"):
            raise CredentialError("the login URL must start with http:// or https://")
        entry.site, entry.source = site, "file"
        with self._lock, self._write_lock:
            self._load_file(force=True)
            self._require_writable()
            entries = dict(self._file)
            entries[site] = entry
            self._write(entries)
            self._load_file(force=True)

    def remove(self, site: str) -> bool:
        """Remove a file entry. False when the file has none for the site."""
        key = site_name(site)
        with self._lock, self._write_lock:
            self._load_file(force=True)
            self._require_writable()
            if key not in self._file:
                return False
            entries = dict(self._file)
            del entries[key]
            self._write(entries)
            self._load_file(force=True)
            return True

    def encrypt(self) -> dict[str, Any]:
        """Encrypt the file in place, or create an empty encrypted store.

        An unreadable or already locked file is never replaced. The returned
        dictionary contains protection metadata only.
        """
        with self._lock, self._write_lock:
            self._load_file(force=True)
            self._require_writable()
            if not self._encrypted:
                self._write(dict(self._file), encrypted=True)
                self._load_file(force=True)
            self._require_writable()
            return self.storage()

    def decrypt(self) -> dict[str, Any]:
        """Return the file to plaintext and apply owner-only permissions."""
        with self._lock, self._write_lock:
            self._load_file(force=True)
            self._require_writable()
            if self._encrypted:
                self._write(dict(self._file), encrypted=False)
                self._load_file(force=True)
            self._require_writable()
            return self.storage()


def scrub(text: Any, secrets: list[str]) -> str:
    """``text`` with every secret value replaced. For the rare string that
    comes from outside (a browser error) and is about to be shown."""
    out = "" if text is None else str(text)
    for v in sorted({s for s in secrets if s}, key=len, reverse=True):
        out = out.replace(v, MASK)
    return out
