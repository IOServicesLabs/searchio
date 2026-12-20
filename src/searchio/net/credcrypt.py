"""Authenticated encryption for the optional login-store envelope.

The plaintext document stays inside :mod:`searchio.net.credstore`. This module
only turns that document into an AES-256-GCM envelope and back. A random key is
held in the operating system credential vault, or supplied as base64 in
``SEARCHIO_LOGIN_KEY`` for containers and other unattended installations.

The operating system vault limits key access to the user's account. It cannot
make the key available to searchio but no other process running as that user.
"""

from __future__ import annotations

import base64
import binascii
import getpass
import hashlib
import os
import secrets
import tempfile
from pathlib import Path
from typing import Any, Mapping

from .filelock import InterProcessLock

KEY_ENV = "SEARCHIO_LOGIN_KEY"
KEYRING_SERVICE = "searchio.login-store"
KEYRING_USER = "aes-256-gcm-v1"
CIPHER = "AES-256-GCM"
_AAD = b"searchio/logins.json/v2"


class VaultError(Exception):
    """A key or envelope error. Messages never contain key or file contents."""


def new_key() -> str:
    """A new random key in the form ``SEARCHIO_LOGIN_KEY`` accepts."""
    return base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("ascii").rstrip("=")


def _environment_key(environ: Mapping[str, str]) -> bytes | None:
    raw = environ.get(KEY_ENV, "").strip()
    if not raw:
        return None
    try:
        key = base64.b64decode(raw + "=" * (-len(raw) % 4), altchars=b"-_", validate=True)
    except (ValueError, binascii.Error):
        raise VaultError(f"{KEY_ENV} must be a base64-encoded 32-byte key") from None
    if len(key) != 32:
        raise VaultError(f"{KEY_ENV} must be a base64-encoded 32-byte key")
    return key


def _vault_lock_path() -> Path:
    """One initialization lock per OS account, stored in a private user dir
    (never world-writable /tmp where another local user could pre-create or
    symlink a predictable path)."""
    try:
        identity = f"{getpass.getuser()}|{Path.home()}"
    except Exception:  # noqa: BLE001 -- a locked-down account may have no home lookup
        identity = str(Path.home())
    digest = hashlib.sha256(identity.encode("utf-8", "surrogatepass")).hexdigest()[:20]
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / ".searchio")) / "searchio"
    else:
        xdg = os.environ.get("XDG_RUNTIME_DIR", "").strip()
        base = (Path(xdg) / "searchio") if xdg else (Path.home() / ".searchio")
    try:
        base.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            os.chmod(base, 0o700)
    except OSError:
        base = Path(tempfile.gettempdir()) / f"searchio-{digest}"
        base.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            try:
                os.chmod(base, 0o700)
            except OSError:
                pass
    return base / f"login-vault-{digest}.lock"


def _decode_vault_key(encoded: str) -> bytes:
    key = base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True)
    if len(key) != 32:
        raise ValueError("bad key length")
    return key


def _vault_key(create: bool) -> bytes:
    try:
        import keyring
    except ImportError:
        raise VaultError(
            "the OS credential vault needs the keyring package; install searchio with its "
            f"current dependencies or set {KEY_ENV}") from None
    try:
        if create:
            # keyring has no create-if-absent operation. Serialize the check and
            # create across processes, then read back the winning stored key.
            with InterProcessLock(_vault_lock_path()):
                encoded = keyring.get_password(KEYRING_SERVICE, KEYRING_USER)
                if not encoded:
                    keyring.set_password(KEYRING_SERVICE, KEYRING_USER, new_key())
                    encoded = keyring.get_password(KEYRING_SERVICE, KEYRING_USER)
        else:
            encoded = keyring.get_password(KEYRING_SERVICE, KEYRING_USER)
        if not encoded:
            raise VaultError(
                "no login-store key is in the OS credential vault; use the account and machine "
                f"that encrypted the file, or set {KEY_ENV}")
        return _decode_vault_key(encoded)
    except VaultError:
        raise
    except Exception as exc:  # noqa: BLE001 -- backends have their own exception trees
        # Backend messages can include the service data. Return a fixed message.
        raise VaultError(
            "the OS credential vault is unavailable or refused the login-store key; "
            f"check its unlock state or set {KEY_ENV}") from exc


def encryption_key(environ: Mapping[str, str] | None = None, *, create: bool = False) -> tuple[bytes, str]:
    """Return ``(key, source)``. ``create`` applies only to the OS vault."""
    env = os.environ if environ is None else environ
    key = _environment_key(env)
    if key is not None:
        return key, "environment"
    return _vault_key(create), "system"


def is_envelope(doc: Any) -> bool:
    return isinstance(doc, dict) and (doc.get("version") == 2 or "ciphertext" in doc)


def decrypt_document(doc: Any, environ: Mapping[str, str] | None = None) -> tuple[dict, str]:
    """Decrypt a version-2 envelope, or return a version-1 document unchanged.

    The second return value is the key source: ``environment``, ``system`` or
    an empty string for plaintext.
    """
    if not is_envelope(doc):
        if not isinstance(doc, dict):
            raise VaultError("the login-store document is not an object")
        return doc, ""
    if not isinstance(doc, dict) or doc.get("version") != 2 or doc.get("cipher") != CIPHER:
        raise VaultError("the encrypted login-store envelope has an unsupported format")
    nonce_raw, data_raw = doc.get("nonce"), doc.get("ciphertext")
    if not isinstance(nonce_raw, str) or not isinstance(data_raw, str):
        raise VaultError("the encrypted login-store envelope is incomplete")
    try:
        nonce = base64.b64decode(nonce_raw, validate=True)
        ciphertext = base64.b64decode(data_raw, validate=True)
    except (ValueError, binascii.Error):
        raise VaultError("the encrypted login-store envelope is not valid base64") from None
    if len(nonce) != 12 or len(ciphertext) < 16:
        raise VaultError("the encrypted login-store envelope has an invalid size")
    key, source = encryption_key(environ)
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        raw = AESGCM(key).decrypt(nonce, ciphertext, _AAD)
    except ImportError:
        raise VaultError("encrypted logins need the cryptography package") from None
    except Exception as exc:  # noqa: BLE001 -- InvalidTag and backend errors
        raise VaultError("the login-store key is wrong or the encrypted file was changed") from exc
    import json

    try:
        plain = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise VaultError("the decrypted login-store document is malformed") from None
    if not isinstance(plain, dict):
        raise VaultError("the decrypted login-store document is not an object")
    return plain, source


def encrypt_document(plain: dict, environ: Mapping[str, str] | None = None) -> tuple[dict, str]:
    """Encrypt a plaintext login-store document with a fresh random nonce."""
    import json

    key, source = encryption_key(environ, create=True)
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError:
        raise VaultError("encrypted logins need the cryptography package") from None
    nonce = secrets.token_bytes(12)
    data = json.dumps(plain, indent=2, ensure_ascii=False).encode("utf-8")
    ciphertext = AESGCM(key).encrypt(nonce, data, _AAD)
    return {
        "version": 2,
        "cipher": CIPHER,
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
    }, source
