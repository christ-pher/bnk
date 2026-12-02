"""API keys and access control for the HTTP server, kept in <cache-dir>/security.json (mode 0600).

    enabled   whether /v1 and /api require a key (the dashboard's Security page toggles it); --api-key / BNK_API_KEY
              force it on, with that key accepted as an admin key besides the stored ones
    keys      {id, name, role, prefix, hash, created, last_used}: only the SHA-256 of a key is stored, the key itself
              is shown once, when it is made. role "admin": everything (the dashboard, its data, security);
              "user": the API (/v1) only, never the dashboard
    origins   the browser origins CORS lets call the API ("*": any)
    proxies   reverse proxies (addresses or networks) whose forwarding headers are believed: the client's address
              (CF-Connecting-IP, X-Real-IP, X-Forwarded-For), and the public scheme and host the browser used
              (X-Forwarded-Proto/Host). Loopback by default, for cloudflared or nginx on this machine
    secret    signs the dashboard's session cookies (rotating it signs every browser out)

API clients send `Authorization: Bearer <key>` or `x-api-key: <key>`. The dashboard signs in with a key once and
then holds an HttpOnly, SameSite=Strict session cookie, signed here and tied to that key: revoking the key ends its
sessions. The file is re-read whenever it changes, so the command line below works on a running server:

    python -m serve.security status | enable | disable | list | logout-all
    python -m serve.security new-key NAME [--role admin|user]
    python -m serve.security revoke ID
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import tempfile
import threading
import time
from pathlib import Path

KEY_PREFIX = "bnk-"
ROLES = ("admin", "user")
SESSION_S = 30 * 86400          # a dashboard sign-in lasts 30 days
LAST_USED_FLUSH_S = 60.0        # key "last used" times go to disk at most this often
FAIL_WINDOW_S = 300.0           # failed sign-ins / bad keys per client address ...
FAIL_LIMIT = 20                 # ... beyond this many in the window answer 429 until it passes
MAX_NAME = 64
MAX_ORIGINS = 32
DEFAULT_PROXIES = ["127.0.0.1", "::1"]


def parse_proxy(p: str):
    """An address or network; ValueError for anything else."""
    return ipaddress.ip_network(p.strip(), strict=False)


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def valid_origin(o: str) -> bool:
    if o == "*":
        return True
    if not (o.startswith("http://") or o.startswith("https://")) or len(o) > 200:
        return False
    rest = o.split("://", 1)[1]
    return bool(rest) and "/" not in rest and all(c.isalnum() or c in ".-:[]" for c in rest)


class Security:
    def __init__(self, path: str | Path, forced_key: str = ""):
        self.path = Path(path).expanduser()
        self.forced_hash = _hash(forced_key) if forced_key else ""
        self.lock = threading.RLock()
        self._mtime: float | None = None
        self._data: dict = {}
        self._dirty_used = False
        self._used_flushed = time.time()
        self._fails: dict[str, list[float]] = {}
        self._load(force=True)

    # ---- the file
    def _defaults(self) -> dict:
        return {"enabled": False, "keys": [], "origins": ["*"], "proxies": list(DEFAULT_PROXIES),
                "secret": _b64(secrets.token_bytes(32))}

    def _load(self, force: bool = False):
        try:
            m = self.path.stat().st_mtime
        except FileNotFoundError:
            m = None
        if not force and m == self._mtime:
            return
        data = self._defaults()
        if m is not None:
            try:
                raw = json.loads(self.path.read_text())
                if isinstance(raw, dict):
                    data.update({k: raw[k] for k in data if k in raw})
            except (OSError, ValueError):
                # a damaged file must never open the server: keep what was loaded, else fail closed
                if self._data:
                    return
                data["enabled"] = True
        data["keys"] = [k for k in data["keys"] if isinstance(k, dict) and k.get("hash") and k.get("id")]
        data["origins"] = [o for o in data["origins"] if isinstance(o, str) and valid_origin(o)] or ["*"]
        nets = []
        for p in data["proxies"] if isinstance(data["proxies"], list) else []:
            try:
                nets.append(parse_proxy(str(p)))
            except ValueError:
                pass
        self._proxy_nets = nets
        self._data = data
        self._mtime = m
        if m is None or not isinstance(data.get("secret"), str) or len(data["secret"]) < 32:
            if not isinstance(data.get("secret"), str) or len(data["secret"]) < 32:
                data["secret"] = self._defaults()["secret"]
            self._save()

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".security-", suffix=".json")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump(self._data, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        self._mtime = self.path.stat().st_mtime
        self._dirty_used = False
        self._used_flushed = time.time()

    def _fresh(self):
        self._load()
        if self._dirty_used and time.time() - self._used_flushed > LAST_USED_FLUSH_S:
            self._save()

    def flush(self):
        with self.lock:
            if self._dirty_used:
                self._save()

    # ---- state
    @property
    def forced(self) -> bool:
        return bool(self.forced_hash)

    def active(self) -> bool:
        """Whether requests need a key."""
        with self.lock:
            self._fresh()
            return self.forced or bool(self._data["enabled"])

    def origins(self) -> list[str]:
        with self.lock:
            self._fresh()
            return list(self._data["origins"])

    def trusted_proxy(self, addr: str) -> bool:
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            return False
        if ip.version == 6 and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        with self.lock:
            self._fresh()
            return any(ip in n for n in self._proxy_nets)

    def public(self) -> dict:
        """What the Security page shows: never a key or its hash, nor the session secret."""
        with self.lock:
            self._fresh()
            keys = [{f: k.get(f) for f in ("id", "name", "role", "prefix", "created", "last_used")}
                    for k in self._data["keys"]]
            return {"enabled": bool(self._data["enabled"]), "forced": self.forced, "active": self.active(),
                    "keys": keys, "origins": list(self._data["origins"]), "proxies": list(self._data["proxies"])}

    # ---- keys
    def check_key(self, key: str) -> dict | None:
        """The key's record ({id, role, ...}), or None. Compares hashes in constant time against every key."""
        if not key or len(key) > 512:
            return None
        h = _hash(key)
        with self.lock:
            self._fresh()
            found = None
            if self.forced_hash and hmac.compare_digest(h, self.forced_hash):
                found = {"id": "cli", "name": "--api-key", "role": "admin"}
            for k in self._data["keys"]:
                if hmac.compare_digest(h, k["hash"]) and found is None:
                    found = k
            if found is not None and found.get("id") != "cli":
                found["last_used"] = int(time.time())
                self._dirty_used = True
            return found

    def _by_id(self, kid: str) -> dict | None:
        if kid == "cli" and self.forced:
            return {"id": "cli", "name": "--api-key", "role": "admin"}
        return next((k for k in self._data["keys"] if k["id"] == kid), None)

    def create_key(self, name: str, role: str = "user") -> tuple[dict, str]:
        name = " ".join(str(name or "").split())[:MAX_NAME] or "key"
        if role not in ROLES:
            raise ValueError(f"role must be one of {', '.join(ROLES)}")
        key = KEY_PREFIX + secrets.token_urlsafe(32)
        rec = {"id": secrets.token_hex(6), "name": name, "role": role, "prefix": key[:10],
               "hash": _hash(key), "created": int(time.time()), "last_used": None}
        with self.lock:
            self._load()
            self._data["keys"].append(rec)
            self._save()
        return {f: rec[f] for f in ("id", "name", "role", "prefix", "created", "last_used")}, key

    def revoke(self, kid: str):
        with self.lock:
            self._load()
            keys = self._data["keys"]
            k = next((k for k in keys if k["id"] == kid), None)
            if k is None:
                raise KeyError("no such key")
            admins = [x for x in keys if x["role"] == "admin"]
            if self._data["enabled"] and not self.forced and k["role"] == "admin" and len(admins) == 1:
                raise ValueError("this is the last admin key: turn the key requirement off first, or make another "
                                 "admin key")
            keys.remove(k)
            self._save()

    def set_enabled(self, on: bool):
        with self.lock:
            self._load()
            if on and not any(k["role"] == "admin" for k in self._data["keys"]) and not self.forced:
                raise ValueError("make an admin key first: it is what signs you in once keys are required")
            self._data["enabled"] = bool(on)
            self._save()

    def set_origins(self, origins: list[str]):
        if not isinstance(origins, list) or len(origins) > MAX_ORIGINS:
            raise ValueError(f"origins: a list of at most {MAX_ORIGINS}")
        clean = []
        for o in origins:
            o = str(o).strip().rstrip("/")
            if not o:
                continue
            if not valid_origin(o):
                raise ValueError(f"not an origin: {o!r} (scheme://host[:port], or *)")
            if o not in clean:
                clean.append(o)
        with self.lock:
            self._load()
            self._data["origins"] = clean or ["*"]
            self._save()

    def set_proxies(self, proxies: list[str]):
        if not isinstance(proxies, list) or len(proxies) > MAX_ORIGINS:
            raise ValueError(f"proxies: a list of at most {MAX_ORIGINS}")
        clean = []
        for p in proxies:
            p = str(p).strip()
            if not p:
                continue
            try:
                n = parse_proxy(p)
            except ValueError:
                raise ValueError(f"not an address or network: {p!r} (e.g. 127.0.0.1, 10.0.0.0/8)") from None
            if n.prefixlen == 0:
                raise ValueError("trusting every address would let any client pick its own address")
            if p not in clean:
                clean.append(p)
        with self.lock:
            self._load()
            self._data["proxies"] = clean
            self._save()
            self._load(force=True)

    def first_admin(self) -> dict | None:
        with self.lock:
            self._fresh()
            return next((k for k in self._data["keys"] if k["role"] == "admin"), None)

    def logout_all(self):
        with self.lock:
            self._load()
            self._data["secret"] = self._defaults()["secret"]
            self._save()

    # ---- dashboard sessions: <key id>.<expiry>.<hmac>, signed with the file's secret
    def _sign(self, msg: str) -> str:
        return _b64(hmac.new(_unb64(self._data["secret"]), msg.encode(), hashlib.sha256).digest())

    def issue_session(self, kid: str) -> str:
        with self.lock:
            self._fresh()
            msg = f"{kid}.{int(time.time()) + SESSION_S}"
            return f"{msg}.{self._sign(msg)}"

    def check_session(self, token: str) -> dict | None:
        if not token or len(token) > 256 or token.count(".") != 2:
            return None
        kid, exp, sig = token.split(".")
        with self.lock:
            self._fresh()
            if not hmac.compare_digest(sig, self._sign(f"{kid}.{exp}")):
                return None
            if not exp.isdigit() or int(exp) < time.time():
                return None
            return self._by_id(kid)   # a revoked key's sessions end with it

    # ---- brute-force brake, per client address
    def blocked(self, addr: str) -> bool:
        with self.lock:
            now = time.time()
            f = [t for t in self._fails.get(addr, []) if now - t < FAIL_WINDOW_S]
            if f:
                self._fails[addr] = f
            else:
                self._fails.pop(addr, None)
            return len(f) >= FAIL_LIMIT

    def failed(self, addr: str):
        with self.lock:
            if len(self._fails) > 10000:   # a flood of addresses: forget the oldest rather than grow without end
                self._fails.clear()
            self._fails.setdefault(addr, []).append(time.time())


def main():
    import argparse
    ap = argparse.ArgumentParser(prog="python -m serve.security", description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache-dir", default=os.environ.get("BNK_CACHE_DIR", "~/.cache/bnk"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("status", "enable", "disable", "list", "logout-all"):
        sub.add_parser(c)
    px = sub.add_parser("proxies", help="set the trusted reverse proxies (none given: trust none)")
    px.add_argument("addr", nargs="*")
    n = sub.add_parser("new-key")
    n.add_argument("name")
    n.add_argument("--role", choices=ROLES, default="admin")
    r = sub.add_parser("revoke")
    r.add_argument("id")
    a = ap.parse_args()
    sec = Security(Path(a.cache_dir).expanduser() / "security.json")
    try:
        if a.cmd == "enable":
            sec.set_enabled(True)
        elif a.cmd == "disable":
            sec.set_enabled(False)
        elif a.cmd == "proxies":
            sec.set_proxies(a.addr)
        elif a.cmd == "logout-all":
            sec.logout_all()
            print("every dashboard session is signed out")
        elif a.cmd == "new-key":
            rec, key = sec.create_key(a.name, a.role)
            print(f"{rec['id']}  {rec['name']} ({rec['role']})\n{key}\n(shown once: store it now)")
            return
        elif a.cmd == "revoke":
            sec.revoke(a.id)
            print(f"revoked {a.id}")
    except (ValueError, KeyError) as e:
        raise SystemExit(f"error: {e.args[0] if e.args else e}")
    p = sec.public()
    print(f"keys required: {'yes' if p['active'] else 'no'}" + (" (forced by --api-key)" if p["forced"] else "")
          + f"\nCORS origins: {', '.join(p['origins'])}\ntrusted proxies: {', '.join(p['proxies']) or 'none'}"
          + f"\nfile: {sec.path}")
    for k in p["keys"]:
        used = time.strftime("%Y-%m-%d %H:%M", time.localtime(k["last_used"])) if k["last_used"] else "never"
        print(f"  {k['id']}  {k['prefix']}…  {k['role']:5}  {k['name']}  (last used {used})")


if __name__ == "__main__":
    main()
