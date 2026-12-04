# Security: API keys, the dashboard sign-in, reverse proxies

bnk can require a key for its API and its dashboard. It is **off by default**: until you turn it on, anyone who
can reach the port can use the API and the dashboard, as before. Everything lives in one file,
`~/.cache/bnk/security.json`, readable by its owner only (mode 0600), and is managed from the dashboard's
**Security** page or from the command line (`python -m serve.security`).

- [Turning keys on](#turning-keys-on)
- [Keys and roles](#keys-and-roles)
- [Using a key from a client](#using-a-key-from-a-client)
- [The dashboard sign-in](#the-dashboard-sign-in)
- [Locked out: recovery from the command line](#locked-out-recovery-from-the-command-line)
- [Sharing the API through Cloudflare or another reverse proxy](#sharing-the-api-through-cloudflare-or-another-reverse-proxy)
- [Browser origins (CORS)](#browser-origins-cors)
- [What the server enforces](#what-the-server-enforces)
- [Reference](#reference)

## Turning keys on

1. Open the dashboard, then **Security** in the sidebar.
2. Under **API keys**, make a key with the role **Admin** (e.g. named `me`). It is shown **once**: copy it into a
   password manager now. The server keeps only its SHA-256 hash and cannot show it again.
3. Switch **Require API keys** on. The browser you did it from stays signed in (as the first admin key), so you are
   not locked out of the page you are on.
4. Give every program that calls the API a key ([below](#using-a-key-from-a-client)): from now on a request
   without one gets `401`.

Turning it off again is the same switch (it asks first), or `python -m serve.security disable`.

The server's command line can also force keys on: `--api-key KEY` or `BNK_SERVER_API_KEY=KEY` (e.g. in `bnk.env`). That
key then works as an admin key beside the stored ones, and the Security page's switch is locked on. Only removing
the option and restarting turns it off.

## Keys and roles

| Role | The API (`/v1/...`) | The dashboard and its data (`/api/...`) | Security settings |
|---|---|---|---|
| **admin** | yes | yes (signs in to the dashboard) | yes |
| **user** | yes | no (`403`; cannot sign in to the dashboard) | no |

Give **user** keys to other people and to agents; keep **admin** keys for yourself. A user key can chat with the
model and list it (`/v1/models`), but cannot see the dashboard, the conversations, the logs, the usage numbers or
these settings.

- Make one key per person or program, with a name that says whose it is: you can then revoke one without touching
  the others, and the **Last used** column shows which keys are in use.
- **Revoking** a key stops it at once, and signs out every browser that signed in with it.
- The **last admin key** cannot be revoked while keys are required (that would lock everyone out). Make another
  admin key first, or turn the requirement off.
- Keys look like `bnk-` followed by 43 random characters (256 bits). The table shows only their first characters.

## Using a key from a client

Send it as a bearer token, or in `x-api-key` (the Anthropic SDKs' header). Both work on every route.

```bash
curl http://SERVER:8080/v1/chat/completions \
  -H "Authorization: Bearer bnk-..." -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "stream": true}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://SERVER:8080/v1", api_key="bnk-...")

from anthropic import Anthropic
client = Anthropic(base_url="http://SERVER:8080", api_key="bnk-...")
```

Agents with a models file (pi's `~/.pi/agent/models.json`, and others like it) take the key in the provider's
`apiKey` field. While keys are not required, any key (or none) is accepted, so you can hand out keys first and
switch the requirement on afterwards.

## The dashboard sign-in

With keys required, the dashboard shows a sign-in screen. Paste an **admin** key once. The browser then holds a
sign-in cookie for 30 days; the key itself is not kept in the browser.

- The cookie is a random token. The server stores only its hash, with the key it belongs to, the browser, the
  address and the times. It is `HttpOnly` (page scripts cannot read it) and `SameSite=Strict` (other sites cannot
  make the browser send it), and `Secure` when the dashboard is reached over https through a trusted proxy.
- **Signed-in browsers** on the Security page lists every sign-in. Signing one out (from there, or **Sign out** in
  that browser) deletes it on the server, so a copy of the cookie stops working too. **Sign out everywhere else**
  ends every sign-in but the one you are using.
- After 30 days, or after a sign-out, the sign-in screen asks for the key again.

## Locked out: recovery from the command line

Every change below goes to `security.json`, which the running server re-reads when it changes: **no restart**.
Run the commands on the server, as the user that runs bnk (root here: the file is readable by its owner only),
from the repository:

```bash
cd /opt/engines/bnk

# lost the admin key: make a new one (admin unless --role user) and sign in with it
.venv/bin/python -m serve.security new-key me

# or stop requiring keys, sort things out on the Security page, and switch it back on there
.venv/bin/python -m serve.security disable

# what is there: whether keys are required, the keys (with ids), signed-in browsers, proxies
.venv/bin/python -m serve.security status
```

| Command | Does |
|---|---|
| `status` (or `list`) | whether keys are required, the CORS origins and trusted proxies, every signed-in browser and every key (id, prefix, role, name, last used) |
| `new-key NAME [--role admin\|user]` | makes a key and prints it once (admin by default) |
| `revoke ID` | deletes a key (its id from `status`) and its sign-ins; refused for the last admin key while keys are required |
| `enable` / `disable` | require keys / stop requiring them (`enable` needs an admin key to exist) |
| `logout-all` | signs every browser out of the dashboard |
| `proxies [ADDR ...]` | sets the trusted reverse proxies; `proxies 127.0.0.1 ::1` restores the default, no arguments trusts none |

Which problem, which fix:

| Symptom | Fix |
|---|---|
| Lost or forgot the admin key | `new-key me`, then sign in with the new key; `revoke` the old one if it may have leaked |
| Revoked or misconfigured everything | `disable`, fix it on the Security page, switch keys back on |
| A browser you no longer trust is signed in | `logout-all`, or end that sign-in on the Security page |
| `429 too many failed attempts` | 20 wrong keys in 5 minutes from one address block it for 5 minutes. The counter is in the server's memory, not the file: wait, or restart the server. Behind a proxy, check that the proxy is trusted, else every visitor shares its address |
| `disable` did not open the server | keys are forced by `--api-key` / `BNK_SERVER_API_KEY`: use that key (it is an admin key), or remove the option and restart |
| `security.json` damaged or not valid JSON | a running server keeps its last good settings; one starting with a damaged file fails closed (keys required, no key valid). Fix the file, or delete it to start over with keys off and no keys (then make keys again) |
| Server started with another `--cache-dir` | pass the same `--cache-dir` to the commands |

## Sharing the API through Cloudflare or another reverse proxy

The plan this is built for: friends get `https://your-domain/v1` and a **user** key each; the dashboard stays yours
(admin key only).

**Cloudflare Tunnel** (`cloudflared` on this machine, pointing at `http://localhost:8080`) needs no settings in
bnk: loopback is a trusted proxy by default. For a proxy on another machine (nginx, Caddy, a second box), add its
address or network under **Reverse proxy** on the Security page (or `python -m serve.security proxies ...`).

From a trusted proxy, the server believes the forwarding headers:

- **The visitor's address**, from `CF-Connecting-IP`, `X-Real-IP` or the last `X-Forwarded-For` entry. Failed keys
  then lock out only their sender, not everyone behind the proxy (your own local agents included).
- **https**, from `X-Forwarded-Proto` or `CF-Visitor`: the sign-in cookie becomes `Secure`.
- **The public host name**, from `X-Forwarded-Host`, for proxies that rewrite `Host` (without it, the dashboard's
  own requests would be refused as cross-site).

The **Reverse proxy** card shows how the page you are looking at reached the server ("via proxy 127.0.0.1 for
203.0.113.7, https"), a quick check that the setup works. List only proxies you run: a trusted address can claim
any visitor address.

Things to know with Cloudflare:

- **Stream long answers** (`"stream": true`). Cloudflare ends a request whose response sends nothing for 100
  seconds (error 524). Streams are safe: they carry a ping every 15 seconds while the model reads a long prompt.
- **Request size**: Cloudflare's free plan accepts bodies up to 100 MB; bnk's own limit is 64 MB
  (`BNK_MAX_BODY_MB`).
- **Hiding the dashboard from the internet**: anyone reaching the domain sees only the sign-in screen (its files
  hold no data, and only admin keys sign in). To not show even that, add a Cloudflare rule that blocks every path
  but `/v1/*` for outside traffic, or put Cloudflare Access (Zero Trust) in front of everything but `/v1/*`.
- **Over plain http** (the dashboard opened as `http://SERVER-IP:8080` on your LAN) keys and the cookie travel
  unencrypted. Through the tunnel they are inside https.

## Browser origins (CORS)

**Browser origins** on the Security page lists the web pages on other sites that may call the API from a browser
(`https://app.example.com`, one per line, or `*` for any, the default). It affects only browsers: programs (agents,
SDKs, curl) do not use CORS. The dashboard's sign-in and security routes never answer other origins, whatever the
list says, and no origin ever gets the dashboard's cookie (`Access-Control-Allow-Credentials` is never sent).

## What the server enforces

- With keys required: every `/v1/...` and `/api/...` route needs a valid key or a dashboard sign-in, except
  `/health`, `/api/auth/status` and the sign-in itself. The dashboard's files are public (no data in them).
- Keys are compared by hash, in constant time, against every stored key.
- 20 failed keys or sign-ins in 5 minutes from one address: `429` for that address until the window passes.
- A sign-in cookie may only read on its own. Anything else it does (chat, settings) must come from the dashboard's
  own origin with its `X-Bnk-Client: dashboard` header, which another site cannot send without a CORS preflight
  that these routes never pass. The security routes check this even while keys are off, so a web page you visit
  cannot change your settings.
- A browser POST that is not `application/json` (a form, `text/plain`) is refused (`415`), so another site cannot
  skip the CORS preflight.
- Request bodies: at most 64 MB (`413`), a valid `Content-Length` (`400`), no chunked bodies (`411`), a JSON object
  (`400`).
- A client that stalls mid-request for 120 seconds is disconnected.
- The dashboard page is served with a Content-Security-Policy (scripts from the server only, no framing),
  `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff` and `Referrer-Policy: no-referrer`. Static files are
  served from the build folder only. The `Server` header names no Python version.

Not covered: the number of connections at once (each request is a thread), and DNS rebinding while keys are
**off** (a hostile page could reach an open server through a name that points at it). Turn keys on when the
server is reachable from anywhere you do not trust.

## Reference

`~/.cache/bnk/security.json` (`<cache-dir>/security.json`), written atomically with mode 0600:

```json
{
  "enabled": true,
  "keys": [{"id": "6d41e86d3a01", "name": "me", "role": "admin", "prefix": "bnk-AbCdEf",
            "hash": "<sha256 of the key>", "created": 1764700000, "last_used": 1764700500}],
  "origins": ["*"],
  "proxies": ["127.0.0.1", "::1"],
  "sessions": [{"id": "ca1010fe63fa", "hash": "<sha256 of the cookie>", "key_id": "6d41e86d3a01",
                "created": 1764700000, "expires": 1767292000, "last_seen": 1764700600,
                "ip": "203.0.113.7", "agent": "Mozilla/5.0 ..."}]
}
```

| Setting | Default | |
|---|---|---|
| `--api-key` / `BNK_SERVER_API_KEY` | none | forces keys on; this key is an admin key. `BNK_API_KEY` is not read by the server (before v0.6.15 it was): keep a client's key there |
| `BNK_MAX_BODY_MB` | 64 | the largest request body (images included) |
| `--cache-dir` | `~/.cache/bnk` | where `security.json` lives (pass the same to `python -m serve.security`) |

| Route | Who | |
|---|---|---|
| `GET /health` | anyone | `{"status": "ok"}` or 503 |
| `GET /api/auth/status` | anyone | whether keys are required and whether this caller is signed in |
| `POST /api/auth/login` `{"key"}` | the dashboard | an admin key for a sign-in cookie |
| `POST /api/auth/logout` | the dashboard | ends this browser's sign-in |
| `/v1/...` | any key | the OpenAI and Anthropic APIs |
| `/api/...` | admin | the dashboard's data |
| `GET /api/security`, `POST /api/security/{keys,keys/revoke,enabled,origins,proxies,logout-all,sessions/revoke}` | admin, from the dashboard | the Security page |
