// API keys and the key requirement (serve/security.py): turn it on or off, make and revoke keys, the browser
// origins allowed to call the API, and signing every browser out.
import { Check, Copy, KeyRound, LogOut, Plus, ShieldCheck, ShieldOff, Trash2 } from "lucide-react"
import { useCallback, useEffect, useState } from "react"

import { copyText } from "@/components/dash/copy-row"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Switch } from "@/components/ui/switch"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Textarea } from "@/components/ui/textarea"
import { api, errorText, refreshAuth, signOut, useAuth } from "@/lib/auth"

interface Key {
  id: string
  name: string
  role: "admin" | "user"
  prefix: string
  created: number
  last_used: number | null
}
interface Settings {
  enabled: boolean
  forced: boolean
  active: boolean
  keys: Key[]
  origins: string[]
  proxies: string[]
  request: { peer: string; client: string; proxied: boolean; https: boolean }
  sessions: Session[]
}
interface Session {
  id: string
  key_name: string
  created: number
  expires: number
  last_seen: number
  ip: string
  agent: string
  current: boolean
}

// "Firefox on Windows" from a User-Agent, else the raw string
function device(ua: string) {
  const b = /Edg\//.test(ua) ? "Edge" : /OPR\//.test(ua) ? "Opera" : /Firefox\//.test(ua) ? "Firefox" : /Chrome\//.test(ua) ? "Chrome" : /Safari\//.test(ua) ? "Safari" : null
  const o = /iPhone|iPad/.test(ua) ? "iOS" : /Android/.test(ua) ? "Android" : /Windows/.test(ua) ? "Windows" : /Mac OS X/.test(ua) ? "macOS" : /Linux/.test(ua) ? "Linux" : null
  return b ? `${b}${o ? ` on ${o}` : ""}` : ua || "Unknown browser"
}

const when = (t: number | null) =>
  t ? new Date(t * 1000).toLocaleString(undefined, { year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "never"

export function SecurityPage() {
  const { status } = useAuth()
  const [s, setS] = useState<Settings | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const load = useCallback(async () => {
    const r = await api("/api/security")
    if (r.ok) {
      setS(await r.json())
      setError(null)
    } else setError(await errorText(r))
  }, [])
  useEffect(() => {
    void load()
  }, [load])

  // a change: the server answers with the new settings (or an error to show)
  async function post(path: string, body: unknown): Promise<unknown> {
    setBusy(true)
    try {
      const r = await api(path, { method: "POST", body: JSON.stringify(body) })
      if (!r.ok) {
        setError(await errorText(r))
        return null
      }
      const j = await r.json()
      setError(null)
      if (j && "keys" in j) setS(j as Settings)
      else void load() // a new key: the list again
      return j
    } catch {
      setError("The server did not answer.")
      return null
    } finally {
      setBusy(false)
    }
  }

  if (status?.active && status.role !== "admin")
    return (
      <Empty>
        <EmptyHeader>
          <EmptyTitle>Admin key needed</EmptyTitle>
          <EmptyDescription>
            You are signed in as {status.name ?? "a user key"}. Sign in with an admin key to manage security.
          </EmptyDescription>
        </EmptyHeader>
        <Button variant="outline" onClick={() => void signOut()}>
          <LogOut />
          Sign out
        </Button>
      </Empty>
    )
  if (!s)
    return (
      <Empty>
        <EmptyHeader>
          <EmptyTitle>{error ? "Security settings unavailable" : "Loading…"}</EmptyTitle>
          {error && <EmptyDescription>{error}</EmptyDescription>}
        </EmptyHeader>
      </Empty>
    )

  const admins = s.keys.filter((k) => k.role === "admin").length
  return (
    <div className="mx-auto flex max-w-5xl flex-col gap-4 md:gap-6">
      {error && (
        <div role="alert" className="rounded-lg border border-destructive/40 bg-destructive/10 px-4 py-3 text-sm text-destructive">
          {error}
        </div>
      )}

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            {s.active ? <ShieldCheck className="size-4 text-good" /> : <ShieldOff className="size-4 text-warning" />}
            Require API keys
          </CardTitle>
          <CardDescription>
            {s.active
              ? "Every API call and this dashboard need a key. Clients send Authorization: Bearer <key> or x-api-key."
              : "Off: anyone who can reach this server can use the API and this dashboard, including this page."}
          </CardDescription>
          <CardAction>
            <Switch
              checked={s.active}
              disabled={busy || s.forced}
              aria-label="Require API keys"
              onCheckedChange={async (on) => {
                if (!on && !window.confirm("Turn the key requirement off? Anyone who can reach the server can then use it.")) return
                if (await post("/api/security/enabled", { enabled: on })) await refreshAuth()
              }}
            />
          </CardAction>
        </CardHeader>
        <CardContent className="grid gap-2 text-sm text-muted-foreground">
          {s.forced && (
            <p>
              Forced on by <code className="font-mono">--api-key</code> / <code className="font-mono">BNK_SERVER_API_KEY</code> on the server's command line;
              that key works as an admin key besides the ones below.
            </p>
          )}
          {!s.active && admins === 0 && <p>Make an admin key below first: it is what you sign in with once keys are required.</p>}
          {status?.active && status.authenticated && (
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span>
                This browser is signed in as <span className="font-medium text-foreground">{status.name}</span> ({status.role}).
              </span>
              <Button variant="outline" size="sm" onClick={() => void signOut()}>
                <LogOut />
                Sign out
              </Button>
            </div>
          )}
        </CardContent>
      </Card>

      <KeysCard s={s} busy={busy} post={post} />

      <OriginsCard key={s.origins.join(" ")} s={s} busy={busy} post={post} />

      <ProxiesCard key={s.proxies.join(" ")} s={s} busy={busy} post={post} />

      <SessionsCard s={s} busy={busy} post={post} />
    </div>
  )
}

function KeysCard({ s, busy, post }: { s: Settings; busy: boolean; post: (p: string, b: unknown) => Promise<unknown> }) {
  const [name, setName] = useState("")
  const [role, setRole] = useState<"admin" | "user">(s.keys.some((k) => k.role === "admin") ? "user" : "admin")
  const [made, setMade] = useState<{ name: string; secret: string } | null>(null)
  const [copied, setCopied] = useState(false)
  const admins = s.keys.filter((k) => k.role === "admin").length

  async function create(e: React.FormEvent) {
    e.preventDefault()
    const j = (await post("/api/security/keys", { name: name.trim() || "key", role })) as { key: Key; secret: string } | null
    if (!j) return
    setMade({ name: j.key.name, secret: j.secret })
    setCopied(false)
    setName("")
    setRole("user")
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>API keys</CardTitle>
        <CardDescription>
          Only a hash of each key is kept on the server, so a key is shown once, when you make it. <span className="font-medium">Admin</span> keys
          open this dashboard and change these settings; <span className="font-medium">user</span> keys reach the API (<code className="font-mono">/v1</code>) only,
          never the dashboard: give those to other people.
        </CardDescription>
      </CardHeader>
      <CardContent className="grid gap-4">
        <form onSubmit={create} className="flex flex-wrap items-end gap-2">
          <div className="grid min-w-48 flex-1 gap-1.5">
            <Label htmlFor="key-name">Name</Label>
            <Input id="key-name" maxLength={64} placeholder="e.g. laptop, coding agent" value={name} onChange={(e) => setName(e.target.value)} />
          </div>
          <div className="grid gap-1.5">
            <Label>Role</Label>
            <Select value={role} onValueChange={(v) => setRole(v as "admin" | "user")}>
              <SelectTrigger className="w-28">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="user">User</SelectItem>
                <SelectItem value="admin">Admin</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <Button type="submit" disabled={busy}>
            <Plus />
            New key
          </Button>
        </form>

        {made && (
          <div className="grid gap-2 rounded-lg border border-good/40 bg-good/10 p-3 text-sm">
            <div className="flex items-center gap-2 font-medium">
              <KeyRound className="size-4" />
              New key “{made.name}”: copy it now, it will not be shown again
            </div>
            <div className="flex min-w-0 items-center gap-2">
              <code className="min-w-0 flex-1 break-all rounded-md bg-background px-2 py-1.5 font-mono text-xs select-all">{made.secret}</code>
              <Button
                variant="outline"
                size="sm"
                onClick={async () => {
                  if (await copyText(made.secret)) setCopied(true)
                }}
              >
                {copied ? <Check className="text-good" /> : <Copy />}
                {copied ? "Copied" : "Copy"}
              </Button>
              <Button variant="ghost" size="sm" onClick={() => setMade(null)}>
                Done
              </Button>
            </div>
          </div>
        )}

        {s.keys.length === 0 ? (
          <p className="text-sm text-muted-foreground">No keys yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Name</TableHead>
                  <TableHead>Key</TableHead>
                  <TableHead>Role</TableHead>
                  <TableHead>Created</TableHead>
                  <TableHead>Last used</TableHead>
                  <TableHead className="w-12" />
                </TableRow>
              </TableHeader>
              <TableBody>
                {s.keys.map((k) => {
                  const last = s.active && k.role === "admin" && admins === 1 && !s.forced
                  return (
                    <TableRow key={k.id}>
                      <TableCell className="font-medium">{k.name}</TableCell>
                      <TableCell className="font-mono text-xs text-muted-foreground">{k.prefix}…</TableCell>
                      <TableCell>
                        <Badge variant={k.role === "admin" ? "default" : "secondary"}>{k.role}</Badge>
                      </TableCell>
                      <TableCell className="text-xs text-muted-foreground">{when(k.created)}</TableCell>
                      <TableCell className="text-xs text-muted-foreground">{when(k.last_used)}</TableCell>
                      <TableCell>
                        <Button
                          variant="ghost"
                          size="icon"
                          className="size-8 text-muted-foreground hover:text-destructive"
                          disabled={busy || last}
                          title={last ? "The last admin key: turn the requirement off first, or make another admin key" : "Revoke"}
                          aria-label={`Revoke ${k.name}`}
                          onClick={async () => {
                            if (window.confirm(`Revoke “${k.name}”? Clients using it stop working at once.`)) {
                              await post("/api/security/keys/revoke", { id: k.id })
                              await refreshAuth()
                            }
                          }}
                        >
                          <Trash2 />
                        </Button>
                      </TableCell>
                    </TableRow>
                  )
                })}
              </TableBody>
            </Table>
          </div>
        )}
      </CardContent>
    </Card>
  )
}

function OriginsCard({ s, busy, post }: { s: Settings; busy: boolean; post: (p: string, b: unknown) => Promise<unknown> }) {
  const [text, setText] = useState(s.origins.join("\n")) // remounted (key) when the saved list changes
  const lines = text.split("\n").map((l) => l.trim()).filter(Boolean)
  const changed = lines.join("\n") !== s.origins.join("\n")
  return (
    <Card>
      <CardHeader>
        <CardTitle>Browser origins (CORS)</CardTitle>
        <CardDescription>
          Web pages on other sites that may call the API from a browser, one per line (<code className="font-mono">http://host:port</code>), or{" "}
          <code className="font-mono">*</code> for any. Programs (agents, SDKs, curl) are not affected. Other sites never get this dashboard's session.
        </CardDescription>
      </CardHeader>
      <CardContent className="grid gap-2">
        <Textarea rows={3} className="font-mono text-xs" value={text} onChange={(e) => setText(e.target.value)} spellCheck={false} />
        <div className="flex justify-end gap-2">
          <Button variant="ghost" size="sm" disabled={!changed || busy} onClick={() => setText(s.origins.join("\n"))}>
            Reset
          </Button>
          <Button size="sm" disabled={!changed || busy} onClick={() => void post("/api/security/origins", { origins: lines })}>
            Save
          </Button>
        </div>
      </CardContent>
    </Card>
  )
}

function ProxiesCard({ s, busy, post }: { s: Settings; busy: boolean; post: (p: string, b: unknown) => Promise<unknown> }) {
  const [text, setText] = useState(s.proxies.join("\n")) // remounted (key) when the saved list changes
  const lines = text.split("\n").map((l) => l.trim()).filter(Boolean)
  const changed = lines.join("\n") !== s.proxies.join("\n")
  const r = s.request
  return (
    <Card>
      <CardHeader>
        <CardTitle>Reverse proxy</CardTitle>
        <CardDescription>
          Proxies in front of the server (Cloudflare Tunnel, nginx, Caddy), by address or network, one per line. Their word is taken for the visitor's
          address, so a bad key locks out only its own sender, and for https and the public hostname. Loopback covers a proxy on this machine
          (cloudflared). List only proxies you run: anything listed can claim any visitor address.
        </CardDescription>
      </CardHeader>
      <CardContent className="grid gap-2">
        <Textarea rows={3} className="font-mono text-xs" value={text} onChange={(e) => setText(e.target.value)} spellCheck={false} placeholder="127.0.0.1" />
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="text-xs text-muted-foreground">
            This page:{" "}
            {r.proxied ? (
              <>
                via proxy <span className="font-mono">{r.peer}</span> for <span className="font-mono">{r.client}</span>, {r.https ? "https" : "http"}
              </>
            ) : (
              <>
                directly from <span className="font-mono">{r.peer}</span>
              </>
            )}
          </p>
          <div className="flex gap-2">
            <Button variant="ghost" size="sm" disabled={!changed || busy} onClick={() => setText(s.proxies.join("\n"))}>
              Reset
            </Button>
            <Button size="sm" disabled={!changed || busy} onClick={() => void post("/api/security/proxies", { proxies: lines })}>
              Save
            </Button>
          </div>
        </div>
      </CardContent>
    </Card>
  )
}

function SessionsCard({ s, busy, post }: { s: Settings; busy: boolean; post: (p: string, b: unknown) => Promise<unknown> }) {
  const others = s.sessions.filter((x) => !x.current).length
  return (
    <Card>
      <CardHeader>
        <CardTitle>Signed-in browsers</CardTitle>
        <CardDescription>
          Each browser that signed in to this dashboard, for up to 30 days. Ending one (or signing out there) stops its cookie on the server, so a
          copied cookie stops working too.
        </CardDescription>
        <CardAction>
          <Button
            variant="outline"
            size="sm"
            disabled={busy || others === 0}
            onClick={async () => {
              if (window.confirm("Sign every other browser out of the dashboard?")) await post("/api/security/logout-all", {})
            }}
          >
            <LogOut />
            Sign out everywhere else
          </Button>
        </CardAction>
      </CardHeader>
      <CardContent>
        {s.sessions.length === 0 ? (
          <p className="text-sm text-muted-foreground">{s.active ? "No browser is signed in." : "Nobody signs in while keys are not required."}</p>
        ) : (
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Browser</TableHead>
                  <TableHead>Address</TableHead>
                  <TableHead>Key</TableHead>
                  <TableHead>Signed in</TableHead>
                  <TableHead>Last seen</TableHead>
                  <TableHead className="w-12" />
                </TableRow>
              </TableHeader>
              <TableBody>
                {s.sessions.map((x) => (
                  <TableRow key={x.id}>
                    <TableCell>
                      <div className="flex items-center gap-2 font-medium" title={x.agent}>
                        {device(x.agent)}
                        {x.current && <Badge variant="secondary">this browser</Badge>}
                      </div>
                    </TableCell>
                    <TableCell className="font-mono text-xs text-muted-foreground">{x.ip}</TableCell>
                    <TableCell className="text-xs">{x.key_name}</TableCell>
                    <TableCell className="text-xs text-muted-foreground">{when(x.created)}</TableCell>
                    <TableCell className="text-xs text-muted-foreground">{when(x.last_seen)}</TableCell>
                    <TableCell>
                      <Button
                        variant="ghost"
                        size="icon"
                        className="size-8 text-muted-foreground hover:text-destructive"
                        disabled={busy}
                        title={x.current ? "Sign this browser out" : "End this sign-in"}
                        aria-label={`End the sign-in of ${device(x.agent)}`}
                        onClick={async () => {
                          if (x.current) return void signOut()
                          if (window.confirm(`Sign out ${device(x.agent)} (${x.ip})?`)) await post("/api/security/sessions/revoke", { id: x.id })
                        }}
                      >
                        <LogOut />
                      </Button>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        )}
      </CardContent>
    </Card>
  )
}
