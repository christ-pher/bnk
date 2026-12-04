// Dashboard access (serve/security.py). With API keys required the dashboard signs in once with a key and then
// holds an HttpOnly session cookie the browser sends by itself; this store only knows whether that worked.
import { useSyncExternalStore } from "react"

export interface AuthStatus {
  active: boolean // the server requires a key
  authenticated: boolean // this browser may use it
  role: "admin" | "user" | null
  name: string | null // the key this browser signed in with
  forced: boolean // --api-key / BNK_SERVER_API_KEY on the server's command line
}

let status: AuthStatus | null = null
let failed = false // the server did not answer (down, restarting)
const listeners = new Set<() => void>()
const emit = () => listeners.forEach((l) => l())

// every dashboard call to /api: the header marks it as the dashboard's own (the server checks it on anything the
// session cookie does beyond reading)
export function api(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers)
  headers.set("X-Bnk-Client", "dashboard")
  if (init.body != null && !headers.has("Content-Type")) headers.set("Content-Type", "application/json")
  return fetch(path, { ...init, headers, credentials: "same-origin" }).then((r) => {
    if (r.status === 401) void refreshAuth()
    return r
  })
}

export async function errorText(r: Response): Promise<string> {
  try {
    const j = await r.json()
    return j?.error?.message ?? `HTTP ${r.status}`
  } catch {
    return `HTTP ${r.status}`
  }
}

let pending: Promise<AuthStatus | null> | null = null
export function refreshAuth(): Promise<AuthStatus | null> {
  pending ??= fetch("/api/auth/status", { headers: { "X-Bnk-Client": "dashboard" }, cache: "no-store" })
    .then((r) => (r.ok ? (r.json() as Promise<AuthStatus>) : Promise.reject(new Error(`HTTP ${r.status}`))))
    .then((s) => {
      status = s
      failed = false
      return s
    })
    .catch(() => {
      failed = status == null
      return status
    })
    .finally(() => {
      pending = null
      emit()
    })
  return pending
}

export async function signIn(key: string): Promise<string | null> {
  const r = await api("/api/auth/login", { method: "POST", body: JSON.stringify({ key }) })
  if (!r.ok) return r.status === 401 ? "That key was not accepted." : await errorText(r)
  await refreshAuth()
  return null
}

export async function signOut() {
  await api("/api/auth/logout", { method: "POST", body: "{}" })
  await refreshAuth()
}

function subscribe(l: () => void) {
  listeners.add(l)
  if (status == null && !pending) void refreshAuth()
  return () => listeners.delete(l)
}

export function useAuth(): { status: AuthStatus | null; failed: boolean } {
  const s = useSyncExternalStore(subscribe, () => status)
  const f = useSyncExternalStore(subscribe, () => failed)
  return { status: s, failed: f }
}

export const signedIn = () => status == null || !status.active || status.authenticated
