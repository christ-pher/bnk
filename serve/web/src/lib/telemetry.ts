// The live telemetry store: one EventSource on /api/stream feeding every view.
//
// The server sends `init` (everything it has), then `live` (~4/s, the engine's latest snapshot), `sample`
// (1/s, rates computed server-side from cumulative counters), `request` (a finished request), `conversations`
// (every tracked conversation, whenever one changes) and `log`.
import { useEffect, useState, useSyncExternalStore } from "react"

import { refreshAuth, signedIn } from "@/lib/auth"

export type Phase = "idle" | "prefill" | "decode"

export interface Peak {
  value: number // tok/s
  t: number // when it was set
  active?: number // decode: requests decoding together
  tokens?: number // prompt: new tokens read
}

export interface Live {
  t: number
  peaks?: { decode?: Peak; prefill?: Peak } // records since the server started
  averages?: { decode: number | null; prefill: number | null } // tok/s since the server started (time at work only)
  active?: number // requests in flight (reading or generating)
  model: string
  phase: Phase
  n_ctx: number
  pos: number
  n_layer: number
  n_expert: number
  n_expert_used: number
  vram_total_mb: number
  vram_used_mb: number
  ram_total_mb: number
  ram_free_mb: number
  rss_mb: number
  experts_resident: number
  experts_total: number
  expert_cache_gb: number
  kv_gb: number // VRAM holding the context (grows with the conversation, given back on a new one)
  parked?: number // conversations parked in host RAM
  parked_gb?: number
  cpu_threads: number
  mtp: boolean
  req: {
    id: string
    prompt_tokens: number
    reused: number
    prefill_done: number
    prefill_total: number
    prefill_ms: number
    gen_tokens: number
    gen_ms: number
    elapsed_ms: number
    rounds: number
    drafted: number
    accepted: number
    routed: number
    misses: number
  }
  life: {
    requests: number
    prompt_tokens: number
    prefill_tokens: number
    prefill_ms: number
    gen_tokens: number
    gen_ms: number
    rounds: number
    drafted: number
    accepted: number
    verify_ms: number
    draft_ms: number
    cpu_expert_ms: number
    routed: number
    misses: number
    swaps: number
    parks?: number
    restores?: number
    park_evictions?: number
    park_ms?: number
    restore_ms?: number
  }
  layer_slots: number[]
  layer_routed: number[]
  layer_misses: number[]
  // the GPUs the engine runs on (several: a pipeline, each GPU a stage holding a range of layers)
  gpus?: { device: number; vram_total_mb: number; vram_used_mb: number }[]
  stages?: { device: number; layer_begin: number; layer_end: number; experts_resident: number; expert_cache_gb: number }[]
  gpu?: Gpu
  cores?: number[]
}

export interface Gpu {
  t?: number
  util?: number | null
  mem_util?: number | null
  power_w?: number | null
  temp_c?: number | null
  mem_temp_c?: number | null
  sm_clock?: number | null
  mem_clock?: number | null
  pcie_rx_mbs?: number | null
  pcie_tx_mbs?: number | null
  gpus?: (Omit<Gpu, "gpus"> & { index: number })[] | null // each GPU when there are several (the above sums them up)
}

export interface Sample {
  t: number
  phase: Phase
  gen_tps: number | null // tokens per second of decoding time (null: no decoding in this second)
  gen_tps_total?: number | null // all requests in flight together, per second of wall time
  active?: number // requests in flight
  prefill_tps: number | null
  gen_tokens: number // tokens produced in this second
  prefill_tokens: number
  accept: number | null
  tokens_per_round: number | null
  miss_rate: number | null
  swaps: number
  busy: number
  vram_used_mb: number
  ram_used_mb: number
  cpu: number
  gpu_util: number | null
  gpu_power_w: number | null
  gpu_temp_c: number | null
  pcie_rx_mbs: number | null
  pcie_tx_mbs: number | null
  pos: number
  reqs?: RequestSpeed[] // each conversation generating in this second, its own speed over the last 5 s
  gpus?: GpuSample[] // each GPU's own readings when there are several
}

export interface GpuSample {
  util: number | null
  power_w: number | null
  temp_c: number | null
  sm_clock: number | null
  pcie_rx_mbs: number | null
  pcie_tx_mbs: number | null
  vram_used_mb: number | null
}

export interface RequestSpeed {
  conv: number
  label: string
  tokens?: number // tokens this conversation generated so far in its current turn
  tps: number
}

export interface RequestRecord {
  id: string
  time: number
  api: string
  prompt_tokens: number
  gen_tokens: number
  finish: string
  temperature?: number
  max_tokens?: number
  thinking?: boolean
  loop_guard?: number // times the thinking-loop guard closed a looping reasoning
  prefill_ms?: number
  prefill_tps?: number
  gen_ms?: number
  tps?: number
  reused?: number
  rounds?: number
  tokens_per_round?: number
  accepted?: number
  drafted?: number
  expert_miss_rate?: number
  verify_ms?: number
  draft_ms?: number
  cpu_expert_ms?: number
  conversation?: number
  slices?: number // time slices the request ran in (it gave its turn up to waiting requests in between)
  wall_s?: number
}

// One conversation (an agent or a chat): requests that continue each other's tokens.
export type ConvStatus = "queued" | "reading" | "generating" | "idle"
export interface ConvTurn {
  id: string
  time: number
  prompt_tokens: number
  reused?: number
  prefill_ms?: number
  gen_tokens: number
  tps?: number
  slices?: number
  finish: string
  wall_s?: number
}
export interface Conversation {
  id: number
  label: string
  created: number
  status: ConvStatus
  since: number
  rid: string | null // the engine request in flight (live.req.id while it runs)
  context: number
  prompt_tokens: number
  where: "gpu" | "ram" | "none" // where its state is between turns
  turns: ConvTurn[]
  n_turns: number
  gen_total: number
  read_ms_total: number
  last_active: number
}

export interface ReasoningLevel {
  id: string
  label: string
  budget?: number
}

export interface ReasoningCapabilities {
  supported: boolean
  can_disable: boolean
  default: string | null
  levels: ReasoningLevel[]
  range?: { min: number; max: number }
}

export interface Overview {
  model: string
  uptime: number
  started: number
  alive: boolean
  waiting: number
  defaults: { temperature: number; top_k: number; top_p: number }
  engine: { n_ctx: number; n_vocab: number; mtp: boolean; name: string; args: string[]; effort?: string | null; reasoning?: ReasoningCapabilities }
  gpu: {
    name?: string
    power_limit_w?: number
    sm_clock_max?: number
    pcie_gen?: number
    pcie_width?: number
    driver?: string
    count?: number
    gpus?: { name: string; power_limit_w: number | null }[] // each GPU (the above sums the limits)
  }
  live: Live
  history: Sample[]
  recent: RequestRecord[]
  conversations?: Conversation[]
  log: string[]
}

export type Connection = "connecting" | "open" | "down"

export interface State {
  conn: Connection
  overview: Overview | null
  live: Live | null
  history: Sample[]
  recent: RequestRecord[]
  conversations: Conversation[]
  log: { t: number; line: string }[]
  lastEvent: number
  overviewAt: number // Date.now() when `overview` arrived (uptime counts on from there)
}

const MAX_HISTORY = 3600
const MAX_LOG = 1000

let state: State = { conn: "connecting", overview: null, live: null, history: [], recent: [], conversations: [], log: [], lastEvent: 0, overviewAt: 0 }
const listeners = new Set<() => void>()
let es: EventSource | null = null
let retry: number | undefined

function set(patch: Partial<State>) {
  state = { ...state, ...patch, lastEvent: Date.now() }
  listeners.forEach((l) => l())
}

function connect() {
  es?.close()
  es = new EventSource("/api/stream")
  es.addEventListener("init", (e) => {
    const o = JSON.parse((e as MessageEvent).data) as Overview
    set({
      conn: "open",
      overview: o,
      overviewAt: Date.now(),
      live: o.live && "phase" in o.live ? o.live : state.live,
      history: o.history.slice(-MAX_HISTORY),
      recent: o.recent,
      conversations: o.conversations ?? [],
      log: o.log.map((line) => ({ t: 0, line })),
    })
  })
  es.addEventListener("live", (e) => set({ conn: "open", live: JSON.parse((e as MessageEvent).data) }))
  es.addEventListener("sample", (e) => {
    const s = JSON.parse((e as MessageEvent).data) as Sample
    const h = state.history.length >= MAX_HISTORY ? state.history.slice(1) : state.history.slice()
    h.push(s)
    set({ history: h })
  })
  es.addEventListener("request", (e) => {
    const r = JSON.parse((e as MessageEvent).data) as RequestRecord
    set({ recent: [...state.recent.slice(-199), r] })
  })
  es.addEventListener("conversations", (e) => set({ conversations: JSON.parse((e as MessageEvent).data) }))
  es.addEventListener("log", (e) => {
    const l = JSON.parse((e as MessageEvent).data) as { t: number; line: string }
    set({ log: [...state.log.slice(-(MAX_LOG - 1)), l] })
  })
  es.onerror = () => {
    // EventSource retries by itself; after a hard failure (server restarting) reconnect with a fresh `init`
    set({ conn: "down" })
    if (es?.readyState === EventSource.CLOSED) {
      clearTimeout(retry)
      // refused (keys now required, the key revoked, signed out)? the sign-in screen takes over, and the stream
      // starts again once the views mount after signing in
      void refreshAuth().then(() => {
        if (signedIn()) retry = window.setTimeout(connect, 2000)
        else {
          es?.close()
          es = null
        }
      })
    }
  }
}

function subscribe(l: () => void) {
  listeners.add(l)
  if (!es) connect()
  return () => listeners.delete(l)
}

export function useTelemetry<T>(select: (s: State) => T): T {
  return useSyncExternalStore(subscribe, () => select(state))
}

// Per-layer (uses, CPU misses) over the last `seconds` (null: lifetime), from the server's 1 s history; polled
// while the caller is mounted.
export function useLayerWindow(seconds: number | null): { routed: number[]; misses: number[] } | null {
  const [w, setW] = useState<{ routed: number[]; misses: number[] } | null>(null)
  useEffect(() => {
    let alive = true
    const load = () =>
      fetch(`/api/layers?window=${seconds ?? "life"}`)
        .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
        .then((j) => alive && setW(j))
        .catch(() => {})
    load()
    const id = window.setInterval(load, 2000)
    return () => {
      alive = false
      clearInterval(id)
    }
  }, [seconds])
  return w
}

// Seconds a time window covers, for the range selector shared by every chart.
export const RANGES = { "1m": 60, "5m": 300, "15m": 900, "1h": 3600 } as const
export type Range = keyof typeof RANGES

export function windowed(history: Sample[], range: Range): Sample[] {
  if (!history.length) return history
  const t1 = history[history.length - 1].t
  const t0 = t1 - RANGES[range]
  let i = history.length - 1
  while (i > 0 && history[i - 1].t >= t0) i--
  return history.slice(i)
}

// Exponential smoothing for the headline numbers (charts keep the raw 1 s samples).
export function smooth(values: (number | null | undefined)[], alpha = 0.35): number | null {
  let v: number | null = null
  for (const x of values) {
    if (x == null || Number.isNaN(x)) continue
    v = v == null ? x : alpha * x + (1 - alpha) * v
  }
  return v
}

// The current time, ticking every second (for "waiting 12s" and "2m ago").
export function useNow(): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(id)
  }, [])
  return now
}

// The server's uptime in seconds, ticking every second (counted on from when the dashboard last heard it).
export function useUptime(): number | null {
  const base = useTelemetry((s) => s.overview?.uptime)
  const at = useTelemetry((s) => s.overviewAt)
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(id)
  }, [])
  return base == null ? null : base + Math.max(0, now - at) / 1000
}
