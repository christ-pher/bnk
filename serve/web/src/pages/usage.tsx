// Token usage across server runs and models: totals, a table per model, and a year of days as a heat map.
// The numbers come from /api/usage (serve/usage.py, kept in <cache-dir>/usage.sqlite), refetched whenever a
// request finishes and every 15 s while the page is open (a long generation counts as it decodes).
import { useEffect, useMemo, useRef, useState } from "react"

import { StatCard } from "@/components/dash/stat-card"
import { Badge } from "@/components/ui/badge"
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { fmt } from "@/lib/format"
import { useTelemetry } from "@/lib/telemetry"

interface Counts {
  requests: number
  input: number
  cached: number
  output: number
}
interface ModelRow extends Counts {
  model: string
  model_id: string
  first: string
  last: string
  days: number
}
interface Day extends Counts {
  day: string
  models: Record<string, Counts>
  keys?: Record<string, Counts> // per API key id ("" = no key)
}
interface KeyRow extends Counts {
  key_id: string // "" = requests without a key, "cli" = --api-key
  name: string
  today: Counts
  last30: Counts
  first: string
  last: string
  role: string | null
  prefix: string | null
  revoked: boolean
}
interface Report {
  total: Counts
  models: ModelRow[]
  keys?: KeyRow[]
  daily: Day[]
  today: string
  current: string
  first: string | null
}

type Metric = "total" | "input" | "output"
const METRICS: Record<Metric, { label: string; of: (c: Counts) => number }> = {
  total: { label: "Total", of: (c) => c.input + c.output },
  input: { label: "Input", of: (c) => c.input },
  output: { label: "Output", of: (c) => c.output },
}

function useUsage() {
  const [report, setReport] = useState<Report | null>(null)
  const [error, setError] = useState<string | null>(null)
  const finished = useTelemetry((s) => s.recent.length)
  const [tick, setTick] = useState(0)
  useEffect(() => {
    const t = setInterval(() => setTick((n) => n + 1), 15000)
    return () => clearInterval(t)
  }, [])
  useEffect(() => {
    let live = true
    fetch("/api/usage")
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((r: Report) => live && (setReport(r), setError(null)))
      .catch((e: Error) => live && setError(e.message))
    return () => {
      live = false
    }
  }, [finished, tick])
  return { report, error }
}

export function UsagePage() {
  const { report, error } = useUsage()
  const [metric, setMetric] = useState<Metric>("total")
  const [model, setModel] = useState<string>("all")
  const [key, setKey] = useState<string>("all")

  if (!report)
    return (
      <Empty>
        <EmptyHeader>
          <EmptyTitle>{error ? "Usage unavailable" : "Loading usage…"}</EmptyTitle>
          {error && <EmptyDescription>/api/usage: {error}</EmptyDescription>}
        </EmptyHeader>
      </Empty>
    )

  const t = report.total
  const today = report.daily.find((d) => d.day === report.today)
  const last30 = report.daily.filter((d) => d.day >= isoDaysAgo(report.today, 29))
  const sum30 = last30.reduce((a, d) => a + d.input + d.output, 0)
  const grand = t.input + t.output

  return (
    <div className="flex min-h-full flex-col gap-4 md:gap-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Total tokens"
          value={fmt.compact(grand)}
          footer={
            <>
              <span>{fmt.n(grand)} tokens over {fmt.n(t.requests)} requests</span>
              {report.first && <span>Since {fmtDay(report.first)}</span>}
            </>
          }
        />
        <StatCard
          label="Input tokens"
          value={fmt.compact(t.input)}
          footer={
            <>
              <span>{fmt.n(t.input)} prompt tokens</span>
              <span>{fmt.pct(t.input ? t.cached / t.input : null)} reused from the cache</span>
            </>
          }
        />
        <StatCard
          label="Output tokens"
          value={fmt.compact(t.output)}
          footer={
            <>
              <span>{fmt.n(t.output)} generated tokens</span>
              <span>{t.requests ? `${fmt.n(t.output / t.requests)} per request` : "—"}</span>
            </>
          }
        />
        <StatCard
          label="Today"
          value={fmt.compact(today ? today.input + today.output : 0)}
          footer={
            <>
              <span>
                {fmt.n(today?.input ?? 0)} in · {fmt.n(today?.output ?? 0)} out · {fmt.n(today?.requests ?? 0)} requests
              </span>
              <span>Last 30 days {fmt.compact(sum30)}</span>
            </>
          }
        />
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Daily tokens</CardTitle>
          <CardDescription>The last year, one square per day (local time of the server)</CardDescription>
          {/* the filters go under the title on a narrow card, beside it on a wide one */}
          <CardAction className="col-span-2 col-start-1 row-span-1 row-start-3 mt-2 flex flex-wrap items-center gap-2 justify-self-start @3xl/card-header:col-span-1 @3xl/card-header:col-start-2 @3xl/card-header:row-span-2 @3xl/card-header:row-start-1 @3xl/card-header:mt-0 @3xl/card-header:justify-self-end">
            <Select value={key !== "all" ? "all" : model} onValueChange={setModel} disabled={key !== "all"}>
              <SelectTrigger size="sm" className="w-44">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">All models</SelectItem>
                {report.models.map((m) => (
                  <SelectItem key={m.model} value={m.model}>{m.model}</SelectItem>
                ))}
              </SelectContent>
            </Select>
            {(report.keys?.length ?? 0) > 0 && (
              <Select value={key} onValueChange={setKey}>
                <SelectTrigger size="sm" className="w-40">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="all">All API keys</SelectItem>
                  {report.keys!.map((k) => (
                    <SelectItem key={k.key_id || "none"} value={k.key_id || "none"}>{keyLabel(k)}</SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}
            <ToggleGroup type="single" variant="outline" size="sm" value={metric} onValueChange={(v) => v && setMetric(v as Metric)}>
              {(Object.keys(METRICS) as Metric[]).map((k) => (
                <ToggleGroupItem key={k} value={k} className="px-2.5">{METRICS[k].label}</ToggleGroupItem>
              ))}
            </ToggleGroup>
          </CardAction>
        </CardHeader>
        <CardContent>
          <Heatmap report={report} metric={metric} model={model} apiKey={key} />
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>By model</CardTitle>
          <CardDescription>Each config counts on its own (two configs of one GGUF are two rows)</CardDescription>
        </CardHeader>
        <CardContent>
          {report.models.length === 0 ? (
            <Empty>
              <EmptyHeader>
                <EmptyTitle>No usage yet</EmptyTitle>
                <EmptyDescription>Counts start with the first request after this update.</EmptyDescription>
              </EmptyHeader>
            </Empty>
          ) : (
            <Table className="tabular">
              <TableHeader>
                <TableRow>
                  <TableHead>Model</TableHead>
                  <TableHead className="text-right">Requests</TableHead>
                  <TableHead className="text-right">Input</TableHead>
                  <TableHead className="text-right">Reused</TableHead>
                  <TableHead className="text-right">Output</TableHead>
                  <TableHead className="text-right">Total</TableHead>
                  <TableHead className="w-40">Share</TableHead>
                  <TableHead>Days</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {report.models.map((m) => {
                  const tot = m.input + m.output
                  return (
                    <TableRow key={m.model}>
                      <TableCell>
                        <div className="flex items-center gap-2 font-medium">
                          {m.model}
                          {m.model === report.current && <Badge variant="secondary">serving</Badge>}
                        </div>
                        {m.model_id && m.model_id !== m.model && <div className="text-xs text-muted-foreground">{m.model_id}</div>}
                      </TableCell>
                      <TableCell className="text-right">{fmt.n(m.requests)}</TableCell>
                      <TableCell className="text-right">{fmt.n(m.input)}</TableCell>
                      <TableCell className="text-right text-muted-foreground">{fmt.pct(m.input ? m.cached / m.input : null)}</TableCell>
                      <TableCell className="text-right">{fmt.n(m.output)}</TableCell>
                      <TableCell className="text-right font-medium">{fmt.n(tot)}</TableCell>
                      <TableCell>
                        <div className="flex items-center gap-2">
                          <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-muted">
                            <div className="h-full rounded-full bg-chart-1" style={{ width: `${grand ? (tot / grand) * 100 : 0}%` }} />
                          </div>
                          <span className="w-10 text-right text-xs text-muted-foreground">{fmt.pct(grand ? tot / grand : null)}</span>
                        </div>
                      </TableCell>
                      <TableCell className="text-xs text-muted-foreground">
                        {m.days} · {fmtDay(m.first)} – {fmtDay(m.last)}
                      </TableCell>
                    </TableRow>
                  )
                })}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>

      <KeysCard report={report} grand={grand} />
    </div>
  )
}

function keyLabel(k: KeyRow) {
  if (k.key_id === "") return "No key"
  return k.name || k.key_id
}

function KeysCard({ report, grand }: { report: Report; grand: number }) {
  const keys = report.keys ?? []
  return (
    <Card>
      <CardHeader>
        <CardTitle>By API key</CardTitle>
        <CardDescription>
          Tokens per key over every model (a dashboard chat counts under the key it signed in with); counted since
          this table was added
        </CardDescription>
      </CardHeader>
      <CardContent>
        {keys.length === 0 ? (
          <Empty>
            <EmptyHeader>
              <EmptyTitle>No usage by key yet</EmptyTitle>
              <EmptyDescription>Counts start with the next request.</EmptyDescription>
            </EmptyHeader>
          </Empty>
        ) : (
          <Table className="tabular">
            <TableHeader>
              <TableRow>
                <TableHead>Key</TableHead>
                <TableHead className="text-right">Requests</TableHead>
                <TableHead className="text-right">Input</TableHead>
                <TableHead className="text-right">Reused</TableHead>
                <TableHead className="text-right">Output</TableHead>
                <TableHead className="text-right">Total</TableHead>
                <TableHead className="text-right">Today</TableHead>
                <TableHead className="text-right">30 days</TableHead>
                <TableHead className="w-40">Share</TableHead>
                <TableHead>Last used</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {keys.map((k) => {
                const tot = k.input + k.output
                return (
                  <TableRow key={k.key_id || "none"}>
                    <TableCell>
                      <div className={`flex items-center gap-2 font-medium ${k.key_id === "" ? "text-muted-foreground" : ""}`}>
                        {keyLabel(k)}
                        {k.role && <Badge variant="outline">{k.role}</Badge>}
                        {k.revoked && <Badge variant="destructive">revoked</Badge>}
                      </div>
                      {k.prefix && <div className="text-xs text-muted-foreground">{k.prefix}…</div>}
                    </TableCell>
                    <TableCell className="text-right">{fmt.n(k.requests)}</TableCell>
                    <TableCell className="text-right">{fmt.n(k.input)}</TableCell>
                    <TableCell className="text-right text-muted-foreground">{fmt.pct(k.input ? k.cached / k.input : null)}</TableCell>
                    <TableCell className="text-right">{fmt.n(k.output)}</TableCell>
                    <TableCell className="text-right font-medium">{fmt.n(tot)}</TableCell>
                    <TableCell className="text-right">{fmt.compact(k.today.input + k.today.output)}</TableCell>
                    <TableCell className="text-right">{fmt.compact(k.last30.input + k.last30.output)}</TableCell>
                    <TableCell>
                      <div className="flex items-center gap-2">
                        <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-muted">
                          <div className="h-full rounded-full bg-chart-1" style={{ width: `${grand ? (tot / grand) * 100 : 0}%` }} />
                        </div>
                        <span className="w-10 text-right text-xs text-muted-foreground">{fmt.pct(grand ? tot / grand : null)}</span>
                      </div>
                    </TableCell>
                    <TableCell className="text-xs text-muted-foreground">{fmtDay(k.last)}</TableCell>
                  </TableRow>
                )
              })}
            </TableBody>
          </Table>
        )}
      </CardContent>
    </Card>
  )
}

// ---- the heat map: up to 53 week columns (Sunday on top), five shades by quartile of the active days. The squares
// grow to fill the card's width; when even the smallest squares do not fit, the oldest weeks are left out.
const LEVELS = ["bg-muted", "bg-chart-1/25", "bg-chart-1/50", "bg-chart-1/75", "bg-chart-1"]
const WEEKDAYS = ["", "Mon", "", "Wed", "", "Fri", ""]
const LABEL_W = 28 // px: the weekday column
const GAP = 3 // px between squares
const MIN_CELL = 9 // px: below this, fewer weeks instead of smaller squares

function useWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  const [width, setWidth] = useState(0)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const ro = new ResizeObserver(([e]) => setWidth(Math.floor(e.contentRect.width)))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  return [ref, width] as const
}

function Heatmap({ report, metric, model, apiKey }: { report: Report; metric: Metric; model: string; apiKey: string }) {
  const of = METRICS[metric].of
  const { weeks, months, cuts, yearTotal, active } = useMemo(() => {
    const byDay = new Map(report.daily.map((d) => [d.day, d]))
    const value = (d?: Day) => {
      if (!d) return 0
      if (apiKey !== "all") {
        // a key's days are counted over every model (the key table has no per-day split by model)
        const c = d.keys?.[apiKey === "none" ? "" : apiKey]
        return c ? of(c) : 0
      }
      if (model === "all") return of(d)
      const c = d.models[model]
      return c ? of(c) : 0
    }
    const end = parseDay(report.today)
    const start = new Date(end)
    start.setDate(start.getDate() - 52 * 7 - end.getDay()) // a Sunday, 53 columns back
    const weeks: Cell[][] = []
    const months: { col: number; label: string }[] = []
    for (let cur = new Date(start), col = 0; cur <= end || cur.getDay() !== 0; col++) {
      const week = []
      for (let i = 0; i < 7; i++) {
        const iso = toIso(cur)
        const d = byDay.get(iso)
        week.push({ day: iso, date: new Date(cur), v: value(d), d, future: cur > end })
        if (cur.getDate() === 1) {
          const label = cur.toLocaleDateString(undefined, { month: "short" })
          if (!months.length || col - months[months.length - 1].col >= 3) months.push({ col, label })
        }
        cur.setDate(cur.getDate() + 1)
      }
      weeks.push(week)
    }
    const vals = weeks.flat().filter((c) => !c.future && c.v > 0).map((c) => c.v).sort((a, b) => a - b)
    const q = (p: number) => vals[Math.min(vals.length - 1, Math.floor(p * vals.length))] ?? 0
    return { weeks, months, cuts: [q(0.25), q(0.5), q(0.75)], yearTotal: vals.reduce((a, b) => a + b, 0), active: vals.length }
  }, [report, of, model, apiKey])

  const level = (v: number) => (v <= 0 ? 0 : v <= cuts[0] ? 1 : v <= cuts[1] ? 2 : v <= cuts[2] ? 3 : 4)

  // as many of the latest weeks as fit at MIN_CELL or larger (all of them on any normal screen)
  const [box, width] = useWidth<HTMLDivElement>()
  const fit = width ? Math.max(4, Math.floor((width - LABEL_W + GAP) / (MIN_CELL + GAP))) : weeks.length
  const first = Math.max(0, weeks.length - fit)
  const shown = weeks.slice(first)
  // a month's label sits over its first week; one cut off at the left edge is dropped unless it has room
  const labels = months.map((m) => ({ ...m, col: m.col - first })).filter((m) => m.col >= 0 && (m.col > 0 || first === 0))

  return (
    <div className="flex min-w-0 flex-col gap-3">
      <div ref={box} className="w-full min-w-0">
        {width > 0 && (
          <div className="grid w-full" style={{ gridTemplateColumns: `${LABEL_W}px repeat(${shown.length}, minmax(0, 1fr))`, gap: GAP }}>
            {/* month labels */}
            <div />
            {shown.map((_, col) => {
              const m = labels.find((x) => x.col === col)
              return (
                <div key={col} className="relative h-4 text-[10px] text-muted-foreground">
                  {m && <span className="absolute left-0 whitespace-nowrap">{m.label}</span>}
                </div>
              )
            })}
            {Array.from({ length: 7 }, (_, row) => (
              <Row key={row} row={row} weeks={shown} level={level} metric={metric} model={apiKey !== "all" ? "all" : model} apiKey={apiKey} today={report.today} />
            ))}
          </div>
        )}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
        <span>
          {fmt.n(yearTotal)} {METRICS[metric].label.toLowerCase()} tokens in the last year · {active} active days
        </span>
        <span className="flex items-center gap-1">
          Less
          {LEVELS.map((c) => (
            <span key={c} className={`size-[11px] rounded-[2px] ${c}`} />
          ))}
          More
        </span>
      </div>
    </div>
  )
}

type Cell = { day: string; date: Date; v: number; d?: Day; future: boolean }

function Row({ row, weeks, level, metric, model, apiKey, today }: {
  row: number
  weeks: Cell[][]
  level: (v: number) => number
  metric: Metric
  model: string
  apiKey: string
  today: string
}) {
  return (
    <>
      <div className="flex items-center justify-end pr-1 text-[10px] leading-none text-muted-foreground">{WEEKDAYS[row]}</div>
      {weeks.map((w) => {
        const c = w[row]
        if (c.future) return <div key={c.day} className="aspect-square w-full" />
        return (
          <Tooltip key={c.day}>
            <TooltipTrigger asChild>
              <div className={`aspect-square w-full rounded-[2px] ${LEVELS[level(c.v)]} ${c.day === today ? "ring-1 ring-foreground/40" : ""}`} />
            </TooltipTrigger>
            <TooltipContent>
              <DayTip c={c} metric={metric} model={model} apiKey={apiKey} />
            </TooltipContent>
          </Tooltip>
        )
      })}
    </>
  )
}

function DayTip({ c, metric, model, apiKey }: { c: { date: Date; v: number; d?: Day }; metric: Metric; model: string; apiKey: string }) {
  const title = c.date.toLocaleDateString(undefined, { weekday: "short", year: "numeric", month: "short", day: "numeric" })
  if (apiKey !== "all") {
    const k = c.d?.keys?.[apiKey === "none" ? "" : apiKey]
    return (
      <div className="tabular">
        <div className="font-medium">{title}</div>
        <div>
          {k && c.v > 0 ? (
            <>
              {fmt.n(c.v)} {METRICS[metric].label.toLowerCase()} tokens · {fmt.n(k.input)} in · {fmt.n(k.output)} out ·{" "}
              {fmt.n(k.requests)} req
            </>
          ) : (
            "No tokens with this key"
          )}
        </div>
      </div>
    )
  }
  if (!c.d || c.v === 0)
    return (
      <div className="tabular">
        <div className="font-medium">{title}</div>
        <div>No tokens{model !== "all" ? ` on ${model}` : ""}</div>
      </div>
    )
  const shown = model === "all" ? c.d : c.d.models[model]
  const per = Object.entries(c.d.models).sort((a, b) => METRICS[metric].of(b[1]) - METRICS[metric].of(a[1]))
  return (
    <div className="grid gap-1 tabular">
      <div className="font-medium">{title}</div>
      <div>
        {fmt.n(c.v)} {METRICS[metric].label.toLowerCase()} tokens
        {shown && <> · {fmt.n(shown.input)} in · {fmt.n(shown.output)} out · {fmt.n(shown.requests)} req</>}
      </div>
      {model === "all" && per.length > 1 && (
        <div className="grid gap-0.5 opacity-80">
          {per.map(([name, m]) => (
            <div key={name} className="flex justify-between gap-4">
              <span>{name}</span>
              <span>{fmt.n(METRICS[metric].of(m))}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

function parseDay(s: string) {
  const [y, m, d] = s.split("-").map(Number)
  return new Date(y, m - 1, d)
}
function toIso(d: Date) {
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`
}
function isoDaysAgo(today: string, n: number) {
  const d = parseDay(today)
  d.setDate(d.getDate() - n)
  return toIso(d)
}
function fmtDay(s: string) {
  return parseDay(s).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" })
}
