// The sign-in screen, shown in place of the dashboard while the server requires a key and this browser has none.
import { KeyRound, Zap } from "lucide-react"
import { useState } from "react"

import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { signIn } from "@/lib/auth"

export function SignIn() {
  const [key, setKey] = useState("")
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function submit(e: React.FormEvent) {
    e.preventDefault()
    if (!key.trim() || busy) return
    setBusy(true)
    setError(await signIn(key.trim()).catch(() => "The server did not answer."))
    setBusy(false)
  }

  return (
    <div className="flex min-h-svh items-center justify-center p-4">
      <Card className="w-full max-w-sm">
        <CardHeader>
          <div className="mb-2 flex size-9 items-center justify-center rounded-lg bg-primary text-primary-foreground">
            <Zap className="size-4" />
          </div>
          <CardTitle>Sign in to bnk</CardTitle>
          <CardDescription>This server requires a key. Paste an admin key to open the dashboard.</CardDescription>
        </CardHeader>
        <CardContent>
          <form onSubmit={submit} className="grid gap-3">
            <div className="grid gap-1.5">
              <Label htmlFor="bnk-key">API key</Label>
              <Input
                id="bnk-key"
                type="password"
                autoComplete="current-password"
                autoFocus
                placeholder="bnk-…"
                value={key}
                onChange={(e) => setKey(e.target.value)}
                aria-invalid={error ? true : undefined}
              />
              {error && <p className="text-sm text-destructive">{error}</p>}
            </div>
            <Button type="submit" disabled={busy || !key.trim()}>
              <KeyRound />
              {busy ? "Signing in…" : "Sign in"}
            </Button>
            <p className="text-xs text-muted-foreground">
              Locked out? On the server: <code className="font-mono">.venv/bin/python -m serve.security new-key me</code> (docs/SECURITY.md)
            </p>
          </form>
        </CardContent>
      </Card>
    </div>
  )
}
