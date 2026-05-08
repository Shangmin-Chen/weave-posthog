import { useEffect, useState } from 'react'

function Stat({ label, value }) {
  return (
    <div>
      <div className="text-muted">{label}</div>
      <div className="font-mono text-ink">{value}</div>
    </div>
  )
}

export default function App() {
  const [data, setData] = useState(null)

  useEffect(() => {
    Promise.all([
      fetch('/candidates.json').then((r) => r.json()),
      fetch('/annotations.json').then((r) => r.json()),
      fetch('/meta.json').then((r) => r.json()),
    ])
      .then(([candidates, annotations, meta]) => {
        const annoMap = Object.fromEntries(annotations.map((a) => [a.login, a]))
        const top5 = candidates
          .slice(0, 5)
          .map((c) => ({ ...c, ...annoMap[c.login] }))
        setData({ top5, meta })
      })
      .catch(() => setData({ error: true }))
  }, [])

  if (!data) {
    return (
      <div className="min-h-screen bg-page p-8 font-sans text-muted">
        Loading…
      </div>
    )
  }

  if (data.error) {
    return (
      <div className="min-h-screen bg-page p-8 font-sans text-ink">
        Could not load data. Ensure{' '}
        <code className="rounded bg-accent-soft px-1 text-sm">public/*.json</code>{' '}
        exists and run from Vite (<code className="rounded bg-accent-soft px-1 text-sm">npm run dev</code>
        ).
      </div>
    )
  }

  const { top5, meta } = data

  return (
    <div className="min-h-screen bg-page font-sans text-ink antialiased">
      <div className="mx-auto max-w-[1400px] px-4 py-6 lg:px-8">
        <header className="mb-6 border-b border-border pb-5">
          <h1 className="text-2xl font-semibold text-ink lg:text-3xl">
            PostHog Engineering Impact — Last 90 Days
          </h1>
          <p className="mt-1 text-sm text-muted">
            Window {meta.window_start} → {meta.window_end} · Pool size{' '}
            {meta.pool_size}
          </p>
        </header>

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-5">
          {top5.map((row) => {
            const login = row.login
            const evidence = row.evidence ?? {}
            const signals = row.signals ?? {}
            const pattern = row.pattern ?? '—'
            const summary = row.summary ?? '—'
            const score = Number(row.score)

            return (
              <div
                key={login}
                className="flex flex-col gap-3 rounded-lg border border-border bg-white p-5"
              >
                <div className="flex items-center gap-3">
                  <img
                    src={`https://github.com/${login}.png?size=64`}
                    className="h-12 w-12 shrink-0 rounded-full"
                    alt=""
                  />
                  <div className="min-w-0">
                    <div className="flex items-baseline gap-2">
                      <span className="text-xl font-semibold text-ink">
                        {login}
                      </span>
                      <span className="text-sm text-muted">#{row.rank}</span>
                    </div>
                    <a
                      href={`https://github.com/${login}`}
                      target="_blank"
                      rel="noreferrer"
                      className="text-xs text-accent hover:underline"
                    >
                      github.com/{login}
                    </a>
                  </div>
                </div>

                <div>
                  <div className="mb-1 flex justify-between text-xs text-muted">
                    <span>Impact score</span>
                    <span className="font-mono text-ink">
                      {score.toFixed(3)}
                    </span>
                  </div>
                  <div className="h-2 rounded-full bg-accent-soft">
                    <div
                      className="h-2 rounded-full bg-accent"
                      style={{ width: `${Math.min(100, Math.max(0, score * 100))}%` }}
                    />
                  </div>
                </div>

                <span className="self-start rounded-full bg-accent-soft px-2 py-1 text-xs font-medium text-accent">
                  {String(pattern).replace(/_/g, ' ')}
                </span>

                <p className="text-sm leading-relaxed text-ink">{summary}</p>

                <div className="grid grid-cols-2 gap-2 border-t border-border pt-2 text-xs">
                  <Stat
                    label="Merged PRs"
                    value={signals.merged_prs_authored ?? '—'}
                  />
                  <Stat label="Reviewed" value={signals.prs_reviewed ?? '—'} />
                  <Stat
                    label="Mentions"
                    value={signals.inbound_mentions ?? '—'}
                  />
                  <Stat
                    label="Strict touches"
                    value={signals.strict_codeowners_touches ?? '—'}
                  />
                </div>

                <div className="text-xs">
                  <div className="mb-1 text-muted">Top shipped PRs:</div>
                  <div className="flex flex-col gap-1">
                    {(evidence.top_authored_pr_numbers ?? [])
                      .slice(0, 3)
                      .map((n, i) => (
                        <a
                          key={`${n}-${i}`}
                          href={`https://github.com/PostHog/posthog/pull/${n}`}
                          target="_blank"
                          rel="noreferrer"
                          className="truncate text-accent hover:underline"
                        >
                          #{n} {evidence.top_authored_pr_titles?.[i] || ''}
                        </a>
                      ))}
                  </div>
                </div>
              </div>
            )
          })}
        </div>

        <details className="mt-8 rounded-lg border border-border bg-white p-5">
          <summary className="cursor-pointer font-medium text-ink select-none">
            How was this calculated?
          </summary>
          <div className="mt-4 space-y-3 text-sm text-ink">
            <div>
              <h3 className="mb-1 font-medium">Five weighted signals</h3>
              <ul className="list-inside list-disc space-y-1 text-sm text-muted">
                <li>
                  <span className="text-ink">Inbound mentions (30%)</span> —
                  hardest to game
                </li>
                <li>
                  <span className="text-ink">Distinct authors reviewed (25%)</span>{' '}
                  — multiplier on others
                </li>
                <li>
                  <span className="text-ink">Lines shipped (20%)</span> — capped
                  500/PR, code only
                </li>
                <li>
                  <span className="text-ink">Strict CODEOWNERS touches (15%)</span>{' '}
                  — high-risk paths
                </li>
                <li>
                  <span className="text-ink">Revert rate inverted (10%)</span> —
                  reliability
                </li>
              </ul>
              {meta.weights && (
                <table className="mt-3 w-full max-w-md border border-border text-left text-xs">
                  <thead>
                    <tr className="border-b border-border bg-accent-soft/40">
                      <th className="px-2 py-1.5 font-medium text-ink">
                        Signal key
                      </th>
                      <th className="px-2 py-1.5 font-medium text-ink">Weight</th>
                    </tr>
                  </thead>
                  <tbody className="text-muted">
                    {Object.entries(meta.weights).map(([k, v]) => (
                      <tr
                        key={k}
                        className="border-b border-border last:border-b-0"
                      >
                        <td className="px-2 py-1.5 font-mono text-[11px] text-ink">
                          {k}
                        </td>
                        <td className="px-2 py-1.5">{Number(v).toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
            <div>
              <h3 className="mb-1 font-medium">Sieve filters</h3>
              <p className="text-muted">
                Bots removed by suffix/explicit list. Activity floor: ≥5 merged
                PRs. Engagement floor: active in ≥2 of 3 months. Docs-only
                authors removed.
              </p>
            </div>
            <div>
              <h3 className="mb-1 font-medium">Limitations addressed</h3>
              <ul className="list-inside list-disc space-y-1 text-sm text-muted">
                {(meta.notes ?? []).map((n, i) => (
                  <li key={i}>{n}</li>
                ))}
              </ul>
            </div>
          </div>
        </details>
      </div>
    </div>
  )
}
