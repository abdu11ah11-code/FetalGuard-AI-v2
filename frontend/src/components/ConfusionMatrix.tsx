import { useState } from 'react'
import { CLASSES } from '../lib'

export function ConfusionMatrix({ matrix, compact = false, caption }: { matrix: number[][]; compact?: boolean; caption?: string }) {
  const [shares, setShares] = useState(!compact)
  return (
    <figure className="min-w-0 text-sm tabular-nums">
      <figcaption>{caption} Rows show expert labels. Columns show predictions.</figcaption>
      <label className="flex min-h-11 cursor-pointer items-center gap-2">
        <input type="checkbox" className="size-4 accent-teal-600" checked={shares} onChange={e => setShares(e.target.checked)} />
        Show percentages within each row
      </label>
      <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Confusion matrix">
        <table className="w-full border-separate border-spacing-1 text-center">
          <thead>
            <tr><th scope="col" rowSpan={2}>Expert</th><th scope="colgroup" colSpan={CLASSES.length}>Predicted</th></tr>
            <tr>{CLASSES.map(c => <th key={c} scope="col" className="px-1 font-normal">{c}</th>)}</tr>
          </thead>
          <tbody>{matrix.map((row, i) => {
            const total = row.reduce((sum, count) => sum + count, 0)
            return (
              <tr key={i}>
                <th scope="row" className="text-left font-normal">{CLASSES[i]}</th>
                {row.map((count, j) => {
                  const share = total ? count / total : 0
                  return (
                    <td key={j} className={`rounded-[10px] px-2 ${compact ? 'py-2' : 'py-4'} ${share >= .5 ? 'bg-teal-600 text-white' : count ? 'bg-teal-100 text-ink' : 'bg-page text-muted'}`}>
                      <strong className="text-base">{count}</strong>
                      {shares && <span className="block">{total ? `${(share * 100).toFixed(1)}%` : '—'}</span>}
                    </td>
                  )
                })}
              </tr>
            )
          })}</tbody>
        </table>
      </div>
    </figure>
  )
}
