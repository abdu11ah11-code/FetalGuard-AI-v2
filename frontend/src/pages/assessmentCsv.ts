const KAGGLE: Record<string, string> = {
  'baseline value': 'LB', accelerations: 'AC', fetal_movement: 'FM', uterine_contractions: 'UC',
  light_decelerations: 'DL', severe_decelerations: 'DS', prolongued_decelerations: 'DP',
  abnormal_short_term_variability: 'ASTV', mean_value_of_short_term_variability: 'MSTV',
  percentage_of_time_with_abnormal_long_term_variability: 'ALTV', mean_value_of_long_term_variability: 'MLTV',
  histogram_width: 'Width', histogram_min: 'Min', histogram_max: 'Max', histogram_number_of_peaks: 'Nmax',
  histogram_number_of_zeroes: 'Nzeros', histogram_mode: 'Mode', histogram_mean: 'Mean',
  histogram_median: 'Median', histogram_variance: 'Variance', histogram_tendency: 'Tendency',
}

export function numeric(value: string) {
  return /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(value.trim()) && Number.isFinite(Number(value))
}

export function parseCells(text: string) {
  const rows: string[][] = []
  let row: string[] = [], cell = '', quoted = false
  for (let i = 0; i <= text.length; i++) {
    const c = text[i] ?? '\n'
    if (c === '"') {
      if (quoted && text[i+1] === '"') { cell += '"'; i++ }
      else quoted = !quoted
    } else if (!quoted && (c === ',' || c === '\n')) {
      row.push(cell.trim())
      cell = ''
      if (c === '\n') {
        if (row.length > 1 || row[0]) rows.push(row)
        row = []
      }
    } else cell += c
  }
  return { rows, quoted, row }
}

export function inspectCsv(text: string, keys: string[]) {
  const { rows, quoted, row } = parseCells(text)
  const headers = rows.shift() ?? []
  const columns = headers.map(h => (KAGGLE[h.toLowerCase()] ?? h).toLowerCase())
  const errors: string[] = []
  if (quoted) errors.push('Unclosed quote at row '+(rows.length+2)+', column '+(row.length+1))
  if (!rows.length) errors.push('No data rows found.')
  const indexes = keys.map(k => columns.indexOf(k.toLowerCase()))
  keys.forEach((key,i) => {
    if (indexes[i] < 0) errors.push('Row 1 · Missing column '+key)
    else if (columns.lastIndexOf(key.toLowerCase()) !== indexes[i]) errors.push('Row 1 · Duplicate column '+key)
  })
  if (!errors.length) rows.some((cells,i) => {
    if (cells.length !== headers.length) errors.push('Row '+(i+2)+' · Check column '+(Math.min(cells.length,headers.length)+1)+' (unexpected column count)')
    indexes.forEach((col,j) => {
      if (!numeric(cells[col] ?? '')) errors.push('Row '+(i+2)+' · '+keys[j]+' requires a number.')
    })
    return errors.length >= 10
  })
  return { headers, count: rows.length, errors }
}
