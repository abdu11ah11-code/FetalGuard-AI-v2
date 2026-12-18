const MINUTES = 10
const SPS = 2 // samples per second
const N = MINUTES * 60 * SPS
const W = 1200
const FHR_H = 240
const UC_H = 90

function rng(seed: number) {
  return () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296
    return seed / 4294967296
  }
}

const bump = (t: number, centre: number, width: number) => Math.exp(-(((t - centre) / width) ** 2))

export function buildTrace() {
  const r = rng(7)
  let drift = 0
  const fhr: number[] = []
  const uc: number[] = []
  for (let i = 0; i < N; i++) {
    const t = i / SPS
    drift = drift * 0.96 + (r() - 0.5) * 1.6
    const jitter = (r() - 0.5) * 4.2
    const accel = 21 * bump(t, 95, 11) + 18 * bump(t, 318, 10) + 16 * bump(t, 505, 9)
    fhr.push(138 + drift + jitter + accel)
    const contraction = 58 * bump(t, 175, 32) + 52 * bump(t, 420, 30)
    uc.push(12 + contraction + (r() - 0.5) * 2.4)
  }
  const x = (i: number) => (i / (N - 1)) * W
  const yF = (v: number) => FHR_H - ((v - 100) / 80) * FHR_H
  const yU = (v: number) => UC_H - (v / 100) * UC_H
  const path = (vals: number[], y: (v: number) => number) =>
    vals.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join('')
  return { fhr: path(fhr, yF), uc: path(uc, yU) }
}
