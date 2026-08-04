/**
 * Summary statistics over a latency sample.
 *
 * Percentiles use linear interpolation between order statistics rather than
 * nearest rank. On the short samples this module usually sees, a hundred or so
 * gaps, nearest rank makes p99 and max the same value, which hides exactly the
 * tail a latency report exists to show.
 */
export interface Distribution {
  readonly count: number;
  readonly meanMs: number;
  readonly stdDevMs: number;
  readonly minMs: number;
  readonly maxMs: number;
  readonly p50Ms: number;
  readonly p90Ms: number;
  readonly p95Ms: number;
  readonly p99Ms: number;
  /** Sum of every sample. Kept because several invariants in this module are checked against it. */
  readonly totalMs: number;
}

/** Percentile of an ascending sorted array, interpolated. `p` is a fraction in [0, 1]. */
export function percentile(sorted: readonly number[], p: number): number {
  const n = sorted.length;
  if (n === 0) return Number.NaN;
  const first = sorted[0] ?? Number.NaN;
  if (n === 1) return first;
  const position = (n - 1) * p;
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  const low = sorted[lower] ?? first;
  const high = sorted[upper] ?? low;
  if (lower === upper) return low;
  return low + (high - low) * (position - lower);
}

/** Summarise a sample. Returns null for an empty sample, because a zero count percentile is a lie. */
export function summarize(samples: readonly number[]): Distribution | null {
  if (samples.length === 0) return null;
  const sorted = [...samples].sort((a, b) => a - b);
  let total = 0;
  for (const value of sorted) total += value;
  const mean = total / sorted.length;
  let sumSquares = 0;
  for (const value of sorted) sumSquares += (value - mean) ** 2;
  return {
    count: sorted.length,
    meanMs: mean,
    stdDevMs: Math.sqrt(sumSquares / sorted.length),
    minMs: sorted[0] ?? Number.NaN,
    maxMs: sorted[sorted.length - 1] ?? Number.NaN,
    p50Ms: percentile(sorted, 0.5),
    p90Ms: percentile(sorted, 0.9),
    p95Ms: percentile(sorted, 0.95),
    p99Ms: percentile(sorted, 0.99),
    totalMs: total,
  };
}
