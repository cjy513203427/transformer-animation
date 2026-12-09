import { softmax, type Matrix } from './attention';

/*
 * 缓存装不下时的两种省法（原书 22.8）：淘汰一部分 K/V 条目，或者用更少的位存每个数。
 * 一个注意力头、16 个已缓存位置、每头 4 维的教学构造，不是训练好的模型。
 */

export const HISTORY = 16;
export const HEAD_DIM = 4;
/** StreamingLLM keeps the first 4 tokens as attention sinks. */
export const SINKS = 4;
export const BUDGETS = [6, 8, 10] as const;
export type Budget = (typeof BUDGETS)[number];
export const POLICIES = ['window', 'sink', 'h2o'] as const;
export type Policy = (typeof POLICIES)[number];
export const BITS = [2, 4, 8] as const;
export type Bits = (typeof BITS)[number];
export const AXES = ['token', 'channel'] as const;
export type Axis = (typeof AXES)[number];
/** Key channel given an outlier offset in the toy history. */
export const OUTLIER_CHANNEL = 2;
/** Bits of a full-precision cached number and of each scale or zero point (FP16). */
export const FULL_BITS = 16;

/** Deterministic quarter steps in [−1, 1]: teaching numbers, not trained activations. */
function seeded(rows: number, cols: number, seed: number): Matrix {
  let state = seed >>> 0;
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return ((state >>> 16) % 9) / 4 - 1;
    }),
  );
}

const dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i], 0);

export interface History {
  q: Matrix;
  k: Matrix;
  v: Matrix;
}

/**
 * The cached history of one head. Two features are built in on purpose and labelled on the page:
 * every query leans on channel 0 and key 0 is large there, so position 0 draws attention like the
 * sinks StreamingLLM observed; key channel 2 sits near 10 for every token, like the per-channel key
 * outliers KIVI observed. Real models learn such patterns; here they are constructed.
 */
export function cacheHistory(): History {
  const q = seeded(HISTORY, HEAD_DIM, 7).map((row) => row.map((x, d) => (d === 0 ? x + 1.5 : x)));
  const k = seeded(HISTORY, HEAD_DIM, 19).map((row, t) =>
    row.map((x, d) => (d === OUTLIER_CHANNEL ? 10 + x / 2 : d === 0 && t === 0 ? 3.5 : x)),
  );
  const v = seeded(HISTORY, HEAD_DIM, 31);
  return { q, k, v };
}

/** One query reading only the cache entries in `keep`; Softmax renormalizes over what is left. */
export function attendSubset(q: number[], k: Matrix, v: Matrix, keep: number[]) {
  const weights = softmax(keep.map((j) => dot(q, k[j]) / Math.sqrt(q.length)));
  return {
    weights,
    output: v[0].map((_, d) => keep.reduce((s, j, i) => s + weights[i] * v[j][d], 0)),
  };
}

/** Causal attention weights of every query in the history: rows are queries, columns keys. */
export function causalWeights(h: History): Matrix {
  return h.q.map((q, t) => {
    const keep = Array.from({ length: t + 1 }, (_, j) => j);
    const { weights } = attendSubset(q, h.k, h.v, keep);
    return h.k.map((_, j) => (j <= t ? weights[j] : 0));
  });
}

/** H2O's score: attention each key has received so far, summed over the queries that saw it. */
export const accumulatedAttention = (weights: Matrix) =>
  weights[0].map((_, j) => weights.reduce((s, row) => s + row[j], 0));

const range = (from: number, to: number) =>
  Array.from({ length: Math.max(0, to - from) }, (_, i) => from + i);

/**
 * Positions kept under a budget: the most recent ones (window), the first SINKS plus the most
 * recent (StreamingLLM), or half most recent and half by accumulated attention (H2O, 50/50).
 */
export function keptPositions(policy: Policy, budget: number, accumulated: number[]): number[] {
  const n = accumulated.length;
  if (budget >= n) return range(0, n);
  if (policy === 'window') return range(n - budget, n);
  if (policy === 'sink') return [...range(0, SINKS), ...range(n - (budget - SINKS), n)];
  const recent = range(n - budget / 2, n);
  const heavy = range(0, n - budget / 2)
    .sort((a, b) => accumulated[b] - accumulated[a] || a - b)
    .slice(0, budget - recent.length);
  return [...heavy, ...recent].sort((a, b) => a - b);
}

export interface EvictionReport {
  policy: Policy;
  kept: number[];
  /** Share of the full-cache attention of the current query that falls on kept entries. */
  coverage: number;
  /** Largest |o − o_full| over the output dimensions of the current query. */
  error: number;
  output: number[];
}

/** The last query (the newest token) with a cache cut down to `budget` entries. */
export function evictionReports(h: History, budget: number) {
  const last = HISTORY - 1;
  const all = range(0, HISTORY);
  const full = attendSubset(h.q[last], h.k, h.v, all);
  const accumulated = accumulatedAttention(causalWeights(h));
  const reports: EvictionReport[] = POLICIES.map((policy) => {
    const kept = keptPositions(policy, budget, accumulated);
    const { output } = attendSubset(h.q[last], h.k, h.v, kept);
    return {
      policy,
      kept,
      coverage: kept.reduce((s, j) => s + full.weights[j], 0),
      error: Math.max(...output.map((o, d) => Math.abs(o - full.output[d]))),
      output,
    };
  });
  return { full, accumulated, reports };
}

export interface Quantized {
  codes: number[];
  scale: number;
  zero: number;
  restored: number[];
}

/**
 * Asymmetric min-max quantization of one group (KIVI's form): z = min, s = (max − min)/(2^b − 1),
 * code = round((x − z)/s), restored = code·s + z. A constant group keeps its value with s = 0.
 */
export function quantizeGroup(values: number[], bits: number): Quantized {
  const zero = Math.min(...values);
  const scale = (Math.max(...values) - zero) / (2 ** bits - 1);
  const codes = values.map((x) => (scale === 0 ? 0 : Math.round((x - zero) / scale)));
  return { codes, scale, zero, restored: codes.map((c) => c * scale + zero) };
}

/** Quantize a [tokens, channels] matrix with one group per token (row) or per channel (column). */
export function quantizeMatrix(m: Matrix, bits: number, axis: Axis) {
  if (axis === 'token') {
    const groups = m.map((row) => quantizeGroup(row, bits));
    return { restored: groups.map((g) => g.restored), groups };
  }
  const groups = m[0].map((_, c) =>
    quantizeGroup(
      m.map((row) => row[c]),
      bits,
    ),
  );
  return { restored: m.map((row, t) => row.map((_, c) => groups[c].restored[t])), groups };
}

const meanAbs = (a: Matrix, b: Matrix) =>
  a.flat().reduce((s, x, i) => s + Math.abs(x - b.flat()[i]), 0) / a.flat().length;

/** Cache bits for one head: codes for every K and V number, plus a scale and a zero per group. */
export const quantBits = (bits: number, kGroups: number, vGroups: number) =>
  2 * HISTORY * HEAD_DIM * bits + 2 * FULL_BITS * (kGroups + vGroups);

export interface QuantReport {
  axis: Axis;
  /** Mean |K̂ − K| and mean |V̂ − V|. */
  kError: number;
  vError: number;
  /** Largest |p̂ − p| over the newest query's attention weights when only K is quantized. */
  weightError: number;
  totalBits: number;
  restoredK: Matrix;
}

/**
 * K quantized per token or per channel; V per token (KIVI's choice for V). The weight error
 * quantizes K alone, so it measures what the K grouping does to the attention distribution.
 */
export function quantReports(h: History, bits: number): QuantReport[] {
  const last = HISTORY - 1;
  const all = range(0, HISTORY);
  const full = attendSubset(h.q[last], h.k, h.v, all);
  const v = quantizeMatrix(h.v, bits, 'token');
  return AXES.map((axis) => {
    const k = quantizeMatrix(h.k, bits, axis);
    const { weights } = attendSubset(h.q[last], k.restored, h.v, all);
    return {
      axis,
      kError: meanAbs(k.restored, h.k),
      vError: meanAbs(v.restored, h.v),
      weightError: Math.max(...weights.map((p, j) => Math.abs(p - full.weights[j]))),
      totalBits: quantBits(bits, k.groups.length, v.groups.length),
      restoredK: k.restored,
    };
  });
}

/** Full-precision cache bits for the same head: every K and V number in FP16. */
export const fullBits = () => 2 * HISTORY * HEAD_DIM * FULL_BITS;
