/**
 * Test-time compute for one question with a fixed answer set. Every sample is drawn
 * independently from the same answer distribution:
 *   [correct, recurring wrong answer A, recurring wrong answer B, scattered wrong answers]
 * “Scattered” answers are wrong and pairwise different, so each of them gets exactly one vote.
 */
export type Mix = [number, number, number, number];

/** Weights → probabilities; an all-zero input falls back to the uniform mix. */
export function normalizeMix(weights: number[]): Mix {
  const clean = weights.slice(0, 4).map((w) => Math.max(0, w)),
    total = clean.reduce((a, b) => a + b, 0);
  if (!(total > 0)) return [0.25, 0.25, 0.25, 0.25];
  return clean.map((w) => w / total) as Mix;
}

/** Probability that at least one of k independent samples is correct (a perfect checker). */
export const passAtK = (p: number, k: number) => 1 - (1 - p) ** k;

/**
 * Unbiased pass@k from n samples of which c are correct (Chen et al. 2021, Eq. 1), in the
 * numerically stable product form 1 − Π_{i=n−c+1..n} (1 − k/i).
 */
export function passAtKEstimate(n: number, c: number, k: number) {
  if (k > n) throw new Error('k must not exceed n');
  if (n - c < k) return 1;
  let product = 1;
  for (let i = n - c + 1; i <= n; i++) product *= 1 - k / i;
  return 1 - product;
}

/** The plug-in estimate 1 − (1 − c/n)^k, which underestimates pass@k on average. */
export const passAtKPlugIn = (n: number, c: number, k: number) => 1 - (1 - c / n) ** k;

const logFactorial = (() => {
  const table = [0];
  for (let i = 1; i <= 200; i++) table.push(table[i - 1] + Math.log(i));
  return (n: number) => table[n];
})();

/** log of p^count, with 0^0 = 1 and 0^k = 0 for k > 0. */
const logPower = (p: number, count: number) =>
  count === 0 ? 0 : p > 0 ? count * Math.log(p) : -Infinity;

/** Probability of each answer category being the vote winner. */
export interface VoteOutcome {
  correct: number;
  wrongA: number;
  wrongB: number;
  scattered: number;
}

/**
 * Exact plurality vote over n samples (Self-Consistency: argmax_a Σ 1[a_i = a]). Ties are broken
 * uniformly at random among the tied answers, so each tied answer wins with equal probability.
 * Enumerates every count vector (c, a, b, s) with c + a + b + s = n and its multinomial weight.
 */
export function majorityVote(mix: Mix, n: number): VoteOutcome {
  const [p, qa, qb, qs] = mix,
    out: VoteOutcome = { correct: 0, wrongA: 0, wrongB: 0, scattered: 0 };
  for (let c = 0; c <= n; c++)
    for (let a = 0; a + c <= n; a++)
      for (let b = 0; a + b + c <= n; b++) {
        const s = n - a - b - c,
          logWeight =
            logFactorial(n) -
            logFactorial(c) -
            logFactorial(a) -
            logFactorial(b) -
            logFactorial(s) +
            logPower(p, c) +
            logPower(qa, a) +
            logPower(qb, b) +
            logPower(qs, s);
        if (logWeight === -Infinity) continue;
        const weight = Math.exp(logWeight),
          top = Math.max(c, a, b, s > 0 ? 1 : 0);
        if (top >= 2) {
          const tied = [c, a, b].filter((v) => v === top).length;
          if (c === top) out.correct += weight / tied;
          if (a === top) out.wrongA += weight / tied;
          if (b === top) out.wrongB += weight / tied;
        } else {
          // Every answer present has one vote: each scattered answer ties with the named ones.
          const tied = [c, a, b].filter((v) => v === 1).length + s;
          if (c === 1) out.correct += weight / tied;
          if (a === 1) out.wrongA += weight / tied;
          if (b === 1) out.wrongB += weight / tied;
          out.scattered += (weight * s) / tied;
        }
      }
  return out;
}

/**
 * Best-of-N with an imperfect checker: each sample passes with probability a if correct and b if
 * wrong; one passing sample is submitted at random, or a random sample if none passes.
 *   P = (1 − (1 − q)^N) · pa/q + (1 − q)^N · p(1 − a)/(1 − q),   q = pa + (1 − p)b
 */
export function bestOfN(p: number, a: number, b: number, n: number) {
  const q = p * a + (1 - p) * b,
    none = (1 - q) ** n,
    precision = q > 0 ? (p * a) / q : 0,
    fallback = q < 1 ? (p * (1 - a)) / (1 - q) : 0;
  return (1 - none) * precision + none * fallback;
}

/** Large-N limit of best-of-N: the checker's precision pa / (pa + (1 − p)b). */
export function checkerPrecision(p: number, a: number, b: number) {
  const q = p * a + (1 - p) * b;
  return q > 0 ? (p * a) / q : 0;
}

/** Category of one sample for a uniform number u ∈ [0, 1), walking the mix in order. */
export function drawCategory(mix: Mix, u: number) {
  let total = 0;
  for (let i = 0; i < mix.length; i++) {
    total += mix[i];
    if (u < total) return i;
  }
  for (let i = mix.length - 1; i >= 0; i--) if (mix[i] > 0) return i;
  return 0;
}
