/**
 * Chinchilla-style parametric loss (Hoffmann et al. 2022, §3.3, Eq. 2):
 *
 *   L(N, D) = E + A / N^α + B / D^β
 *
 * N is the parameter count, D the number of training tokens. With the training-compute
 * approximation C ≈ 6ND, minimising L along a fixed C gives the closed form of Eq. 4:
 *
 *   N*(C) = G (C/6)^a,  D*(C) = G⁻¹ (C/6)^b,  G = (αA / (βB))^{1/(α+β)},  a = β/(α+β),  b = α/(α+β).
 *
 * These are empirical fits to one family of training runs, not laws; the three coefficient sets
 * below disagree enough to change the recommended model size several-fold.
 */
export interface LossFit {
  E: number;
  A: number;
  B: number;
  alpha: number;
  beta: number;
}

/**
 * 0: Hoffmann et al. 2022 as printed (two decimals).
 * 1: the same fit unrounded, as quoted in Besiroglu et al. 2024, Table 1.
 * 2: Besiroglu et al. 2024 refit of the reconstructed data, Eq. 3.
 */
export const FITS: readonly LossFit[] = [
  { E: 1.69, A: 406.4, B: 410.7, alpha: 0.34, beta: 0.28 },
  { E: 1.6934, A: 406.4, B: 410.7, alpha: 0.3392, beta: 0.2849 },
  { E: 1.8172, A: 482.01, B: 2085.43, alpha: 0.3478, beta: 0.3658 },
];

/** FLOPs per parameter per training token: 2 in the forward pass, 4 in the backward pass. */
export const FLOPS_PER_PARAMETER_TOKEN = 6;
/** The “about 20 tokens per parameter” rule of thumb (Hoffmann et al. 2022, Table 3). */
export const RULE_TOKENS_PER_PARAMETER = 20;
/** Kaplan et al. 2020 allocation exponent N ∝ C^0.73, as listed in Hoffmann et al. Table 2. */
export const KAPLAN_A = 0.73;

export const trainingFlops = (N: number, D: number) => FLOPS_PER_PARAMETER_TOKEN * N * D;

export function lossTerms(fit: LossFit, N: number, D: number) {
  const model = fit.A / N ** fit.alpha,
    data = fit.B / D ** fit.beta;
  return { model, data, loss: fit.E + model + data };
}
export const loss = (fit: LossFit, N: number, D: number) => lossTerms(fit, N, D).loss;

/** Loss of a model with N parameters when the budget C fixes D = C / (6N). */
export const isoFlopLoss = (fit: LossFit, C: number, N: number) =>
  loss(fit, N, C / (FLOPS_PER_PARAMETER_TOKEN * N));

/**
 * d L / d ln N along a fixed budget, from the terms directly (not from the closed form):
 * −α·A/N^α + β·B/D^β with D = C/(6N). Zero at the optimum.
 */
export function isoFlopSlope(fit: LossFit, C: number, N: number) {
  const { model, data } = lossTerms(fit, N, C / (FLOPS_PER_PARAMETER_TOKEN * N));
  return -fit.alpha * model + fit.beta * data;
}

export function optimum(fit: LossFit, C: number) {
  const a = fit.beta / (fit.alpha + fit.beta),
    b = fit.alpha / (fit.alpha + fit.beta),
    G = ((fit.alpha * fit.A) / (fit.beta * fit.B)) ** (1 / (fit.alpha + fit.beta)),
    base = C / FLOPS_PER_PARAMETER_TOKEN,
    N = G * base ** a,
    D = base ** b / G;
  return { a, b, G, N, D, loss: loss(fit, N, D) };
}

/** C = 6N·(20N) = 120N², so N = √(C/120) and D = 20N. */
export function ruleAllocation(C: number) {
  const N = Math.sqrt(C / (FLOPS_PER_PARAMETER_TOKEN * RULE_TOKENS_PER_PARAMETER));
  return { N, D: RULE_TOKENS_PER_PARAMETER * N };
}

/** log₁₀ N of the lowest point on an evenly spaced grid of log₁₀ N, as an independent check. */
export function gridMinimum(fit: LossFit, C: number, from: number, to: number, count: number) {
  let best = from,
    lowest = Infinity;
  for (let i = 0; i < count; i++) {
    const x = from + ((to - from) * i) / (count - 1),
      value = isoFlopLoss(fit, C, 10 ** x);
    if (value < lowest) {
      lowest = value;
      best = x;
    }
  }
  return best;
}
