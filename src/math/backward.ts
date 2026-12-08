import { attention, matmul, transpose, W_K, W_Q, W_V, type Matrix } from './attention';

/**
 * Backpropagation through one scaled dot-product attention head, row vectors, no batch:
 *
 *   forward   Q = X W_Q,  K = X W_K,  V = X W_V
 *             S = Q Kᵀ / √d_k,  P = softmax(S + M, axis = key),  O = P V
 *   loss      L = ½ Σ_{i∈R} ‖O_i − Y_i‖²   (a teaching loss; R = the rows that carry error)
 *   backward  dO = ∂L/∂O = O − Y on rows in R, 0 on the others
 *             dV = Pᵀ dO,  dP = dO Vᵀ
 *             D_i = Σ_j P_ij dP_ij = dO_i · O_i
 *             dS = P ∘ (dP − D)          (the softmax Jacobian, one row at a time)
 *             dQ = dS K / √d_k,  dK = dSᵀ Q / √d_k
 *             dW_Q = Xᵀ dQ,  dW_K = Xᵀ dK,  dW_V = Xᵀ dV
 *             dX = dQ W_Qᵀ + dK W_Kᵀ + dV W_Vᵀ
 *
 * In a real model dO arrives from the layers above and, at the top, from cross-entropy; the
 * squared error only gives this single layer a loss whose gradient can be checked by hand.
 */

/** The single-head experiment's default X, so both lessons work on the same numbers. */
export const BACKWARD_INPUT: Matrix = [
  [1, 0],
  [0, 1],
  [1, 1],
];
/** Teaching target outputs; not data from a trained model. */
export const BACKWARD_TARGET: Matrix = [
  [0.5, 1.5],
  [1, 1],
  [2, 1],
];

/** -1: every row carries error; 0–2: only that row of O enters the loss. */
export const ERROR_ROWS = [-1, 0, 1, 2] as const;
export type ErrorRow = (typeof ERROR_ROWS)[number];

export interface AttentionParams {
  wq: Matrix;
  wk: Matrix;
  wv: Matrix;
}
export const TEACHING_PARAMS: AttentionParams = { wq: W_Q, wk: W_K, wv: W_V };

const inLoss = (row: number, errorRow: ErrorRow) => errorRow === -1 || errorRow === row;
const scaleMatrix = (m: Matrix, factor: number) => m.map((row) => row.map((x) => x * factor));
const addMatrices = (...ms: Matrix[]) =>
  ms[0].map((row, i) => row.map((_, j) => ms.reduce((sum, m) => sum + m[i][j], 0)));

export function attentionForward(x: Matrix, params: AttentionParams, causal: boolean) {
  const q = matmul(x, params.wq);
  const k = matmul(x, params.wk);
  const v = matmul(x, params.wv);
  return { x, q, k, v, ...attention(q, k, v, causal, true) };
}

export function attentionLoss(output: Matrix, target: Matrix, errorRow: ErrorRow): number {
  return output.reduce(
    (sum, row, i) =>
      inLoss(i, errorRow)
        ? sum + row.reduce((s, o, d) => s + 0.5 * (o - target[i][d]) ** 2, 0)
        : sum,
    0,
  );
}

/**
 * Gradient of one Softmax row: dS_j = P_j (dP_j − Σ_k P_k dP_k). A masked key has P_j = 0, so
 * its dS_j is 0 whatever dP_j is.
 */
export function softmaxBackward(p: number[], dp: number[]): number[] {
  const weighted = p.reduce((sum, pk, k) => sum + pk * dp[k], 0);
  return p.map((pj, j) => pj * (dp[j] - weighted));
}

export function attentionBackward(
  x: Matrix,
  params: AttentionParams,
  causal: boolean,
  errorRow: ErrorRow,
  target: Matrix = BACKWARD_TARGET,
) {
  const forward = attentionForward(x, params, causal);
  const { q, k, v, probabilities: p, output, masked } = forward;
  const scale = 1 / Math.sqrt(q[0].length);
  const loss = attentionLoss(output, target, errorRow);
  const dO = output.map((row, i) =>
    row.map((o, d) => (inLoss(i, errorRow) ? o - target[i][d] : 0)),
  );
  const dV = matmul(transpose(p), dO);
  const dP = matmul(dO, transpose(v));
  const D = dP.map((row, i) => row.reduce((sum, g, j) => sum + p[i][j] * g, 0));
  // The same number without dP or P: what FlashAttention computes before its backward loop.
  const Dfast = dO.map((row, i) => row.reduce((sum, g, d) => sum + g * output[i][d], 0));
  const dS = dP.map((row, i) => softmaxBackward(p[i], row));
  const dQ = scaleMatrix(matmul(dS, k), scale);
  const dK = scaleMatrix(matmul(transpose(dS), q), scale);
  const xt = transpose(x);
  const dWQ = matmul(xt, dQ);
  const dWK = matmul(xt, dK);
  const dWV = matmul(xt, dV);
  const paths = {
    query: matmul(dQ, transpose(params.wq)),
    key: matmul(dK, transpose(params.wk)),
    value: matmul(dV, transpose(params.wv)),
  };
  const dX = addMatrices(paths.query, paths.key, paths.value);
  // FlashAttention-2 keeps one number per row, LSE_i = m_i + log Σ_j exp(S_ij − m_i), and
  // rebuilds each P tile in the backward pass as exp(S_ij − LSE_i) instead of storing P.
  const logsumexp = masked.map((row) => {
    const m = Math.max(...row);
    if (m === -Infinity) return -Infinity;
    return m + Math.log(row.reduce((sum, s) => sum + Math.exp(s - m), 0));
  });
  const recomputed = masked.map((row, i) =>
    row.map((s) =>
      s === -Infinity || logsumexp[i] === -Infinity ? 0 : Math.exp(s - logsumexp[i]),
    ),
  );
  return {
    ...forward,
    target,
    errorRow,
    scale,
    loss,
    dO,
    dV,
    dP,
    D,
    Dfast,
    dS,
    dQ,
    dK,
    dWQ,
    dWK,
    dWV,
    paths,
    dX,
    logsumexp,
    recomputed,
  };
}
export type BackwardResult = ReturnType<typeof attentionBackward>;

/** Central differences of the loss, one entry at a time: an independent check of every gradient. */
export function numericGradients(
  x: Matrix,
  params: AttentionParams,
  causal: boolean,
  errorRow: ErrorRow,
  h = 1e-6,
  target: Matrix = BACKWARD_TARGET,
) {
  const lossOf = (xx: Matrix, pp: AttentionParams) =>
    attentionLoss(attentionForward(xx, pp, causal).output, target, errorRow);
  const nudge = (m: Matrix, i: number, j: number, delta: number) =>
    m.map((row, r) => row.map((value, c) => (r === i && c === j ? value + delta : value)));
  const central = (m: Matrix, loss: (changed: Matrix) => number) =>
    m.map((row, i) =>
      row.map((_, j) => (loss(nudge(m, i, j, h)) - loss(nudge(m, i, j, -h))) / (2 * h)),
    );
  return {
    wq: central(params.wq, (wq) => lossOf(x, { ...params, wq })),
    wk: central(params.wk, (wk) => lossOf(x, { ...params, wk })),
    wv: central(params.wv, (wv) => lossOf(x, { ...params, wv })),
    x: central(x, (xx) => lossOf(xx, params)),
  };
}

export function maxAbsDifference(a: Matrix, b: Matrix): number {
  return Math.max(...a.flatMap((row, i) => row.map((value, j) => Math.abs(value - b[i][j]))));
}

/** One plain SGD step on the three parameter matrices. X is an activation and is not updated. */
export function sgdStep(
  params: AttentionParams,
  gradients: Pick<BackwardResult, 'dWQ' | 'dWK' | 'dWV'>,
  eta: number,
): AttentionParams {
  const step = (w: Matrix, g: Matrix) => w.map((row, i) => row.map((x, j) => x - eta * g[i][j]));
  return {
    wq: step(params.wq, gradients.dWQ),
    wk: step(params.wk, gradients.dWK),
    wv: step(params.wv, gradients.dWV),
  };
}

/** Rows that hold at least one entry beyond the tolerance. */
export function nonzeroRows(m: Matrix, tolerance = 1e-12): number[] {
  return m.flatMap((row, i) => (row.some((x) => Math.abs(x) > tolerance) ? [i] : []));
}
