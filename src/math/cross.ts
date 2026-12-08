import { attention, matmul, W_K, W_Q, W_V, type Matrix } from './attention';

/**
 * Cross-attention (encoder–decoder attention) with row vectors, one head, no batch:
 *
 *   Q = Y W_Q        [T_tgt, d_k]   Y: decoder hidden states
 *   K = M W_K        [T_src, d_k]   M: encoder output (the source sentence)
 *   V = M W_V        [T_src, d_v]
 *   S = Q Kᵀ / √d_k  [T_tgt, T_src]
 *   P = softmax(S + M_pad, axis = key)
 *   O = P V          [T_tgt, d_v]
 *
 * There is no causal mask: the whole source sentence is known before decoding starts. The only
 * mask is an optional padding mask over source keys. W_Q, W_K, W_V borrow the single-head
 * experiment's teaching numbers so the two pages can be compared; a real model gives each
 * cross-attention layer its own parameters.
 */

/** Encoder output for “Hello World !”: the same rows as the single-head default X. */
export const CROSS_SOURCE: Matrix = [
  [1, 0],
  [0, 1],
  [1, 1],
];
/** Encoder output at a padded source slot. Its value is arbitrary, which is why it needs a mask. */
export const CROSS_PAD_ROW = [0.5, 1.5];
/** Decoder hidden states entering this sub-layer for the two target tokens produced so far. */
export const CROSS_TARGET: Matrix = [
  [1.5, -1],
  [-0.5, 1.5],
];

/** plain: 3 source tokens; masked / unmasked: padded to 4 with the padding mask on / off. */
export const SOURCE_MODES = ['plain', 'masked', 'unmasked'] as const;
export type SourceMode = (typeof SOURCE_MODES)[number];

/** An intervention on one hidden-state row before projection: row[0] += delta. */
export interface CrossEdit {
  side: 'source' | 'target';
  row: number;
  delta: number;
}

export function sourceRows(mode: SourceMode): Matrix {
  return mode === 'plain' ? CROSS_SOURCE : [...CROSS_SOURCE, CROSS_PAD_ROW];
}

/** Which source keys every query may read: all real tokens, and PAD only when it is not masked. */
export function sourceKeyMask(mode: SourceMode): boolean[] {
  return sourceRows(mode).map((_, j) => mode !== 'masked' || j < CROSS_SOURCE.length);
}

/** Cross-attention of decoder states `target` over encoder output `source`. */
export function crossAttention(target: Matrix, source: Matrix, keyMask?: readonly boolean[]) {
  const q = matmul(target, W_Q);
  const k = matmul(source, W_K);
  const v = matmul(source, W_V);
  return { q, k, v, ...attention(q, k, v, false, true, keyMask) };
}

export function crossExperiment(mode: SourceMode, edit?: CrossEdit) {
  const add = (rows: Matrix, side: CrossEdit['side']) =>
    rows.map((row, i) =>
      row.map((x, d) =>
        edit && edit.side === side && edit.row === i && d === 0 ? x + edit.delta : x,
      ),
    );
  const source = add(sourceRows(mode), 'source');
  const target = add(CROSS_TARGET, 'target');
  if (edit) {
    const rows = edit.side === 'source' ? source.length : target.length;
    if (!Number.isInteger(edit.row) || edit.row < 0 || edit.row >= rows)
      throw new Error('干预的行超出范围。');
  }
  const keyMask = sourceKeyMask(mode);
  return { target, source, keyMask, ...crossAttention(target, source, keyMask) };
}
export type CrossResult = ReturnType<typeof crossExperiment>;

/** Cells that differ beyond the tolerance, for the intervention experiment. */
export function changedCells(a: Matrix, b: Matrix, tolerance = 1e-12): boolean[][] {
  return a.map((row, i) =>
    row.map((x, j) => (x === b[i][j] ? false : !(Math.abs(x - b[i][j]) <= tolerance))),
  );
}
