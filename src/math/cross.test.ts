import { describe, expect, it } from 'vitest';
import { computeExperiment, W_K, W_Q, W_V, type Matrix } from './attention';
import {
  changedCells,
  CROSS_SOURCE,
  CROSS_TARGET,
  crossAttention,
  crossExperiment,
  SOURCE_MODES,
} from './cross';

const TOL = 1e-12;

/** Element-by-element reference: no matmul, no shared Softmax. */
function reference(target: Matrix, source: Matrix, keyMask: boolean[]) {
  const project = (rows: Matrix, w: Matrix) =>
    rows.map((row) => w[0].map((_, c) => row.reduce((sum, x, r) => sum + x * w[r][c], 0)));
  const q = project(target, W_Q);
  const k = project(source, W_K);
  const v = project(source, W_V);
  return q.map((qi) => {
    const scores = k.map((kj, j) =>
      keyMask[j] ? (qi[0] * kj[0] + qi[1] * kj[1]) / Math.sqrt(2) : null,
    );
    const finite = scores.filter((s): s is number => s !== null);
    const max = Math.max(...finite);
    const exps = scores.map((s) => (s === null ? 0 : Math.exp(s - max)));
    const sum = exps.reduce((a, b) => a + b, 0);
    const p = exps.map((e) => e / sum);
    return { p, o: [0, 1].map((d) => p.reduce((acc, w, j) => acc + w * v[j][d], 0)) };
  });
}

describe('交叉注意力（行向量，单头，容差 1e-12）', () => {
  it('与逐元素参考实现一致；S 是 [T_tgt, T_src]，O 始终是 [T_tgt, d_v]', () => {
    for (const mode of SOURCE_MODES) {
      const r = crossExperiment(mode);
      const ref = reference(r.target, r.source, r.keyMask);
      expect(r.scores).toHaveLength(CROSS_TARGET.length);
      expect(r.scores[0]).toHaveLength(mode === 'plain' ? 3 : 4);
      expect(r.output).toHaveLength(CROSS_TARGET.length);
      expect(r.output[0]).toHaveLength(2);
      r.probabilities.forEach((row, i) => {
        expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
        row.forEach((p, j) => expect(p).toBeCloseTo(ref[i].p[j], 12));
        r.output[i].forEach((o, d) => expect(o).toBeCloseTo(ref[i].o[d], 12));
      });
    }
  });

  it('没有因果 Mask：每个目标位置都能读完整个源句', () => {
    const r = crossExperiment('plain');
    r.probabilities.forEach((row) => row.forEach((p) => expect(p).toBeGreaterThan(0)));
  });

  it('屏蔽的 PAD 列权重为 0，结果与不补齐时相同；不屏蔽则改变输出', () => {
    const plain = crossExperiment('plain');
    const masked = crossExperiment('masked');
    const unmasked = crossExperiment('unmasked');
    masked.probabilities.forEach((row, i) => {
      expect(row[3]).toBe(0);
      row
        .slice(0, 3)
        .forEach((p, j) =>
          expect(Math.abs(p - plain.probabilities[i][j])).toBeLessThanOrEqual(TOL),
        );
    });
    masked.output.forEach((row, i) =>
      row.forEach((o, d) => expect(Math.abs(o - plain.output[i][d])).toBeLessThanOrEqual(TOL)),
    );
    expect(changedCells(unmasked.output, plain.output).flat().some(Boolean)).toBe(true);
    unmasked.probabilities.forEach((row) => expect(row[3]).toBeGreaterThan(0));
  });

  it('改源句的一行：只改 S 的那一列，但 P 与 O 的每一行都变', () => {
    for (let j = 0; j < 3; j++) {
      const base = crossExperiment('plain');
      const edited = crossExperiment('plain', { side: 'source', row: j, delta: 1.5 });
      const s = changedCells(edited.scores, base.scores);
      s.forEach((row) => row.forEach((flag, c) => expect(flag).toBe(c === j)));
      changedCells(edited.probabilities, base.probabilities).forEach((row) =>
        expect(row.some(Boolean)).toBe(true),
      );
      changedCells(edited.output, base.output).forEach((row) =>
        expect(row.some(Boolean)).toBe(true),
      );
    }
  });

  it('改目标句的一行：S、P、O 都只改那一行', () => {
    for (let i = 0; i < 2; i++) {
      const base = crossExperiment('plain');
      const edited = crossExperiment('plain', { side: 'target', row: i, delta: -1 });
      for (const key of ['scores', 'probabilities', 'output'] as const)
        changedCells(edited[key], base[key]).forEach((row, r) =>
          expect(row.some(Boolean)).toBe(r === i),
        );
    }
  });

  it('改被屏蔽的 PAD 行什么都不变；不屏蔽时则会改变每一行', () => {
    const edit = { side: 'source', row: 3, delta: 3 } as const;
    const masked = changedCells(
      crossExperiment('masked', edit).output,
      crossExperiment('masked').output,
    );
    expect(masked.flat().some(Boolean)).toBe(false);
    const open = changedCells(
      crossExperiment('unmasked', edit).output,
      crossExperiment('unmasked').output,
    );
    open.forEach((row) => expect(row.some(Boolean)).toBe(true));
  });

  it('Q 与 K/V 取自同一序列且不加 Mask 时，等于双向自注意力', () => {
    const cross = crossAttention(CROSS_SOURCE, CROSS_SOURCE);
    const self = computeExperiment(CROSS_SOURCE, 0, 0, false, true);
    cross.output.forEach((row, i) =>
      row.forEach((o, d) => expect(Math.abs(o - self.output[i][d])).toBeLessThanOrEqual(TOL)),
    );
    // With the causal mask the self-attention rows differ: the decoder's own mask is a separate sub-layer.
    const causal = computeExperiment(CROSS_SOURCE, 0, 0, true, true);
    expect(changedCells(cross.output, causal.output).flat().some(Boolean)).toBe(true);
  });

  it('拒绝越界的干预行', () => {
    expect(() => crossExperiment('plain', { side: 'source', row: 3, delta: 1 })).toThrow();
    expect(() => crossExperiment('plain', { side: 'target', row: 2, delta: 1 })).toThrow();
  });
});
