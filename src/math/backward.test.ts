import { describe, expect, it } from 'vitest';
import { attention, matmul, transpose, type Matrix } from './attention';
import {
  attentionBackward,
  attentionLoss,
  BACKWARD_INPUT,
  ERROR_ROWS,
  maxAbsDifference,
  nonzeroRows,
  numericGradients,
  sgdStep,
  softmaxBackward,
  TEACHING_PARAMS,
  type AttentionParams,
} from './backward';

const settings = [true, false].flatMap((causal) =>
  ERROR_ROWS.map((errorRow) => ({ causal, errorRow })),
);
const params: AttentionParams = TEACHING_PARAMS;

describe('反向传播穿过单头 Attention', () => {
  it('四组解析梯度与中心差分一致（因果 / 双向 × 各种误差行）', () => {
    for (const { causal, errorRow } of settings) {
      const r = attentionBackward(BACKWARD_INPUT, params, causal, errorRow);
      const n = numericGradients(BACKWARD_INPUT, params, causal, errorRow);
      const label = `causal=${causal} errorRow=${errorRow}`;
      expect(maxAbsDifference(r.dWQ, n.wq), label).toBeLessThan(1e-8);
      expect(maxAbsDifference(r.dWK, n.wk), label).toBeLessThan(1e-8);
      expect(maxAbsDifference(r.dWV, n.wv), label).toBeLessThan(1e-8);
      expect(maxAbsDifference(r.dX, n.x), label).toBeLessThan(1e-8);
    }
  });

  it('换一组输入和参数，梯度仍与差分一致', () => {
    const x: Matrix = [
      [0.3, -1.2],
      [2, 0.5],
      [-0.7, 1.1],
    ];
    const other: AttentionParams = {
      wq: [
        [0.2, -1],
        [1.5, 0.4],
      ],
      wk: [
        [-0.6, 0.9],
        [0.3, 1.2],
      ],
      wv: [
        [1.1, -0.4],
        [0.5, 2],
      ],
    };
    for (const causal of [true, false]) {
      const r = attentionBackward(x, other, causal, -1);
      const n = numericGradients(x, other, causal, -1);
      expect(maxAbsDifference(r.dWQ, n.wq)).toBeLessThan(1e-8);
      expect(maxAbsDifference(r.dWK, n.wk)).toBeLessThan(1e-8);
      expect(maxAbsDifference(r.dWV, n.wv)).toBeLessThan(1e-8);
      expect(maxAbsDifference(r.dX, n.x)).toBeLessThan(1e-8);
    }
  });

  it('Softmax 反向等于完整 Jacobian (diag(p) − ppᵀ) 乘 dP，每行之和为 0', () => {
    for (const { causal, errorRow } of settings) {
      const r = attentionBackward(BACKWARD_INPUT, params, causal, errorRow);
      r.probabilities.forEach((p, i) => {
        const jacobian = p.map((pj, j) => p.map((pk, k) => (j === k ? pj : 0) - pj * pk));
        const reference = jacobian.map((row) => row.reduce((s, x, k) => s + x * r.dP[i][k], 0));
        reference.forEach((x, j) => expect(r.dS[i][j]).toBeCloseTo(x, 14));
        expect(Math.abs(r.dS[i].reduce((a, b) => a + b, 0))).toBeLessThan(1e-14);
      });
    }
  });

  it('同一行 dP 整体加一个常数，dS 不变', () => {
    const p = [0.2, 0.5, 0.3];
    const dp = [1.5, -0.4, 2];
    const shifted = softmaxBackward(
      p,
      dp.map((x) => x + 7),
    );
    softmaxBackward(p, dp).forEach((x, j) => expect(shifted[j]).toBeCloseTo(x, 12));
  });

  it('D 的两种算法一致：Σⱼ Pᵢⱼ dPᵢⱼ = dOᵢ · Oᵢ', () => {
    for (const { causal, errorRow } of settings) {
      const r = attentionBackward(BACKWARD_INPUT, params, causal, errorRow);
      r.D.forEach((d, i) => expect(r.Dfast[i]).toBeCloseTo(d, 13));
    }
  });

  it('因果 Mask：被屏蔽的格子 dP 不为 0，dS 却为 0；只看自己的 t0 没有 Q 梯度', () => {
    const r = attentionBackward(BACKWARD_INPUT, params, true, -1);
    expect(r.dP[0][1]).not.toBe(0);
    expect(r.dP[0][2]).not.toBe(0);
    for (let i = 0; i < 3; i++)
      for (let j = i + 1; j < 3; j++) expect(Math.abs(r.dS[i][j])).toBe(0);
    expect(nonzeroRows(r.dQ)).toEqual([1, 2]);
  });

  it('只让一行有误差：dV 流向它能看到的位置，dQ 只在这一行', () => {
    for (const row of [0, 1, 2] as const) {
      const causal = attentionBackward(BACKWARD_INPUT, params, true, row);
      expect(nonzeroRows(causal.dO)).toEqual([row]);
      expect(nonzeroRows(causal.dV)).toEqual(Array.from({ length: row + 1 }, (_, j) => j));
      const bidirectional = attentionBackward(BACKWARD_INPUT, params, false, row);
      expect(nonzeroRows(bidirectional.dV)).toEqual([0, 1, 2]);
      expect(nonzeroRows(bidirectional.dQ)).toEqual([row]);
    }
    // t0 under a causal mask reads only itself: P = 1, so scores carry no gradient at all.
    const t0 = attentionBackward(BACKWARD_INPUT, params, true, 0);
    expect(nonzeroRows(t0.dQ)).toEqual([]);
    expect(nonzeroRows(t0.dK)).toEqual([]);
    expect(t0.dV[0]).toEqual(t0.dO[0]);
  });

  it('与独立的矩阵写法对照：dV = Pᵀ dO，dP = dO Vᵀ', () => {
    const r = attentionBackward(BACKWARD_INPUT, params, true, -1);
    const forward = attention(r.q, r.k, r.v, true, true);
    expect(maxAbsDifference(forward.output, r.output)).toBe(0);
    expect(maxAbsDifference(matmul(transpose(r.probabilities), r.dO), r.dV)).toBe(0);
    expect(maxAbsDifference(matmul(r.dO, transpose(r.v)), r.dP)).toBe(0);
  });

  it('由每行 LSE 重算的 P 与前向保存的 P 一致', () => {
    for (const causal of [true, false]) {
      const r = attentionBackward(BACKWARD_INPUT, params, causal, -1);
      expect(maxAbsDifference(r.recomputed, r.probabilities)).toBeLessThan(1e-15);
    }
  });

  it('小学习率的一步 SGD 降低损失；默认例子里 η = 1 越过低点，损失上升', () => {
    for (const { causal, errorRow } of settings) {
      const r = attentionBackward(BACKWARD_INPUT, params, causal, errorRow);
      const next = sgdStep(params, r, 0.01);
      const after = attentionLoss(
        attentionBackward(BACKWARD_INPUT, next, causal, errorRow).output,
        r.target,
        errorRow,
      );
      if (r.loss > 0) expect(after).toBeLessThan(r.loss);
    }
    const r = attentionBackward(BACKWARD_INPUT, params, true, -1);
    const lossAt = (eta: number) =>
      attentionBackward(BACKWARD_INPUT, sgdStep(params, r, eta), true, -1).loss;
    expect(lossAt(0.5)).toBeLessThan(r.loss);
    expect(lossAt(1)).toBeGreaterThan(r.loss);
    expect(lossAt(0)).toBe(r.loss);
  });

  it('SGD 返回新的 W，不改原参数，也不改输入 X', () => {
    const before = JSON.parse(JSON.stringify({ params, x: BACKWARD_INPUT }));
    const r = attentionBackward(BACKWARD_INPUT, params, true, -1);
    const next = sgdStep(params, r, 0.5);
    expect(next.wq).not.toEqual(params.wq);
    expect(next.wv).not.toEqual(params.wv);
    expect({ params, x: BACKWARD_INPUT }).toEqual(before);
  });
});
