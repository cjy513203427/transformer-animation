import { describe, expect, it } from 'vitest';
import { attention } from './attention';
import {
  attendSubset,
  BITS,
  BUDGETS,
  cacheHistory,
  causalWeights,
  evictionReports,
  fullBits,
  HEAD_DIM,
  HISTORY,
  keptPositions,
  OUTLIER_CHANNEL,
  quantizeGroup,
  quantizeMatrix,
  quantReports,
  SINKS,
} from './cacheBudget';

const h = cacheHistory();
const all = Array.from({ length: HISTORY }, (_, j) => j);

describe('KV 淘汰', () => {
  it('不淘汰时与独立的因果 Attention 参考实现一致', () => {
    const reference = attention(h.q, h.k, h.v, true);
    const last = attendSubset(h.q[HISTORY - 1], h.k, h.v, all);
    last.output.forEach((v, d) => expect(v).toBeCloseTo(reference.output[HISTORY - 1][d], 12));
    causalWeights(h).forEach((row, t) =>
      row.forEach((p, j) => expect(p).toBeCloseTo(reference.probabilities[t][j], 12)),
    );
  });
  it('三种策略都恰好保留预算个条目，并总是保留最新的位置', () => {
    const { accumulated } = evictionReports(h, 8);
    for (const budget of BUDGETS) {
      const window = keptPositions('window', budget, accumulated),
        sink = keptPositions('sink', budget, accumulated),
        h2o = keptPositions('h2o', budget, accumulated);
      for (const kept of [window, sink, h2o]) {
        expect(kept).toHaveLength(budget);
        expect(new Set(kept).size).toBe(budget);
        expect(kept).toContain(HISTORY - 1);
      }
      expect(window).toEqual(all.slice(HISTORY - budget));
      expect(sink.slice(0, SINKS)).toEqual([0, 1, 2, 3]);
      all.slice(HISTORY - budget / 2).forEach((j) => expect(h2o).toContain(j));
    }
    // A budget that fits the whole history keeps everything: every policy gives the full output.
    expect(keptPositions('h2o', HISTORY, accumulated)).toEqual(all);
  });
  it('位置 0 吸走大量注意力：只留最近窗口时覆盖率最低、误差最大', () => {
    for (const budget of BUDGETS) {
      const { full, reports } = evictionReports(h, budget);
      const [window, sink, h2o] = reports;
      expect(full.weights[0]).toBe(Math.max(...full.weights));
      expect(window.coverage).toBeLessThan(sink.coverage);
      expect(window.coverage).toBeLessThan(h2o.coverage);
      expect(window.error).toBeGreaterThan(Math.max(sink.error, h2o.error));
      // Coverage is the share of full attention on the kept keys, so it never exceeds 1.
      for (const r of reports) expect(r.coverage).toBeLessThanOrEqual(1 + 1e-12);
    }
  });
});

describe('KV 量化', () => {
  it('min-max 量化：最小值、最大值可精确还原，其余误差不超过半个刻度', () => {
    for (const bits of BITS) {
      const values = [-1, -0.3, 0.2, 0.75, 2];
      const q = quantizeGroup(values, bits);
      expect(q.restored[0]).toBeCloseTo(-1, 12);
      expect(q.restored[4]).toBeCloseTo(2, 12);
      q.codes.forEach((c) => {
        expect(Number.isInteger(c)).toBe(true);
        expect(c).toBeGreaterThanOrEqual(0);
        expect(c).toBeLessThanOrEqual(2 ** bits - 1);
      });
      q.restored.forEach((r, i) =>
        expect(Math.abs(r - values[i])).toBeLessThanOrEqual(q.scale / 2 + 1e-12),
      );
    }
    expect(quantizeGroup([3, 3, 3], 2).restored).toEqual([3, 3, 3]);
  });
  it('按通道分组就是转置后按 token 分组', () => {
    const t = (m: number[][]) => m[0].map((_, c) => m.map((row) => row[c]));
    expect(quantizeMatrix(h.k, 2, 'channel').restored).toEqual(
      t(quantizeMatrix(t(h.k), 2, 'token').restored),
    );
  });
  it('K 有离群通道：按通道量化的误差比按 token 小；位数越多误差越小', () => {
    expect(Math.min(...h.k.map((row) => row[OUTLIER_CHANNEL]))).toBeGreaterThan(5);
    let previous = Infinity;
    for (const bits of BITS) {
      const [token, channel] = quantReports(h, bits);
      expect(channel.kError).toBeLessThan(token.kError);
      expect(channel.weightError).toBeLessThan(token.weightError);
      expect(channel.kError).toBeLessThan(previous);
      previous = channel.kError;
    }
  });
  it('位数账本：编码位加每组一个 FP16 scale 和 zero', () => {
    const [token, channel] = quantReports(h, 2);
    expect(token.totalBits).toBe(2 * HISTORY * HEAD_DIM * 2 + 2 * 16 * (HISTORY + HISTORY));
    expect(channel.totalBits).toBe(2 * HISTORY * HEAD_DIM * 2 + 2 * 16 * (HEAD_DIM + HISTORY));
    expect(fullBits()).toBe(2 * HISTORY * HEAD_DIM * 16);
  });
});
