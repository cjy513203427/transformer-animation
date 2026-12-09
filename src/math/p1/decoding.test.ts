import { describe, expect, it } from 'vitest';
import {
  HISTORY,
  best,
  dividePenalty,
  gnmtPenalty,
  lengthCandidates,
  lengthNormalized,
  presenceFrequency,
  repetitionPenalty,
  sampling,
  tokenCounts,
} from './sampling';
import { softmax } from './shared';

const counts = tokenCounts(HISTORY, 3);
const config = {
  temperature: 1,
  k: 3,
  topP: 1,
  penalty: 1.2,
  presence: 0,
  frequency: 0,
  alpha: 0.6,
};

describe('重复、存在与频率惩罚', () => {
  it('已生成 a a b 计为 [2, 1, 0]', () => expect(counts).toEqual([2, 1, 0]));
  it('按符号的重复惩罚让出现过的 token 分数变低（正负都是），没出现的不变；θ = 1 不起作用', () => {
    for (const logits of [
      [2, 1, 0.5],
      [-1, 1, 0.5],
      [-2, -0.5, 3],
    ]) {
      const out = repetitionPenalty(logits, counts, 1.5);
      expect(out[0]).toBeLessThan(logits[0]);
      expect(out[1]).toBeLessThan(logits[1]);
      expect(out[2]).toBe(logits[2]);
      expect(repetitionPenalty(logits, counts, 1)).toEqual(logits);
      // The repeated token's probability can only fall.
      expect(softmax(out)[0]).toBeLessThan(softmax(logits)[0]);
    }
  });
  it('一律除以 θ 会把负分抬高，出现过的 token 反而更可能再出现', () => {
    const logits = [-1, 1, 0.5],
      out = dividePenalty(logits, counts, 1.2);
    expect(out[0]).toBeCloseTo(-1 / 1.2, 12);
    expect(out[0]).toBeGreaterThan(logits[0]);
    expect(softmax(out)[0]).toBeGreaterThan(softmax(logits)[0]);
  });
  it('频率惩罚按次数、存在惩罚按是否出现', () => {
    const out = presenceFrequency([2, 1, 0.5], counts, 0.6, 0.5);
    expect(out[0]).toBeCloseTo(2 - 2 * 0.5 - 0.6, 12);
    expect(out[1]).toBeCloseTo(1 - 0.5 - 0.6, 12);
    expect(out[2]).toBe(0.5);
  });
});

describe('长度归一化', () => {
  const candidates = lengthCandidates(softmax([2, 1, 0.5]));
  it('候选的 log P 是逐 token 概率的对数和；α = 0 时就是 log P', () => {
    expect(candidates.map((c) => c.length)).toEqual([2, 3, 4]);
    for (const c of candidates) {
      expect(c.logProb).toBeCloseTo(Math.log(c.tokens.reduce((a, b) => a * b, 1)), 12);
      expect(lengthNormalized(c.logProb, c.length, 0)).toBe(c.logProb);
    }
    expect(gnmtPenalty(4, 0)).toBe(1);
    expect(gnmtPenalty(1, 0.7)).toBe(1);
  });
  it('log P < 0 时 α 越大越偏向长序列：较长的候选一旦超过较短的，α 再大也不会被反超', () => {
    for (const [i, j] of [
      [0, 1],
      [0, 2],
      [1, 2],
    ]) {
      const [short, long] = [candidates[i], candidates[j]];
      let ahead = false;
      for (let a = 0; a <= 4; a += 0.01) {
        const longWins =
          lengthNormalized(long.logProb, long.length, a) >
          lengthNormalized(short.logProb, short.length, a);
        if (ahead) expect(longWins, `${i}<${j} at α=${a}`).toBe(true);
        ahead ||= longWins;
      }
    }
  });
  it('默认例子：不归一化时短候选赢，赢家在解析交点 α* = log₂(log P_长 / log P_短) 处改变', () => {
    const [short, , long] = candidates,
      analytic = Math.log2(long.logProb / short.logProb);
    expect(best(candidates.map((c) => c.logProb))).toBe(0);
    const frame = sampling([2, 1, 0.5], config, 42).frames[7],
      metric = (label: string) => frame.metrics.find(([name]) => name === label)?.[1];
    expect(metric('赢家改变的 α') as number).toBeCloseTo(analytic, 2);
    expect(metric('按 |Y|^α 的赢家')).toBe('b c a EOS');
    // GNMT's gentler penalty keeps the short hypothesis at the same α.
    expect(metric('按 GNMT lp 的赢家')).toBe('a EOS');
  });
});
