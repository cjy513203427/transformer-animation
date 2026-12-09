import { describe, expect, it } from 'vitest';
import {
  bestOfN,
  checkerPrecision,
  drawCategory,
  majorityVote,
  normalizeMix,
  passAtK,
  passAtKEstimate,
  passAtKPlugIn,
  type Mix,
} from './testTime';

const binomial = (n: number, k: number) => {
  let r = 1;
  for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
  return r;
};

/** Reference vote: enumerate all 4^n sample sequences; scattered answers get unique labels. */
function bruteForceVote(mix: Mix, n: number) {
  const result = [0, 0, 0, 0];
  const sequence: number[] = [];
  const visit = (depth: number, weight: number) => {
    if (weight === 0) return;
    if (depth === n) {
      const votes = new Map<string, number>();
      sequence.forEach((category, i) => {
        const label = category === 3 ? `s${i}` : `n${category}`;
        votes.set(label, (votes.get(label) ?? 0) + 1);
      });
      const top = Math.max(...votes.values()),
        winners = [...votes.entries()].filter(([, v]) => v === top).map(([k]) => k);
      for (const label of winners) {
        const category = label.startsWith('s') ? 3 : Number(label.slice(1));
        result[category] += weight / winners.length;
      }
      return;
    }
    for (let c = 0; c < 4; c++) {
      sequence[depth] = c;
      visit(depth + 1, weight * mix[c]);
    }
  };
  visit(0, 1);
  return result;
}

const MIXES: Mix[] = [
  [0.4, 0.25, 0.1, 0.25],
  [0.3, 0.45, 0.05, 0.2],
  [0.4, 0, 0, 0.6],
  [0.4, 0.6, 0, 0],
  [0.2, 0.2, 0.2, 0.4],
  [1, 0, 0, 0],
  [0, 0, 0, 1],
];

describe('答案分布', () => {
  it('归一化后和为 1，全零输入退回均匀分布', () => {
    expect(normalizeMix([40, 25, 10, 25])).toEqual([0.4, 0.25, 0.1, 0.25]);
    expect(normalizeMix([0, 0, 0, 0])).toEqual([0.25, 0.25, 0.25, 0.25]);
    expect(normalizeMix([-3, 1, 0, 1])).toEqual([0, 0.5, 0, 0.5]);
  });
  it('均匀数按顺序落在各段', () => {
    const mix: Mix = [0.4, 0.25, 0.1, 0.25];
    expect([0, 0.39, 0.4, 0.64, 0.66, 0.74, 0.75, 0.999].map((u) => drawCategory(mix, u))).toEqual([
      0, 0, 1, 1, 2, 2, 3, 3,
    ]);
  });
});

describe('多数投票（Self-Consistency）', () => {
  it('与逐序列穷举的参考计算一致（含平局与零散答案）', () => {
    for (const mix of MIXES)
      for (let n = 1; n <= 6; n++) {
        const exact = majorityVote(mix, n),
          reference = bruteForceVote(mix, n);
        [exact.correct, exact.wrongA, exact.wrongB, exact.scattered].forEach((v, i) =>
          expect(v, `${mix} n=${n} #${i}`).toBeCloseTo(reference[i], 12),
        );
      }
  });
  it('各类获胜概率之和为 1；N = 1 时等于答案分布', () => {
    for (const mix of MIXES) {
      for (const n of [1, 2, 7, 25]) {
        const v = majorityVote(mix, n);
        expect(v.correct + v.wrongA + v.wrongB + v.scattered).toBeCloseTo(1, 12);
      }
      const one = majorityVote(mix, 1);
      expect([one.correct, one.wrongA, one.wrongB, one.scattered]).toEqual(
        mix.map((v) => expect.closeTo(v, 12)),
      );
    }
  });
  it('只有两种答案且 N 为奇数时，等于二项分布的过半概率', () => {
    for (const p of [0.3, 0.5, 0.65])
      for (const n of [1, 3, 9, 25]) {
        let reference = 0;
        for (let k = Math.ceil(n / 2); k <= n; k++)
          reference += binomial(n, k) * p ** k * (1 - p) ** (n - k);
        expect(majorityVote([p, 1 - p, 0, 0], n).correct).toBeCloseTo(reference, 12);
      }
  });
  it('同样 p = 0.4：错误零散时越投越准，错误集中时越投越错', () => {
    const scattered = [1, 5, 25].map((n) => majorityVote([0.4, 0, 0, 0.6], n).correct),
      concentrated = [1, 5, 25].map((n) => majorityVote([0.4, 0.6, 0, 0], n).correct);
    expect(scattered[0]).toBeCloseTo(0.4, 12);
    expect(scattered[1]).toBeGreaterThan(scattered[0]);
    expect(scattered[2]).toBeGreaterThan(0.99);
    expect(concentrated[1]).toBeLessThan(concentrated[0]);
    expect(concentrated[2]).toBeLessThan(concentrated[1]);
  });
});

describe('pass@k', () => {
  it('无偏估计量对 c ~ Binom(n, p) 取期望恰好等于 1 − (1 − p)^k；直接代入偏低', () => {
    const n = 25;
    for (const p of [0.1, 0.4, 0.8])
      for (const k of [1, 2, 5, 10, 25]) {
        let unbiased = 0,
          plugIn = 0;
        for (let c = 0; c <= n; c++) {
          const w = binomial(n, c) * p ** c * (1 - p) ** (n - c);
          unbiased += w * passAtKEstimate(n, c, k);
          plugIn += w * passAtKPlugIn(n, c, k);
        }
        expect(unbiased, `p=${p} k=${k}`).toBeCloseTo(passAtK(p, k), 12);
        if (k > 1) expect(plugIn, `p=${p} k=${k}`).toBeLessThan(passAtK(p, k));
        else expect(plugIn).toBeCloseTo(passAtK(p, 1), 12);
      }
  });
  it('乘积形式与组合数形式一致，边界正确', () => {
    for (const [n, c, k] of [
      [25, 3, 5],
      [25, 10, 10],
      [20, 0, 4],
      [10, 9, 2],
    ])
      expect(passAtKEstimate(n, c, k)).toBeCloseTo(1 - binomial(n - c, k) / binomial(n, k), 12);
    expect(passAtKEstimate(25, 4, 1)).toBeCloseTo(4 / 25, 12);
    expect(passAtKEstimate(25, 0, 25)).toBe(0);
    expect(passAtKEstimate(25, 1, 25)).toBe(1);
    expect(() => passAtKEstimate(5, 1, 6)).toThrow();
  });
});

describe('带核对器的 Best-of-N', () => {
  /** Reference: enumerate how many samples pass and how many of those are correct. */
  function reference(p: number, a: number, b: number, n: number) {
    const cells = [p * a, p * (1 - a), (1 - p) * b, (1 - p) * (1 - b)];
    let total = 0;
    for (let cp = 0; cp <= n; cp++)
      for (let cf = 0; cp + cf <= n; cf++)
        for (let wp = 0; cp + cf + wp <= n; wp++) {
          const wf = n - cp - cf - wp,
            counts = [cp, cf, wp, wf];
          let w = binomial(n, cp) * binomial(n - cp, cf) * binomial(n - cp - cf, wp);
          counts.forEach((k, i) => (w *= k === 0 ? 1 : cells[i] ** k));
          total += w * (cp + wp > 0 ? cp / (cp + wp) : (cp + cf) / n);
        }
    return total;
  }
  it('闭式与逐计数枚举一致', () => {
    for (const [p, a, b] of [
      [0.4, 0.9, 0.1],
      [0.2, 0.7, 0.3],
      [0.6, 1, 0.05],
      [0.3, 0.5, 0.5],
    ])
      for (const n of [1, 2, 5, 9])
        expect(bestOfN(p, a, b, n)).toBeCloseTo(reference(p, a, b, n), 12);
  });
  it('完美核对器退化为 pass@N；核对器不分对错时等于 p；N 很大时趋向精确率', () => {
    for (const n of [1, 4, 25]) expect(bestOfN(0.3, 1, 0, n)).toBeCloseTo(passAtK(0.3, n), 12);
    for (const n of [1, 4, 25]) expect(bestOfN(0.3, 0.6, 0.6, n)).toBeCloseTo(0.3, 12);
    expect(bestOfN(0.4, 0.9, 0.1, 400)).toBeCloseTo(checkerPrecision(0.4, 0.9, 0.1), 12);
    expect(checkerPrecision(0.4, 0.9, 0.1)).toBeCloseTo(0.36 / 0.42, 12);
  });
});
