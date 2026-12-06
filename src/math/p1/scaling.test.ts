import { describe, expect, it } from 'vitest';
import {
  FITS,
  gridMinimum,
  isoFlopLoss,
  isoFlopSlope,
  loss,
  optimum,
  ruleAllocation,
  trainingFlops,
} from './scaling';

const BUDGETS = [1e19, 1e21, 5.76e23, 1e25];

describe('Chinchilla 式损失拟合与等算力最优分配', () => {
  for (const [i, fit] of FITS.entries())
    for (const C of BUDGETS)
      it(`拟合 ${i}，C = ${C.toExponential(2)}：解析最优点与网格扫描、斜率和预算一致`, () => {
        const o = optimum(fit, C),
          x = Math.log10(o.N);
        // The closed form, an independent grid search and the slope from the terms agree.
        expect(Math.abs(gridMinimum(fit, C, x - 1, x + 1, 20001) - x)).toBeLessThanOrEqual(1e-4);
        expect(Math.abs(isoFlopSlope(fit, C, o.N))).toBeLessThan(1e-12);
        expect(isoFlopSlope(fit, C, o.N / 2)).toBeLessThan(0);
        expect(isoFlopSlope(fit, C, o.N * 2)).toBeGreaterThan(0);
        expect(trainingFlops(o.N, o.D) / C).toBeCloseTo(1, 12);
        expect(o.a + o.b).toBeCloseTo(1, 14);
        expect(o.loss).toBeCloseTo(isoFlopLoss(fit, C, o.N), 12);
        // Every other split of the same budget is worse.
        for (const factor of [0.1, 0.5, 0.9, 1.1, 2, 10])
          expect(isoFlopLoss(fit, C, o.N * factor)).toBeGreaterThan(o.loss);
      });

  it('预算放大 k 倍：N* 与 D* 分别放大 k^a 与 k^b；只有 a = b 时每参数 token 数不变', () => {
    for (const fit of FITS) {
      const base = optimum(fit, 1e22),
        grown = optimum(fit, 1e24);
      expect(grown.N / base.N).toBeCloseTo(100 ** base.a, 9);
      expect(grown.D / base.D).toBeCloseTo(100 ** base.b, 9);
      expect(grown.D / grown.N).not.toBeCloseTo(base.D / base.N, 3);
    }
    const balanced = { E: 1.7, A: 400, B: 400, alpha: 0.3, beta: 0.3 };
    expect(optimum(balanced, 1e24).D / optimum(balanced, 1e24).N).toBeCloseTo(
      optimum(balanced, 1e20).D / optimum(balanced, 1e20).N,
      9,
    );
  });

  it('不可约损失 E 只平移曲线，不改变最优 N*', () => {
    const fit = FITS[0],
      shifted = { ...fit, E: fit.E + 1 },
      x = Math.log10(optimum(fit, 1e23).N);
    expect(gridMinimum(shifted, 1e23, x - 1, x + 1, 20001)).toBeCloseTo(
      gridMinimum(fit, 1e23, x - 1, x + 1, 20001),
      12,
    );
    expect(loss(shifted, 1e10, 1e11) - loss(fit, 1e10, 1e11)).toBeCloseTo(1, 12);
  });

  it('只差舍入的两组 Hoffmann 系数，推荐的模型大小明显不同；复现拟合约为每参数 20 token', () => {
    const C = 5.76e23,
      [printed, unrounded, refit] = FITS.map((fit) => optimum(fit, C));
    expect(printed.D / printed.N).toBeGreaterThan(1.4 * (unrounded.D / unrounded.N));
    // Besiroglu et al. 2024 §3.3: their fit “implies an optimal ratio of around 20 tokens per parameter”.
    expect(refit.D / refit.N).toBeGreaterThan(15);
    expect(refit.D / refit.N).toBeLessThan(25);
  });

  it('原书算例：C ≈ 6ND 与每参数 20 token 的分配', () => {
    // Appendix A.3.2: LLaMA-7B on 1T tokens, 6 × 7B × 1T = 4.2 × 10²² FLOPs.
    expect(trainingFlops(7e9, 1e12)).toBeCloseTo(4.2e22, -9);
    // English edition A.7.1: C = 10²³ gives N ≈ 2.9 × 10¹⁰ and D ≈ 580B.
    const rule = ruleAllocation(1e23);
    expect(rule.N).toBeCloseTo(2.887e10, -7);
    expect(rule.D / rule.N).toBe(20);
    expect(trainingFlops(rule.N, rule.D)).toBeCloseTo(1e23, -9);
  });
});
