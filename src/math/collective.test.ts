import { describe, expect, it } from 'vitest';
import {
  BATCH,
  GPU_COUNTS,
  LAYERS,
  VOCAB,
  computeSync,
  lossAndGradient,
  ringAllReduce,
  ringOrder,
  ringTiming,
  shard,
  stepTimeline,
  trainedLogits,
  type SyncConfig,
} from './collective';

const DEFAULT_TOKENS = [0, 1, 0, 2, 3, 3, 4, 0];
const config = (overrides: Partial<SyncConfig> = {}): SyncConfig => ({
  gpus: 4,
  topology: 'contiguous',
  slowdown: 4,
  compute: 1,
  overlap: false,
  ...overrides,
});
/** Element-wise sum in the reverse GPU order: an independent reference for AllReduce(sum). */
const reverseSum = (vectors: number[][]) =>
  vectors[0].map((_, v) => vectors.reduceRight((s, g) => s + g[v], 0));

describe('一个 unigram 语言模型的梯度', () => {
  it('交叉熵梯度 p − c/m 与中心差分一致', () => {
    for (const w of [Array<number>(VOCAB).fill(0), trainedLogits(42), trainedLogits(7)]) {
      const tokens = [0, 3, 3, 7];
      const { gradient } = lossAndGradient(w, tokens);
      gradient.forEach((g, v) => {
        const h = 1e-6;
        const up = w.map((x, i) => (i === v ? x + h : x));
        const down = w.map((x, i) => (i === v ? x - h : x));
        const numeric =
          (lossAndGradient(up, tokens).loss - lossAndGradient(down, tokens).loss) / (2 * h);
        expect(Math.abs(numeric - g)).toBeLessThan(1e-8);
      });
      // Softmax probabilities sum to 1 and the empirical frequencies too, so the gradient sums to 0.
      expect(Math.abs(gradient.reduce((a, b) => a + b, 0))).toBeLessThan(1e-12);
    }
  });

  it('默认例子可以手算：均匀 logits 时梯度是 1/8 减去 token 频率', () => {
    const result = computeSync(config(), { tokens: DEFAULT_TOKENS, logits: 'uniform' }, 42);
    expect(result.shards.map((s) => s.length)).toEqual([2, 2, 2, 2]);
    expect(result.gradients[2]).toEqual([0.125, 0.125, 0.125, -0.875, 0.125, 0.125, 0.125, 0.125]);
    expect(result.full.gradient).toEqual([-0.25, 0, 0, -0.125, 0, 0.125, 0.125, 0.125]);
    // Binary fractions add without rounding, so every path gives exactly the same sum.
    expect(result.checks.ringVsReference).toBe(0);
    expect(result.checks.meanVsFull).toBe(0);
  });

  it('各卡分到的 token 数相同时，分片梯度的平均等于整批梯度', () => {
    for (const gpus of GPU_COUNTS)
      for (const logits of ['uniform', 'trained'] as const) {
        const result = computeSync(config({ gpus }), { tokens: DEFAULT_TOKENS, logits }, 9);
        expect(result.shards.flat()).toEqual(DEFAULT_TOKENS);
        expect(result.checks.meanVsFull).toBeLessThan(1e-15);
      }
  });

  it('不同步就各自更新，各卡参数会分叉；用同步后的梯度更新则完全一致', () => {
    const result = computeSync(config(), { tokens: DEFAULT_TOKENS, logits: 'uniform' }, 42);
    expect(result.checks.divergence).toBeGreaterThan(0.4);
    expect(result.checks.updatedReplicas).toBe(0);
    // Updating with the synchronised gradient equals one SGD step on the whole batch.
    const whole = result.w.map((w, v) => w - 0.5 * result.full.gradient[v]);
    for (const u of result.updated) u.forEach((x, v) => expect(x).toBeCloseTo(whole[v], 14));
  });
});

describe('Ring AllReduce', () => {
  it('交错环轮流访问两台机器', () => {
    expect(ringOrder(2, 'interleaved')).toEqual([0, 1]);
    expect(ringOrder(4, 'interleaved')).toEqual([0, 2, 1, 3]);
    expect(ringOrder(8, 'interleaved')).toEqual([0, 4, 1, 5, 2, 6, 3, 7]);
    expect(ringOrder(8, 'contiguous')).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
  });

  it('每张卡都得到逐元素和，各卡结果逐位相同，与另一种加法顺序在容差内一致', () => {
    for (const gpus of GPU_COUNTS)
      for (const topology of ['single', 'contiguous', 'interleaved'] as const)
        for (const seed of [3, 42, 977]) {
          const gradients = Array.from({ length: gpus }, (_, g) => trainedLogits(seed + 31 * g));
          const trace = ringAllReduce(gradients, ringOrder(gpus, topology));
          expect(trace.buffers).toHaveLength(2 * (gpus - 1) + 1);
          const sums = trace.buffers.at(-1)!.map((chunks) => chunks.flatMap((c) => c.values));
          const reference = reverseSum(gradients);
          for (const sum of sums) {
            expect(sum).toHaveLength(VOCAB);
            sum.forEach((x, v) => expect(Math.abs(x - reference[v])).toBeLessThan(1e-12));
            expect(sum).toEqual(sums[0]);
          }
          for (const chunks of trace.buffers.at(-1)!)
            for (const c of chunks) expect([...c.sources].sort()).toEqual([...Array(gpus).keys()]);
        }
  });

  it('Reduce-Scatter 之后，环上位置 k 恰好持有块 (k + 1) mod N 的完整和', () => {
    for (const gpus of GPU_COUNTS)
      for (const topology of ['contiguous', 'interleaved'] as const) {
        const order = ringOrder(gpus, topology);
        const gradients = Array.from({ length: gpus }, (_, g) => trainedLogits(100 + g));
        const trace = ringAllReduce(gradients, order);
        const middle = trace.buffers[gpus - 1];
        const reference = reverseSum(gradients);
        const size = VOCAB / gpus;
        order.forEach((gpu, k) => {
          const owned = (k + 1) % gpus;
          middle[gpu].forEach((chunk, c) => {
            // Only the owned chunk holds all N gradients; the others are partial sums.
            if (c === owned) expect(chunk.sources).toHaveLength(gpus);
            else expect(chunk.sources.length).toBeLessThan(gpus);
          });
          middle[gpu][owned].values.forEach((x, i) =>
            expect(Math.abs(x - reference[owned * size + i])).toBeLessThan(1e-12),
          );
        });
        // Every chunk is complete on exactly one GPU.
        const owners = order.map((_, k) => (k + 1) % gpus).sort((a, b) => a - b);
        expect(owners).toEqual([...Array(gpus).keys()]);
      }
  });

  it('每一轮每张卡恰好发一块、收一块；Reduce 第 r 轮发出的块已含 r + 1 张卡', () => {
    for (const gpus of GPU_COUNTS) {
      const trace = ringAllReduce(
        Array.from({ length: gpus }, (_, g) => trainedLogits(5 + g)),
        ringOrder(gpus, 'single'),
      );
      trace.transfers.forEach((round, s) => {
        expect(new Set(round.map((t) => t.from)).size).toBe(gpus);
        expect(new Set(round.map((t) => t.to)).size).toBe(gpus);
        for (const t of round) {
          expect(t.values).toHaveLength(VOCAB / gpus);
          if (s < gpus - 1) expect(t.sources).toHaveLength(s + 1);
          else expect(t.sources).toHaveLength(gpus);
        }
      });
    }
  });

  it('收发量：环形每卡 2(N − 1)P/N 个数；集中式的根卡要收、发 (N − 1)P 个数', () => {
    for (const gpus of GPU_COUNTS) {
      const result = computeSync(
        config({ gpus }),
        { tokens: DEFAULT_TOKENS, logits: 'trained' },
        1,
      );
      const perGpu = (2 * (gpus - 1) * VOCAB) / gpus;
      expect(result.ringTraffic.sent).toEqual(Array(gpus).fill(perGpu));
      expect(result.ringTraffic.received).toEqual(Array(gpus).fill(perGpu));
      expect(result.centralTraffic.sent[0]).toBe((gpus - 1) * VOCAB);
      expect(result.centralTraffic.received[0]).toBe((gpus - 1) * VOCAB);
      for (let g = 1; g < gpus; g++) {
        expect(result.centralTraffic.sent[g]).toBe(VOCAB);
        expect(result.centralTraffic.received[g]).toBe(VOCAB);
      }
      // The busiest link carries N times less in the ring.
      expect(result.centralTraffic.busiest / result.ringTraffic.busiest).toBeCloseTo(gpus / 2, 12);
      expect(result.checks.centralVsReference).toBe(0);
    }
  });

  it('全局批量按顺序平分：每张卡分到 B/N 个连续 token', () => {
    expect(shard(DEFAULT_TOKENS, 3, 4)).toEqual([4, 0]);
    for (const gpus of GPU_COUNTS)
      expect(Array.from({ length: gpus }, (_, g) => shard(DEFAULT_TOKENS, g, gpus)).flat()).toEqual(
        DEFAULT_TOKENS.slice(0, BATCH),
      );
  });
});

describe('拓扑与用时账本', () => {
  it('单机每轮 1/N u；按机器排的环只有两条跨机边，每个方向一条', () => {
    for (const gpus of GPU_COUNTS) {
      const single = ringTiming(gpus, 'single', 4);
      expect(single.round).toBeCloseTo(1 / gpus, 15);
      expect(single.total).toBeCloseTo((2 * (gpus - 1)) / gpus, 15);
      const contiguous = ringTiming(gpus, 'contiguous', 4);
      expect(contiguous.edges.filter((e) => e.cross)).toHaveLength(2);
      expect(contiguous.round).toBeCloseTo(4 / gpus, 15);
      // Equal link speeds: crossing the nodes once per direction costs nothing extra.
      expect(ringTiming(gpus, 'contiguous', 1).round).toBeCloseTo(1 / gpus, 15);
    }
  });

  it('交错环的每条边都跨机，N/2 次传输挤在同一个方向的机间链路上', () => {
    for (const gpus of [4, 8] as const) {
      const interleaved = ringTiming(gpus, 'interleaved', 2);
      expect(interleaved.edges.every((e) => e.cross)).toBe(true);
      expect(interleaved.edges.every((e) => e.sharing === gpus / 2)).toBe(true);
      expect(interleaved.round).toBeCloseTo(((gpus / 2) * 2) / gpus, 15);
      // Even with equal speeds the shared link makes it slower than the single node.
      expect(ringTiming(gpus, 'interleaved', 1).round).toBeGreaterThan(
        ringTiming(gpus, 'single', 1).round,
      );
    }
    // Two GPUs: both orders are the same ring.
    expect(ringTiming(2, 'interleaved', 4).total).toBe(ringTiming(2, 'contiguous', 4).total);
  });

  it('快边提前到达，要等最慢的边：等待时间 = 本轮用时 − 自身用时', () => {
    const timing = ringTiming(4, 'contiguous', 4);
    for (const e of timing.edges) expect(e.wait).toBeCloseTo(timing.round - e.duration, 15);
    expect(Math.min(...timing.edges.map((e) => e.wait))).toBe(0);
    expect(timing.linkUse).toBeCloseTo((2 * 0.25 + 2 * 1) / 4, 15);
  });

  it('不重叠：单步用时 = 计算 + 全部同步；重叠：与闭式解一致，且至少露出一层的同步', () => {
    for (const forward of [0.25, 1, 2.5, 4])
      for (const sync of [0.5, 1.5, 6, 12]) {
        const off = stepTimeline(LAYERS, forward, sync, false);
        const on = stepTimeline(LAYERS, forward, sync, true);
        expect(off.stepTime).toBeCloseTo(3 * LAYERS * forward + LAYERS * sync, 12);
        expect(on.stepTime).toBeCloseTo(
          Math.max(3 * LAYERS * forward + sync, LAYERS * forward + 2 * forward + LAYERS * sync),
          12,
        );
        expect(on.stepTime).toBeLessThanOrEqual(off.stepTime);
        expect(on.exposed).toBeGreaterThanOrEqual(sync - 1e-12);
        expect(on.hidden + on.exposed).toBeCloseTo(on.syncTime, 12);
        expect(on.utilization).toBeCloseTo(on.computeTime / on.stepTime, 15);
        // Each layer's AllReduce starts only after that layer's backward pass.
        for (const s of on.sync) {
          const backward = on.compute.find((c) => c.kind === 'backward' && c.layer === s.layer)!;
          expect(s.start).toBeGreaterThanOrEqual(backward.end - 1e-12);
        }
      }
  });

  it('默认配置的利用率：两台机器 4 张卡，慢 4 倍的机间链路', () => {
    const result = computeSync(config(), { tokens: DEFAULT_TOKENS, logits: 'uniform' }, 42);
    expect(result.timing.total).toBeCloseTo(6, 12);
    expect(result.timeline.off.utilization).toBeCloseTo(12 / 36, 12);
    expect(result.timeline.on.utilization).toBeCloseTo(12 / 30, 12);
    const busier = computeSync(
      config({ compute: 4 }),
      { tokens: DEFAULT_TOKENS, logits: 'uniform' },
      42,
    );
    expect(busier.timeline.on.utilization).toBeCloseTo(48 / 54, 12);
  });
});
