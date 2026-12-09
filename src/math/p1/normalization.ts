import {
  check,
  frame,
  mean,
  softmax,
  sum,
  tensor,
  type Computation,
  type NumberLine,
  type Parameters,
} from './shared';
import { T } from '../../i18n';
export function normalize(x: number[], eps: number) {
  const mu = mean(x),
    centered = x.map((v) => v - mu),
    variance = mean(centered.map((v) => v * v)),
    squareMean = mean(x.map((v) => v * v));
  const ln = centered.map((v) => v / Math.sqrt(variance + eps)),
    rms = x.map((v) => v / Math.sqrt(squareMean + eps));
  return {
    mu,
    centered,
    variance,
    squareMean,
    ln,
    rms,
    lnDenominator: Math.sqrt(variance + eps),
    rmsDenominator: Math.sqrt(squareMean + eps),
  };
}
/** Tokens 1 and 2 of the LayerNorm-vs-BatchNorm batch; token 1's d0 is replaced by a parameter. */
export const BATCH_ROWS = [
  [10, 6, 2, 4],
  [-4, 8, 4, 0],
];
/** Running statistics a trained BatchNorm would have stored: teaching constants, not measured. */
export const RUNNING_MEAN = [8, 5, 4, 4];
export const RUNNING_VAR = [60, 6, 3, 10];
/** LayerNorm core of every row: statistics over the feature axis of that row only. */
export const layerNormRows = (X: number[][], eps: number) => X.map((row) => normalize(row, eps).ln);
/** BatchNorm core in training mode: statistics of every feature over the batch (divide by B). */
export function batchNormColumns(X: number[][], eps: number) {
  const columns = X[0].map((_, i) => X.map((row) => row[i])),
    mu = columns.map(mean),
    variance = columns.map((c, i) => mean(c.map((v) => (v - mu[i]) ** 2)));
  return {
    mu,
    variance,
    out: X.map((row) => row.map((v, i) => (v - mu[i]) / Math.sqrt(variance[i] + eps))),
  };
}
/** BatchNorm core in inference mode: stored running statistics, the same for every batch. */
export const batchNormInference = (X: number[][], mu: number[], variance: number[], eps: number) =>
  X.map((row) => row.map((v, i) => (v - mu[i]) / Math.sqrt(variance[i] + eps)));
export function normalization(x: number[], p: Parameters): Computation {
  const n = normalize(x, p.eps),
    gamma = x.map((_, i) => (i === 0 ? p.gain : 1)),
    beta = x.map((_, i) => (i === 0 ? p.bias : 0));
  const ln = n.ln.map((v, i) => v * gamma[i] + beta[i]),
    rms = n.rms.map((v, i) => v * gamma[i]);
  const scores = x.map((v, i) =>
    p.mask === 2 || (p.mask === 1 && i === x.length - 1) ? -Infinity : v / p.temperature,
  );
  const m = Math.max(...scores),
    ex = scores.map((s) => (s === -Infinity ? 0 : Math.exp(s - m))),
    prob = softmax(scores);
  const changed = x.map((v) => v + p.shift),
    n2 = normalize(changed, p.eps),
    shiftedProb = softmax(scores.map((s) => (s === -Infinity ? s : s + p.shift / p.temperature)));
  const names = x.map((_, i) => 'd' + i),
    sd = Math.sqrt(n.variance);
  // A batch of three tokens: token 0 is the input row; the counterfactual adds 10 to token 1's d0.
  const neighbor = p.neighbor ?? BATCH_ROWS[0][0],
    batch = [x, [neighbor, ...BATCH_ROWS[0].slice(1)], BATCH_ROWS[1]],
    moved = batch.map((row, t) => (t === 1 ? [row[0] + 10, ...row.slice(1)] : row)),
    lnBatch = layerNormRows(batch, p.eps),
    bn = batchNormColumns(batch, p.eps),
    infer = batchNormInference(batch, RUNNING_MEAN, RUNNING_VAR, p.eps),
    tokens = ['token 0', 'token 1', 'token 2'],
    firstRowChange = (a: number[][], b: number[][]) =>
      Math.max(...a[0].map((v, i) => Math.abs(v - b[0][i])));
  const lines: (NumberLine | undefined)[] = [
    {
      rows: [
        { label: T('原 x'), values: x },
        { label: 'x − μ', values: n.centered },
      ],
      names,
      shared: true,
      markers: [
        { row: 0, value: n.mu, label: 'μ' },
        { row: 1, value: 0, label: '0' },
      ],
      caption: T('同一把尺：减去 μ 只是整体平移，点之间的距离不变'),
    },
    {
      rows: [
        { label: 'x − μ', values: n.centered },
        { label: 'z', values: n.ln },
      ],
      names,
      shared: false,
      markers: [
        { row: 0, value: -sd, label: '−σ' },
        { row: 0, value: sd, label: '+σ' },
        { row: 1, value: -1, label: '−1' },
        { row: 1, value: 1, label: '+1' },
      ],
      caption: T('各行各用一把尺：除以 σ 后，原来的 ±σ 落到 ±1 附近，点的相对位置不变'),
    },
    {
      rows: [
        { label: T('原 x'), values: x },
        { label: 'RMSNorm r', values: n.rms },
      ],
      names,
      shared: false,
      markers: [
        { row: 0, value: 0, label: '0' },
        { row: 1, value: 0, label: '0' },
      ],
      caption: T('各行各用一把尺：RMSNorm 不平移，只按同一个分母缩放，0 的位置不动'),
    },
    undefined,
    undefined,
    {
      rows: [
        { label: T('token 0：LN'), values: lnBatch[0] },
        { label: T('token 0：BN 训练'), values: bn.out[0] },
        { label: T('token 0：BN 推理'), values: infer[0] },
      ],
      names,
      shared: true,
      markers: [{ row: 0, value: 0, label: '0' }],
      caption: T('同一个 token 的三种输出，同一把尺。改 token 1 的 d0，只有“BN 训练”这一行会动。'),
    },
  ];
  return {
    frames: [
      frame(
        T('沿特征轴统计，同一 token 的四个坐标'),
        [tensor('x [1, 4]', x), tensor('x − μ', n.centered)],
        [
          ['μ', n.mu],
          [T('方差（除以 D）'), n.variance],
          [T('均方'), n.squareMean],
        ],
      ),
      frame(
        T('中心化后，除以标准差与 ε 构成的分母'),
        [tensor('x − μ', n.centered), tensor(T('LayerNorm 核心 z'), n.ln)],
        [
          [T('分母'), n.lnDenominator],
          [T('z 均值'), mean(n.ln)],
          [T('z 方差'), mean(n.ln.map((v) => v * v))],
        ],
        T('ε > 0 时方差通常略小于 1；常量向量的 z 为 0。'),
      ),
      frame(
        T('RMSNorm 不减均值，保留原向量的符号'),
        [tensor(T('原 x'), x), tensor(T('RMSNorm 核心 r'), n.rms)],
        [
          [T('RMS 分母'), n.rmsDenominator],
          [T('r 均值'), mean(n.rms)],
          [T('r 均方'), mean(n.rms.map((v) => v * v))],
        ],
      ),
      frame(
        T('逐坐标缩放；本例只编辑第 0 维参数'),
        [
          tensor('γ', gamma),
          tensor(T('β（只用于 LN）'), beta),
          tensor(T('LN 输出 y'), ln),
          tensor(T('RMS 输出 y'), rms),
        ],
        [
          [T('LN 输出均值'), mean(ln)],
          [T('RMS 输出均值'), mean(rms)],
        ],
        T('γ、β 是可训练参数；这里仅做前向干预，没有优化器更新。'),
      ),
      frame(
        T('同一组数现在作为候选分数，沿候选轴 Softmax'),
        [tensor(T('分数 / τ + Mask'), scores), tensor('exp(s − m)', ex), tensor(T('概率 P'), prob)],
        [
          [T('最大值 m'), m],
          [T('指数和'), sum(ex)],
          [T('概率和'), sum(prob)],
        ],
        p.mask === 2
          ? T('全部屏蔽：数学上没有合法分布，本工具返回全零并明确标记。')
          : T('减去最大值保证指数不溢出；不会改变概率。'),
      ),
      frame(
        T('同一个 batch，LayerNorm 按行统计，BatchNorm 按列统计'),
        [
          { name: 'batch X [3, 4]', rows: tokens, columns: names, values: batch },
          {
            name: T('每列的统计量'),
            rows: ['μ_B', 'σ²_B', 'μ_run', 'σ²_run'],
            columns: names,
            values: [bn.mu, bn.variance, RUNNING_MEAN, RUNNING_VAR],
          },
          { name: T('LayerNorm：每行各自统计'), rows: tokens, columns: names, values: lnBatch },
          {
            name: T('BatchNorm 训练：每列跨 batch 统计'),
            rows: tokens,
            columns: names,
            values: bn.out,
          },
          { name: T('BatchNorm 推理：用运行统计量'), rows: tokens, columns: names, values: infer },
        ],
        [
          [T('token 1 的 d0'), neighbor],
          [T('token 0 的 LN 输出 d0'), lnBatch[0][0]],
          [T('d0 列的 batch 均值'), bn.mu[0]],
          [T('d0 列的 batch 方差'), bn.variance[0]],
          [T('token 0 的 BN 训练输出 d0'), bn.out[0][0]],
          [T('token 0 的 BN 推理输出 d0'), infer[0][0]],
          [
            T('token 1 的 d0 加 10：token 0 的 LN 变化'),
            firstRowChange(lnBatch, layerNormRows(moved, p.eps)),
          ],
          [
            T('token 1 的 d0 加 10：token 0 的 BN 训练变化'),
            firstRowChange(bn.out, batchNormColumns(moved, p.eps).out),
          ],
          [
            T('token 1 的 d0 加 10：token 0 的 BN 推理变化'),
            firstRowChange(infer, batchNormInference(moved, RUNNING_MEAN, RUNNING_VAR, p.eps)),
          ],
        ],
        T(
          'token 0 是前几步那一行，另两个 token 只在这一步出现。运行均值和方差是教学常数，代表训练中累积的结果；这里只比较归一化核心，不含 γ、β。',
        ),
      ),
      frame(
        T('整行平移后：LN 与 Softmax 保持，RMS 通常改变'),
        [
          tensor('x′ = x + c', changed),
          tensor('LN(x′)', n2.ln),
          tensor('RMS(x′)', n2.rms),
          tensor('Softmax(x′)', shiftedProb),
        ],
        [[T('平移 c'), p.shift]],
        T('比较固定 ε、温度与 Mask，使用仿射之前的归一化结果。退化输入可能让 RMS 也恰好不变。'),
      ),
    ].map((item, index) => (lines[index] ? { ...item, line: lines[index] } : item)),
    checks: [
      check(T('LN 平移不变'), n.ln, n2.ln),
      check(T('Softmax 平移不变'), prob, shiftedProb),
      check(T('合法概率和'), [sum(prob)], [p.mask === 2 ? 0 : 1]),
      check(T('batch 中 token 0 的 LN 与单独计算一致'), lnBatch[0], n.ln),
      check(
        T('BN 训练输出每列均值为 0'),
        names.map((_, i) => mean(bn.out.map((row) => row[i]))),
        names.map(() => 0),
        1e-9,
      ),
    ],
    signature: n2.rms,
  };
}
