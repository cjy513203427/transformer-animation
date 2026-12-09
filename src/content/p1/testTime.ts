import { formatNumber as fmt } from '../../math/attention';
import { check, frame, uniforms, type Computation, type Parameters } from '../../math/p1/shared';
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
} from '../../math/p1/testTime';
import { BOOK } from '../book';
import { choice, field, lesson, type TopicDefinition } from './types';
import { T } from '../../i18n';

const SELF_CONSISTENCY = 'https://arxiv.org/abs/2203.11171';
const CODEX = 'https://arxiv.org/abs/2107.03374';
const R1 = 'https://doi.org/10.1038/s41586-025-09422-z';

/** Samples drawn with the seed for the pass@k estimate. */
export const DRAWS = 25;
const MAX_N = 25;
const BUDGET_ROWS = [1, 2, 4, 8, 16, 25];
const ANSWERS = [T('正确答案'), T('错误答案 A'), T('错误答案 B'), T('零散错误')];
const range = Array.from({ length: MAX_N }, (_, i) => i + 1);
const pct = (v: number) => `${fmt(v * 100, 1)}%`;

const majorityCurve = (mix: Mix) => range.map((n) => majorityVote(mix, n).correct);

function compute(input: number[], p: Parameters, seed: number): Computation {
  const mix = normalizeMix(input),
    [q, qa, qb, qs] = mix,
    n = p.n,
    wrongShares = [qa, qb],
    topWrong = Math.max(qa, qb),
    topWrongName = qa >= qb ? ANSWERS[1] : ANSWERS[2],
    vote = majorityVote(mix, n),
    majority = majorityCurve(mix),
    passCurve = range.map((k) => passAtK(q, k)),
    scatteredMix: Mix = [q, 0, 0, 1 - q],
    concentratedMix: Mix = [q, 1 - q, 0, 0],
    scattered = majorityCurve(scatteredMix),
    concentrated = majorityCurve(concentratedMix),
    checker = range.map((k) => bestOfN(q, p.tpr, p.fpr, k)),
    precision = checkerPrecision(q, p.tpr, p.fpr),
    passRate = q * p.tpr + (1 - q) * p.fpr;

  // Seeded draws for the pass@k estimate: the same seed replays the same 25 samples.
  const draws = uniforms(seed, DRAWS).map((u) => drawCategory(mix, u)),
    correctDraws = draws.filter((c) => c === 0).length,
    estimate = passAtKEstimate(DRAWS, correctDraws, n),
    plugIn = passAtKPlugIn(DRAWS, correctDraws, n);

  const answerTable = {
    name: T('一次采样的答案分布'),
    columns: ANSWERS,
    rows: [T('概率')],
    values: [mix],
  };
  const step0 = frame(
    T('一次采样落到各类答案的概率'),
    [answerTable],
    [
      [T('单次正确率 p'), q],
      [T('最常见的错误答案'), topWrong > 0 ? topWrongName : T('无')],
      [T('它的份额'), topWrong],
      [T('零散错误的份额'), qs],
    ],
    T('教学用的答案分布，不是某个模型的实测；每次采样相互独立。'),
  );
  step0.distribution = {
    names: ANSWERS,
    before: mix,
    caption: T(
      '四段加起来是 1。正确答案占 {#0}；错误答案 A、B 会重复出现，零散错误每次都不一样。',
      pct(q),
    ),
  };

  const step1 = frame(
    T('能核对答案时，N 次里至少对一次'),
    [
      {
        name: T('pass@N 与它的两种估计'),
        columns: [T('数值')],
        rows: [
          T('真实值 1 − (1 − p)^N'),
          T('无偏估计（{#0} 次抽样）', DRAWS),
          T('直接代入 1 − (1 − c/n)^N'),
        ],
        values: [[passAtK(q, n)], [estimate], [plugIn]],
      },
    ],
    [
      ['N', n],
      ['pass@N', passAtK(q, n)],
      [T('抽样中答对的次数 c'), correctDraws],
      [T('无偏估计'), estimate],
      [T('直接代入'), plugIn],
    ],
    T('pass@N 假设有一个完美的核对器（例如单元测试），能从 N 个回答里认出对的那个。'),
  );
  step1.plot = {
    x: { label: T('采样次数 N'), min: 1, max: MAX_N },
    y: { label: T('正确率'), min: 0, max: 1 },
    curves: [{ label: 'pass@N', points: range.map((k, i) => [k, passCurve[i]]) }],
    points: [{ label: 'pass@N', x: n, y: passAtK(q, n) }],
    guides: [
      { axis: 'y', value: q, label: T('单次 p = {#0}', fmt(q, 3)) },
      { axis: 'x', value: n, label: T('当前 N = {#0}', n) },
    ],
    caption: T(
      '只要 p > 0，N 越大越接近 1：每多一次采样，就多一次“碰上正确答案”的机会。前提是能认出哪一个是对的。',
    ),
  };

  const step2 = frame(
    T('不能核对时，选得票最多的答案'),
    [
      {
        name: T('N 票之后谁胜出'),
        columns: ANSWERS,
        rows: [T('获胜概率')],
        values: [[vote.correct, vote.wrongA, vote.wrongB, vote.scattered]],
      },
    ],
    [
      ['N', n],
      [T('多数投票正确率'), vote.correct],
      [T('单次正确率 p'), q],
      ['pass@N', passAtK(q, n)],
      [T('错误答案胜出'), vote.wrongA + vote.wrongB + vote.scattered],
    ],
    T('并列时在并列的答案里均匀随机选一个；零散错误各得一票。'),
  );
  step2.plot = {
    x: { label: T('采样次数 N'), min: 1, max: MAX_N },
    y: { label: T('正确率'), min: 0, max: 1 },
    curves: [
      { label: T('多数投票'), points: range.map((k, i) => [k, majority[i]]) },
      { label: 'pass@N', points: range.map((k, i) => [k, passCurve[i]]) },
    ],
    points: [
      { label: T('多数投票'), x: n, y: vote.correct, series: 0 },
      { label: 'pass@N', x: n, y: passAtK(q, n), series: 1 },
    ],
    guides: [{ axis: 'y', value: q, label: T('单次 p = {#0}', fmt(q, 3)) }],
    caption: T(
      '多数投票只看答案是否一致，不知道哪个是对的，所以始终在 pass@N 下方。偶数 N 会出现平局，曲线因此一高一低地起伏。',
    ),
  };

  const at = (curve: number[]) => curve[n - 1];
  const step3 = frame(
    T('同样的 p，错误答案分散还是集中'),
    [
      {
        name: T('多数投票正确率'),
        columns: ['N = 1', `N = ${n}`, `N = ${MAX_N}`],
        rows: [T('当前分布'), T('错误全部零散'), T('错误全部集中在 A')],
        values: [majority, scattered, concentrated].map((c) => [c[0], at(c), c[MAX_N - 1]]),
      },
    ],
    [
      [T('单次正确率 p'), q],
      [T('最大错误份额'), topWrong],
      [T('正确答案是最常见的答案'), q > Math.max(...wrongShares) ? T('是') : T('否')],
      [T('当前分布 N = 25'), majority[MAX_N - 1]],
      [T('错误零散 N = 25'), scattered[MAX_N - 1]],
      [T('错误集中 N = 25'), concentrated[MAX_N - 1]],
    ],
    T('三条曲线的单次正确率都是 p，只是错误答案的分布不同。'),
  );
  step3.plot = {
    x: { label: T('采样次数 N'), min: 1, max: MAX_N },
    y: { label: T('多数投票正确率'), min: 0, max: 1 },
    curves: [
      { label: T('当前'), points: range.map((k, i) => [k, majority[i]]) },
      { label: T('错误零散'), points: range.map((k, i) => [k, scattered[i]]) },
      { label: T('错误集中'), points: range.map((k, i) => [k, concentrated[i]]) },
    ],
    points: [{ label: T('当前'), x: n, y: vote.correct }],
    guides: [{ axis: 'y', value: q, label: T('单次 p = {#0}', fmt(q, 3)) }],
    caption: T(
      '票数多了，各答案的得票比例趋近它们的概率：正确答案份额最大，就越投越准；某个错误答案份额更大，就越投越错。',
    ),
  };

  const step4 = frame(
    T('核对器会出错时，多采样的上限'),
    [
      {
        name: T('三种选法在当前 N 的正确率'),
        columns: [T('正确率')],
        rows: [T('完美核对器（pass@N）'), T('当前核对器'), T('多数投票')],
        values: [[passAtK(q, n)], [at(checker)], [vote.correct]],
      },
    ],
    [
      [T('检出率 a'), p.tpr],
      [T('误放率 b'), p.fpr],
      [T('单个样本通过的概率 q'), passRate],
      [T('当前核对器'), at(checker)],
      [T('N 很大时的上限 pa/q'), precision],
    ],
    T('核对器只回答通过或不通过：对的样本以概率 a 通过，错的以概率 b 被误放。'),
  );
  step4.plot = {
    x: { label: T('采样次数 N'), min: 1, max: MAX_N },
    y: { label: T('正确率'), min: 0, max: 1 },
    curves: [
      { label: 'pass@N', points: range.map((k, i) => [k, passCurve[i]]) },
      { label: T('核对器'), points: range.map((k, i) => [k, checker[i]]) },
      { label: T('多数投票'), points: range.map((k, i) => [k, majority[i]]) },
    ],
    points: [{ label: T('核对器'), x: n, y: at(checker), series: 1 }],
    guides: [{ axis: 'y', value: precision, label: T('上限 pa/q = {#0}', fmt(precision, 3)) }],
    caption: T(
      'N 越大，几乎总能找到通过核对的样本，但通过的样本里只有 pa/q 是对的。核对器的误放率决定了上限，采样再多也越不过它。',
    ),
  };

  const rows = BUDGET_ROWS.includes(n) ? BUDGET_ROWS : [...BUDGET_ROWS, n].sort((a, b) => a - b);
  const gain = vote.correct - q,
    extraTokens = (n - 1) * p.tokens;
  const step5 = frame(
    T('生成 token 随 N 线性增长，正确率的增益递减'),
    [
      {
        name: T('预算账本'),
        columns: [T('生成 token'), 'pass@N', T('多数投票'), T('核对器')],
        rows: rows.map((k) => `N = ${k}`),
        values: rows.map((k) => [k * p.tokens, passAtK(q, k), majority[k - 1], checker[k - 1]]),
      },
    ],
    [
      [T('每次生成长度 L'), p.tokens],
      [T('当前 N 的生成 token'), n * p.tokens],
      [T('比 N = 1 多花的 token'), extraTokens],
      [T('多数投票比单次多答对'), gain],
    ],
    T('只数生成的 token；不含 prompt 预填、并行带来的延迟差别和价格。'),
  );
  step5.plot = {
    x: { label: T('生成 token（千）'), min: p.tokens / 1000, max: (MAX_N * p.tokens) / 1000 },
    y: { label: T('正确率'), min: 0, max: 1 },
    curves: [
      { label: 'pass@N', points: range.map((k, i) => [(k * p.tokens) / 1000, passCurve[i]]) },
      { label: T('核对器'), points: range.map((k, i) => [(k * p.tokens) / 1000, checker[i]]) },
      { label: T('多数投票'), points: range.map((k, i) => [(k * p.tokens) / 1000, majority[i]]) },
    ],
    points: [{ label: `N = ${n}`, x: (n * p.tokens) / 1000, y: vote.correct, series: 2 }],
    caption: T(
      '横轴是总共生成的 token：N 翻倍，花费翻倍；三条曲线却越来越平，后面每一千个 token 换来的正确率越来越少。',
    ),
  };

  const total = vote.correct + vote.wrongA + vote.wrongB + vote.scattered;
  return {
    frames: [step0, step1, step2, step3, step4, step5],
    checks: [
      check(T('多数投票各答案获胜概率之和'), [total], [1]),
      check(T('N = 1 时多数投票等于 p'), [majority[0]], [q]),
      check(T('完美核对器时 Best-of-N 等于 pass@N'), [bestOfN(q, 1, 0, n)], [passAtK(q, n)]),
    ],
    signature: majority,
  };
}

const topic: TopicDefinition = {
  id: 'test-time',
  path: '/test-time-compute',
  title: T('测试时计算：多采样、投票与核对'),
  chapter: T('第 31 章'),
  intro: T(
    '同一个问题让模型回答 N 次，再从中挑一个：有核对器时挑通过的，没有时挑出现最多的。页面按一个可编辑的答案分布精确计算正确率怎样随 N 变化，以及花了多少 token。',
  ),
  question: T('这一页想弄明白：推理时多花计算，正确率一定会提高吗'),
  headline: T('多采样几次再挑答案：什么时候越挑越准，什么时候越投越错？'),
  why: {
    question: T('权重不变，多算几遍为什么能答得更好？'),
    points: [
      T(
        '训练结束后权重固定，但推理时仍可以多花计算：生成更长的推理、采样多个回答再投票，或用核对器挑选。第 31 章把这称为 Test-Time Compute。',
      ),
      T(
        '收益取决于怎样挑。本页把一道题的答案看成一个概率分布，精确算出 pass@N、多数投票和带核对器的挑选在 N = 1 到 25 时的正确率，并把花费记成生成 token。',
      ),
    ],
    book: [T('第 31.2 节 · Test-Time Compute Scaling'), BOOK.ch31],
  },
  input: [40, 25, 10, 25],
  inputRange: [0, 100],
  inputNames: ANSWERS,
  inputCaption: T(
    '四个非负权重，按比例换算成一次采样落到各类答案的概率（全为 0 时按均匀分布）。“零散错误”表示每次都不一样的错误答案，各自只得一票。',
  ),
  randomInput: (seed) => uniforms(seed, 4).map((u) => Math.round(u * 20) * 5),
  fields: [
    field('n', T('采样次数 N'), 5, 1, MAX_N, 1, [1, 2, 3, 4, 5]),
    field('tpr', T('核对器检出率 a'), 0.9, 0.5, 1, 0.05, [4, 5]),
    field('fpr', T('核对器误放率 b'), 0.1, 0, 0.5, 0.05, [4, 5]),
    choice(
      'tokens',
      T('每次生成长度 L'),
      2000,
      [
        { value: 500, label: '500' },
        { value: 2000, label: '2000' },
        { value: 8000, label: '8000' },
      ],
      [5],
    ),
  ],
  steps: [
    lesson({
      name: T('答案分布'),
      title: T('采样一次，答对的概率是多少？'),
      formula: String.raw`p=P(a=a^{*}),\qquad p+q_A+q_B+q_S=1`,
      symbols: [
        ['a', T('一次采样得到的最终答案')],
        ['a^{*}', T('正确答案')],
        ['p', T('单次正确率')],
        ['q_A,\\ q_B', T('两个会重复出现的错误答案各自的概率')],
        ['q_S', T('零散错误的总概率：每次都不一样，各得一票')],
      ],
      explanation: (c) =>
        T(
          '把一道题的所有回答按最终答案归类：答对的概率 p = {#0}；最常见的错误答案是 {#1}，占 {#2}；零散错误占 {#3}。温度大于 0 时每次采样都从这个分布里独立抽一个答案。这里的数字是教学设定，不是某个模型的实测。',
          fmt(c.metric(T('单次正确率 p')), 3),
          c.text(T('最常见的错误答案')),
          fmt(c.metric(T('它的份额')), 3),
          fmt(c.metric(T('零散错误的份额')), 3),
        ),
      prompt: T('p 小于 0.5 时，多数投票一定会选错吗？'),
      takeaway: T('多采样的效果，取决于整个答案分布，而不只是单次正确率。'),
      book: [T('第 31.2 节 · Test-Time Compute Scaling'), BOOK.ch31],
    }),
    lesson({
      name: 'pass@k',
      title: T('能核对时：N 次里至少对一次的概率'),
      formula: String.raw`\text{pass@}N=1-(1-p)^{N},\qquad \widehat{\text{pass@}k}=1-\binom{n-c}{k}\Big/\binom{n}{k}`,
      symbols: [
        ['N', T('采样次数')],
        ['n', T('评测时实际采样的次数（本页 25）')],
        ['c', T('这 n 次里答对的次数')],
        ['k', T('要估计的 pass@k 中的 k，本页取 N')],
      ],
      explanation: (c) =>
        T(
          '如果能认出对的那个（例如代码有单元测试），N = {#0} 次里至少一次答对的概率是 1 − (1 − p)^N = {#1}。评测时 p 未知，只能多采样再估计：用当前种子抽了 {#2} 次，答对 c = {#3} 次。Chen 等人的无偏估计给出 {#4}；直接把 c/n 代入 1 − (1 − c/n)^N 得到 {#5}，这种代入在平均意义上偏低。',
          c.metric('N'),
          fmt(c.metric('pass@N'), 4),
          DRAWS,
          c.metric(T('抽样中答对的次数 c')),
          fmt(c.metric(T('无偏估计')), 4),
          fmt(c.metric(T('直接代入')), 4),
        ),
      prompt: T('pass@N 很高，是否说明模型交出的那一个答案大概率是对的？'),
      takeaway: T('pass@N 假设有完美核对器；它是挑选的上限，不是模型独自交卷的正确率。'),
      book: [T('第 31.4.4 节 · R1-Zero 的“涌现”'), BOOK.ch31],
      source: ['Chen et al. 2021 · §2.1, Eq. 1', CODEX],
    }),
    lesson({
      name: T('多数投票'),
      title: T('不能核对时：选出现次数最多的答案'),
      formula: String.raw`\hat a=\arg\max_{a}\sum_{i=1}^{N}\mathbf{1}[a_i=a]`,
      symbols: [
        ['a_i', T('第 i 次采样的最终答案')],
        ['\\mathbf{1}[\\cdot]', T('条件成立记 1 票，否则 0')],
        ['\\hat a', T('得票最多的答案；并列时均匀随机选一个')],
      ],
      explanation: (c) =>
        T(
          'Self-Consistency 不看推理过程，只统计最终答案的票数。N = {#0} 时，正确答案胜出的概率是 {#1}，比单次的 {#2} {#3}；同样 N 的 pass@N 是 {#4}。投票不知道哪个答案是对的，只是赌“对的答案最常见”，所以总在 pass@N 下方。',
          c.metric('N'),
          fmt(c.metric(T('多数投票正确率')), 4),
          fmt(c.metric(T('单次正确率 p')), 4),
          c.metric(T('多数投票正确率')) >= c.metric(T('单次正确率 p')) ? T('高') : T('低'),
          fmt(c.metric('pass@N'), 4),
        ),
      prompt: T('把 N 从 4 改成 5，正确率为什么可能比 N = 4 更高一截？'),
      takeaway: T('多数投票把“答案一致”当作“答案正确”的证据；这个前提不总成立。'),
      book: [T('第 31.4.4 节 · R1-Zero 的“涌现”'), BOOK.ch31],
      source: ['Wang et al. 2022 · Self-Consistency, §2', SELF_CONSISTENCY],
    }),
    lesson({
      name: T('越投越错'),
      title: T('同样的 p，为什么有时越投越准、有时越投越错？'),
      formula: String.raw`P(\hat a=a^{*})\xrightarrow{N\to\infty}\begin{cases}1,&p>\max_j q_j\\0,&p<\max_j q_j\end{cases}`,
      symbols: [
        ['q_j', T('第 j 个会重复出现的错误答案的概率')],
        ['\\max_j q_j', T('最常见的那个错误答案的份额')],
      ],
      explanation: (c) =>
        T(
          '三条曲线的单次正确率都是 p = {#0}。错误答案全部零散时，它们互相抢不到票，N = 25 的正确率是 {#1}；错误答案全部集中在 A 时，A 的份额 {#2} 超过 p，N = 25 的正确率掉到 {#3}。{#4}N = 25 时为 {#5}。决定方向的是“正确答案是不是众数”，不是 p 是否过半。',
          fmt(c.metric(T('单次正确率 p')), 3),
          fmt(c.metric(T('错误零散 N = 25')), 4),
          fmt(1 - c.metric(T('单次正确率 p')), 3),
          fmt(c.metric(T('错误集中 N = 25')), 4),
          c.text(T('正确答案是最常见的答案')) === T('是')
            ? T('当前分布中正确答案是最常见的答案，')
            : T('当前分布中正确答案不是最常见的答案，'),
          fmt(c.metric(T('当前分布 N = 25')), 4),
        ),
      prompt: T('模型有一种系统性的常见错误时，多投几次会怎样？'),
      takeaway: T('多数投票会放大最常见的答案：它对，就越投越准；它错，就越投越错。'),
      book: [T('第 31.2 节 · Test-Time Compute Scaling'), BOOK.ch31],
      source: ['Wang et al. 2022 · Self-Consistency, §2', SELF_CONSISTENCY],
    }),
    lesson({
      name: T('核对器'),
      title: T('核对器会出错时，采样再多也有上限'),
      formula: String.raw`P_{\text{BoN}}=\bigl(1-(1-q)^{N}\bigr)\frac{pa}{q}+(1-q)^{N}\frac{p(1-a)}{1-q},\qquad q=pa+(1-p)b`,
      symbols: [
        ['a', T('检出率：正确样本通过核对的概率')],
        ['b', T('误放率：错误样本被误判为通过的概率')],
        ['q', T('一个样本通过核对的概率')],
        ['pa/q', T('通过核对的样本里正确的比例，即 N 很大时的上限')],
      ],
      explanation: (c) =>
        T(
          '每个样本交给核对器：对的以 a = {#0} 通过，错的以 b = {#1} 被误放。从通过的样本里随机交一个，全都不通过就随机交一个。N = {#2} 时正确率为 {#3}。N 越大越容易找到通过的样本，但通过的样本中只有 pa/q = {#4} 是对的，这就是上限；a = 1、b = 0 时公式退化为 pass@N。',
          fmt(c.metric(T('检出率 a'))),
          fmt(c.metric(T('误放率 b'))),
          c.config.n,
          fmt(c.metric(T('当前核对器')), 4),
          fmt(c.metric(T('N 很大时的上限 pa/q')), 4),
        ),
      prompt: T('核对器的误放率 b 从 0.1 降到 0.05，和把 N 翻倍，哪个更能提高上限？'),
      takeaway: T('有核对器时，上限由核对器的精确率决定，而不是由采样次数决定。'),
      book: [T('第 31.2 节 · Test-Time Compute Scaling'), BOOK.ch31],
    }),
    lesson({
      name: T('预算账本'),
      title: T('多花的 token 换来多少正确率？'),
      formula: String.raw`C_{\text{gen}}=N\times L`,
      symbols: [
        ['C_{\\text{gen}}', T('生成的 token 总数')],
        ['L', T('每个回答生成的 token 数')],
        ['N', T('采样次数')],
      ],
      explanation: (c) =>
        T(
          '每个回答生成 L = {#0} 个 token，N = {#1} 次共 {#2} 个，比只答一次多花 {#3}。多数投票比单次多答对 {#4}。表中 N 每翻一倍，花费翻一倍，正确率的增量却越来越小。真实系统还要算 prompt 预填、并行带来的延迟和价格；这些不在本表中。',
          c.metric(T('每次生成长度 L')),
          c.config.n,
          c.metric(T('当前 N 的生成 token')),
          c.metric(T('比 N = 1 多花的 token')),
          pct(c.metric(T('多数投票比单次多答对'))),
        ),
      prompt: T('预算固定时，“生成 8 次、每次 2000 token”和“生成 1 次、16000 token”可以直接比吗？'),
      takeaway: T('测试时计算按 token 线性付费，收益却递减；值不值得，要看这道题的答案分布。'),
      book: [T('第 31.6.2 节 · Thinking Budget 控制'), BOOK.ch31],
    }),
  ],
  compute,
  examples: [
    { name: T('正确答案最常见'), input: [40, 25, 10, 25] },
    { name: T('错误答案 A 更常见'), input: [30, 45, 5, 20] },
    { name: T('p = 0.4，错误全部零散'), input: [40, 0, 0, 60] },
    { name: T('p = 0.4，错误全部集中'), input: [40, 60, 0, 0] },
    {
      name: T('核对器很弱'),
      input: [40, 25, 10, 25],
      parameters: { tpr: 0.6, fpr: 0.4 },
    },
  ],
  prediction: {
    key: 'tpr',
    target: 0.6,
    question: T('只把核对器的检出率改成 0.6，多数投票在 N = 1 到 25 的正确率会变吗？'),
    label: T('多数投票正确率（N = 1 到 25）'),
  },
  sources: [
    { title: T('原书第 31 章 · 推理模型革命'), url: BOOK.ch31 },
    {
      title: 'Wang et al. 2022 · Self-Consistency Improves Chain of Thought Reasoning',
      url: SELF_CONSISTENCY,
    },
    { title: 'Chen et al. 2021 · Evaluating Large Language Models Trained on Code', url: CODEX },
    { title: 'DeepSeek-AI 2025 · DeepSeek-R1 (Nature)', url: R1 },
  ],
  limits: [
    T(
      '每次采样相互独立、来自同一个答案分布。真实模型的多次回答常常共享同一种错误，相关性会让投票和核对的收益更小。',
    ),
    T(
      '假设答案来自固定集合并能可靠提取、比较（Self-Consistency 论文也这样限定）；开放式回答要先规范化，提取失败本页没有建模。',
    ),
    T(
      '核对器对每个样本独立判断，检出率与误放率不随样本变化；只有通过和不通过两种结果，没有按分数排序。并列时在并列答案中均匀随机选一个。',
    ),
    T(
      '成本只数生成 token，不含 prompt 预填、KV Cache、并行与串行的延迟差别和 API 价格；“一次长推理”与“多次短回答”的正确率无法用同一个答案分布描述，本页不比较两者。',
    ),
  ],
  bookNotes: [
    T(
      '原书中文版 31.2.3 把核心关系写成“总性能 = 模型能力 × f(推理计算量)”，f 随计算量增加。本页的“越投越错”一步给出反例：最常见的答案是错的时，多数投票的正确率随采样次数下降；带核对器时也会停在 pa/q 的上限。',
    ),
    T(
      '原书 31.4.4 的 R1-Zero 曲线并列了 AIME 的 71.0%（pass@1）和 86.7%（多数投票）。英文版写明后者是 64 次采样的多数投票，中文版没有写 N。两者是同一个模型的两种评测口径：后者每题采样 64 次再投票，不是单次回答变好了。',
    ),
    T(
      '原书中文版 31.6.2 给思考预算 0、8192、24576 token 标了 1×、2×、6× 的成本倍数，没有出处；本页只按生成 token 数记账，不使用这些倍数。',
    ),
  ],
  verifiedDate: '2026-12-08',
};
export default topic;
