import { formatNumber as fmt } from '../../math/attention';
import {
  FITS,
  KAPLAN_A,
  RULE_TOKENS_PER_PARAMETER,
  gridMinimum,
  isoFlopLoss,
  isoFlopSlope,
  loss,
  lossTerms,
  optimum,
  ruleAllocation,
  trainingFlops,
} from '../../math/p1/scaling';
import { check, frame, sample, type Computation, type Parameters } from '../../math/p1/shared';
import { chapterUrl } from '../book';
import { choice, lesson, type TopicDefinition } from './types';
import { T } from '../../i18n';

const APPENDIX_A = chapterUrl('附录A-Scaling-Law与计算量估算/');
const CHINCHILLA = 'https://arxiv.org/abs/2203.15556';
const REPLICATION = 'https://arxiv.org/abs/2404.10102v2';
const KAPLAN = 'https://arxiv.org/abs/2001.08361';
const LLAMA = 'https://arxiv.org/abs/2302.13971';

const SUPERSCRIPT = '⁰¹²³⁴⁵⁶⁷⁸⁹';
/** 2.8×10¹¹: three significant digits, for counts too large to read as plain numbers. */
export function sci(value: number, digits = 3) {
  let exponent = Math.floor(Math.log10(value)),
    mantissa = Number((value / 10 ** exponent).toPrecision(digits));
  if (mantissa >= 10) {
    mantissa /= 10;
    exponent += 1;
  }
  const power = String(exponent)
    .replace('-', '⁻')
    .replace(/\d/g, (d) => SUPERSCRIPT[Number(d)]);
  return `${mantissa}×10${power}`;
}
const billions = (value: number) => value / 1e9;
const log10 = Math.log10;
/** Rounded log₁₀ of a published count, so the input fields stay readable. */
const magnitude = (value: number) => Number(log10(value).toFixed(4));

const FIT_NAMES = [T('论文印出值'), T('未舍入值'), T('复现重拟合')];
const FIT_SHORT = [T('印出值'), T('未舍入'), T('复现')];
const RULE_NAME = T('每参数 20 token');
const N_COLUMN = T('N（×10⁹）'),
  D_COLUMN = T('D（×10⁹）');

function bounds(values: number[], pad: number) {
  return { min: Math.min(...values) - pad, max: Math.max(...values) + pad };
}

function compute(input: number[], p: Parameters): Computation {
  const fit = FITS[p.fit],
    [x, y] = input,
    N = 10 ** x,
    D = 10 ** y,
    C = trainingFlops(N, D),
    logC = log10(C),
    terms = lossTerms(fit, N, D),
    best = optimum(fit, C),
    xStar = log10(best.N),
    rule = ruleAllocation(C),
    grown = optimum(fit, p.growth * C);

  // Step 1: L as N grows with D held at the current value.
  const lo1 = Math.min(8, x - 0.5),
    hi1 = Math.max(13, x + 0.5),
    fixedData = sample(lo1, hi1, 81, (v) => loss(fit, 10 ** v, D));
  const step1 = frame(
    T('当前配置的三项损失'),
    [
      {
        name: T('L 的三项'),
        columns: ['E', 'A/N^α', 'B/D^β', 'L'],
        rows: [T('当前配置')],
        values: [[fit.E, terms.model, terms.data, terms.loss]],
      },
    ],
    [
      ['N', sci(N)],
      ['D', sci(D)],
      ['E', fit.E],
      [T('模型项'), terms.model],
      [T('数据项'), terms.data],
      ['L', terms.loss],
      [T('D 固定时的下限'), fit.E + terms.data],
    ],
  );
  step1.plot = {
    x: { label: 'log₁₀ N', min: lo1, max: hi1 },
    y: { label: 'L', ...bounds([fit.E, ...fixedData.map(([, v]) => v)], 0.05) },
    curves: [{ label: T('L（D 固定）'), points: fixedData }],
    points: [{ label: 'L', x, y: terms.loss }],
    guides: [
      { axis: 'y', value: fit.E, label: 'E' },
      { axis: 'y', value: fit.E + terms.data, label: T('E + 数据项') },
    ],
    caption: T(
      '横轴是参数量的常用对数，训练 token 数 D 保持当前值。N 越大，模型项越小，曲线贴近“E + 数据项”这条下限。',
    ),
  };

  // Step 2: each reducible term is a straight line in log–log coordinates.
  const modelLine = (v: number) => log10(fit.A) - fit.alpha * v,
    dataLine = (v: number) => log10(fit.B) - fit.beta * v,
    lines = [sample(7, 14, 57, modelLine), sample(7, 14, 57, dataLine)];
  const step2 = frame(
    T('两项可降低的损失随规模变化'),
    [
      {
        name: T('规模放大后每项乘的系数'),
        columns: ['×2', '×10'],
        rows: [T('模型项'), T('数据项')],
        values: [
          [2 ** -fit.alpha, 10 ** -fit.alpha],
          [2 ** -fit.beta, 10 ** -fit.beta],
        ],
      },
    ],
    [
      ['α', fit.alpha],
      ['β', fit.beta],
      ['10^(−α)', 10 ** -fit.alpha],
      ['10^(−β)', 10 ** -fit.beta],
    ],
  );
  step2.plot = {
    x: { label: T('log₁₀ 规模（N 或 D）'), min: 7, max: 14 },
    y: {
      label: T('log₁₀ 项'),
      ...bounds(
        lines.flat().map(([, v]) => v),
        0.1,
      ),
    },
    curves: [
      { label: T('模型项'), points: lines[0] },
      { label: T('数据项'), points: lines[1] },
    ],
    points: [
      { label: 'N', x, y: modelLine(x), series: 0 },
      { label: 'D', x: y, y: dataLine(y), series: 1 },
    ],
    caption: T(
      '纵轴是各项的常用对数，两条直线的斜率分别是 −α 和 −β。损失本身不在一条直线上，因为还要加上不可约项 E。',
    ),
  };

  // Step 3: every point on the line D = C/(6N) costs the same compute.
  const ruleX = log10(rule.N),
    lo3 = Math.min(x, ruleX) - 1,
    hi3 = Math.max(x, ruleX) + 1,
    budgetLine = sample(lo3, hi3, 41, (v) => logC - log10(6) - v),
    ruleLine = sample(lo3, hi3, 41, (v) => v + log10(RULE_TOKENS_PER_PARAMETER));
  const step3 = frame(
    T('同一预算的两种分配'),
    [
      {
        name: T('同一预算的两种分配'),
        columns: [N_COLUMN, D_COLUMN, 'D/N', 'log₁₀ C'],
        rows: [T('当前配置'), RULE_NAME],
        values: [
          [billions(N), billions(D), D / N, logC],
          [billions(rule.N), billions(rule.D), RULE_TOKENS_PER_PARAMETER, logC],
        ],
      },
    ],
    [
      ['C', sci(C)],
      ['D/N', D / N],
      [T('20 token 规则的 N'), sci(rule.N)],
      [T('20 token 规则的 D'), sci(rule.D)],
    ],
  );
  step3.plot = {
    x: { label: 'log₁₀ N', min: lo3, max: hi3 },
    y: {
      label: 'log₁₀ D',
      ...bounds(
        [...budgetLine, ...ruleLine].map(([, v]) => v),
        0.2,
      ),
    },
    curves: [
      { label: T('同一 C'), points: budgetLine },
      { label: 'D = 20N', points: ruleLine },
    ],
    points: [
      { label: T('当前'), x, y, series: 0 },
      { label: '20N', x: ruleX, y: log10(rule.D), series: 1 },
    ],
    caption: T(
      '两轴都取常用对数。斜率为 −1 的直线上每一点花的算力相同；它与 D = 20N 的交点就是“每参数 20 个 token”的分配。',
    ),
  };

  // Step 4: walk along the fixed budget; the closed-form optimum is the lowest point.
  const lo4 = Math.min(x, xStar) - 1,
    hi4 = Math.max(x, xStar) + 1,
    isoCurve = sample(lo4, hi4, 101, (v) => isoFlopLoss(fit, C, 10 ** v));
  const step4 = frame(
    T('同一预算下的损失曲线'),
    [
      {
        name: T('同一预算：当前与最优'),
        columns: [N_COLUMN, D_COLUMN, 'D/N', 'L'],
        rows: [T('当前配置'), T('最优 N*')],
        values: [
          [billions(N), billions(D), D / N, terms.loss],
          [billions(best.N), billions(best.D), best.D / best.N, best.loss],
        ],
      },
    ],
    [
      ['N*', sci(best.N)],
      ['D*', sci(best.D)],
      ['D*/N*', best.D / best.N],
      [T('当前损失'), terms.loss],
      [T('最低损失'), best.loss],
      [T('多出的损失'), terms.loss - best.loss],
      ['N / N*', N / best.N],
      [T('取 2N* 时多出的损失'), isoFlopLoss(fit, C, 2 * best.N) - best.loss],
    ],
  );
  step4.plot = {
    x: { label: 'log₁₀ N', min: lo4, max: hi4 },
    y: {
      label: 'L',
      ...bounds(
        isoCurve.map(([, v]) => v),
        0.02,
      ),
    },
    curves: [{ label: T('同一 C 的 L'), points: isoCurve }],
    points: [
      { label: T('当前'), x, y: terms.loss, series: 0 },
      { label: '', x: xStar, y: best.loss, series: 1 },
    ],
    guides: [{ axis: 'x', value: xStar, label: 'N*' }],
    caption: T(
      '每一点都花同样的算力 C：往右模型变大、训练 token 变少。竖线是解析解 N*，正好落在曲线最低处。',
    ),
  };

  // Step 5: three coefficient sets for the same functional form, at the same budget.
  const fitted = FITS.map((f) => optimum(f, C)),
    starX = fitted.map((o) => log10(o.N)),
    lo5 = Math.min(...starX, ruleX) - 1.2,
    hi5 = Math.max(...starX, ruleX) + 1.2,
    fitCurves = FITS.map((f, i) => ({
      label: FIT_SHORT[i],
      points: sample(lo5, hi5, 101, (v) => isoFlopLoss(f, C, 10 ** v)),
    })),
    sizes = fitted.map((o) => o.N);
  const step5 = frame(
    T('同一预算下三组拟合的推荐'),
    [
      {
        name: T('同一预算下的推荐分配'),
        columns: ['a', N_COLUMN, D_COLUMN, 'D/N', T('按所选拟合的 L')],
        rows: [...FIT_NAMES, RULE_NAME],
        values: [
          ...fitted.map((o) => [o.a, billions(o.N), billions(o.D), o.D / o.N, loss(fit, o.N, o.D)]),
          [
            0.5,
            billions(rule.N),
            billions(rule.D),
            RULE_TOKENS_PER_PARAMETER,
            loss(fit, rule.N, rule.D),
          ],
        ],
      },
    ],
    [
      [T('D*/N*：论文印出值'), fitted[0].D / fitted[0].N],
      [T('D*/N*：未舍入值'), fitted[1].D / fitted[1].N],
      [T('D*/N*：复现重拟合'), fitted[2].D / fitted[2].N],
      [T('最大与最小 N* 之比'), Math.max(...sizes) / Math.min(...sizes)],
    ],
  );
  step5.plot = {
    x: { label: 'log₁₀ N', min: lo5, max: hi5 },
    y: {
      label: 'L',
      ...bounds(
        fitCurves.flatMap((c) => c.points.map(([, v]) => v)),
        0.02,
      ),
    },
    curves: fitCurves,
    points: fitted.map((o, i) => ({ label: '', x: starX[i], y: o.loss, series: i })),
    guides: [{ axis: 'x', value: ruleX, label: '20N' }],
    caption: T(
      '同一预算 C 下三组拟合的等算力曲线，标记点是各自的最低点。三组的 E 不同，所以曲线上下错开；比较的是最低点的左右位置。',
    ),
  };

  // Step 6: how the optimum moves when the budget grows k-fold.
  const kC = p.growth * C,
    lo6 = Math.min(18, logC - 0.5),
    hi6 = Math.max(26, log10(kC) + 0.5),
    growth = [
      { label: 'N*', points: sample(lo6, hi6, 41, (v) => log10(optimum(fit, 10 ** v).N)) },
      { label: 'D*', points: sample(lo6, hi6, 41, (v) => log10(optimum(fit, 10 ** v).D)) },
      {
        label: T('N（20 token 规则）'),
        points: sample(lo6, hi6, 41, (v) => log10(ruleAllocation(10 ** v).N)),
      },
    ];
  const step6 = frame(
    T('预算放大前后的最优分配'),
    [
      {
        name: T('预算放大前后的最优分配'),
        columns: [T('N*（×10⁹）'), T('D*（×10⁹）'), 'D*/N*'],
        rows: ['C', 'kC'],
        values: [
          [billions(best.N), billions(best.D), best.D / best.N],
          [billions(grown.N), billions(grown.D), grown.D / grown.N],
        ],
      },
    ],
    [
      ['a', best.a],
      ['b', best.b],
      [T('N* 放大倍数'), grown.N / best.N],
      [T('D* 放大倍数'), grown.D / best.D],
      [T('放大前的 D*/N*'), best.D / best.N],
      [T('放大后的 D*/N*'), grown.D / grown.N],
      [T('按 Kaplan 指数 N 放大倍数'), p.growth ** KAPLAN_A],
    ],
  );
  step6.plot = {
    x: { label: 'log₁₀ C', min: lo6, max: hi6 },
    y: {
      label: T('log₁₀ 数量'),
      ...bounds(
        growth.flatMap((c) => c.points.map(([, v]) => v)),
        0.3,
      ),
    },
    curves: growth,
    points: [
      { label: '', x: logC, y: xStar, series: 0 },
      { label: '', x: log10(kC), y: log10(grown.N), series: 0 },
      { label: '', x: logC, y: log10(best.D), series: 1 },
      { label: '', x: log10(kC), y: log10(grown.D), series: 1 },
    ],
    guides: [
      { axis: 'x', value: logC, label: 'C' },
      { axis: 'x', value: log10(kC), label: 'kC' },
    ],
    caption: T(
      '横轴是预算的常用对数。N* 与 D* 两条线的斜率分别是 a 和 b，两线之间的竖直距离就是 log₁₀(D*/N*)：距离不变，比例才不随预算变化。',
    ),
  };

  return {
    frames: [step1, step2, step3, step4, step5, step6],
    signature: [grown.D / grown.N],
    checks: [
      check(
        T('最优点花的算力正好是 C：6N*D*/C = 1'),
        [trainingFlops(best.N, best.D) / C],
        [1],
        1e-12,
      ),
      check(
        T('N* 处沿等算力曲线的斜率为 0（由两项直接求导）'),
        [isoFlopSlope(fit, C, best.N)],
        [0],
        1e-12,
      ),
      check(
        T('2001 点网格扫描的最低点与解析解一致（log₁₀ N）'),
        [gridMinimum(fit, C, xStar - 1, xStar + 1, 2001)],
        [xStar],
        1e-3,
      ),
      check('a + b = 1', [best.a + best.b], [1], 1e-12),
      check(T('当前配置落在同一预算的曲线上'), [isoFlopLoss(fit, C, N)], [terms.loss], 1e-12),
    ],
  };
}

const topic: TopicDefinition = {
  id: 'scaling',
  path: '/scaling-law',
  title: T('Scaling Law：算力怎样分给模型和数据'),
  chapter: T('附录 A'),
  intro: T(
    '训练一次的算力大约是 6ND：参数多一点，数据就得少一点。用 Chinchilla 论文的损失拟合，在同一预算下扫描模型大小，找出损失最低的分配，再换三组拟合系数，看这个“最优”有多稳。',
  ),
  question: T('这一页想弄明白：固定算力时，模型该多大、数据该多少'),
  headline: T('从三项损失到等算力曲线，再到预算放大后的分配'),
  why: {
    question: T('算力有限时，为什么不能只把模型做大？'),
    points: [
      T(
        '原书附录 A 先讲幂律：参数、数据和算力越多，损失越低，而且下降得很规律。可训练一次的算力 $C \\approx 6ND$ 是一笔固定预算：参数 $N$ 和训练 token 数 $D$ 此消彼长，模型做大就只能少看数据。',
      ),
      T(
        '这一页用 Chinchilla 论文的拟合 $L(N, D)$，先拆开损失的三项，再沿同一预算扫描模型大小，找出最低点。最后换三组拟合系数：同样的公式形式，推荐的模型大小可以差几倍。',
      ),
    ],
    book: [T('附录 A.4.4 · Chinchilla Optimal'), APPENDIX_A],
  },
  input: [magnitude(280e9), magnitude(300e9)],
  inputRange: [7, 14],
  inputNames: ['log₁₀ N', 'log₁₀ D'],
  inputCaption: T(
    '输入是一次训练的数量级：log₁₀ N 是参数量，log₁₀ D 是训练 token 数，范围 7 到 14（一千万到一百万亿）；步长 0.25 约为 1.78 倍。预设里的模型配置取自所列论文，图上的损失只是按所选拟合式代入的估算。',
  ),
  randomInput(seed) {
    let n = seed >>> 0;
    return [9, 10].map((low) => {
      n = (Math.imul(n, 1664525) + 1013904223) >>> 0;
      return low + (n % 13) / 4;
    });
  },
  fields: [
    choice('fit', T('损失拟合'), 0, [
      { value: 0, label: T('Hoffmann 2022 · 论文印出值') },
      { value: 1, label: T('Hoffmann 2022 · 未舍入值') },
      { value: 2, label: T('Besiroglu 2024 · 复现重拟合') },
    ]),
    choice(
      'growth',
      T('预算放大 k 倍'),
      10,
      [
        { value: 10, label: '×10' },
        { value: 100, label: '×100' },
        { value: 1000, label: '×1000' },
      ],
      [5],
    ),
  ],
  steps: [
    lesson({
      name: T('三项损失'),
      title: T('损失由哪三部分组成？'),
      formula: String.raw`L(N,D)=E+\frac{A}{N^{\alpha}}+\frac{B}{D^{\beta}}`,
      symbols: [
        ['N', T('参数量')],
        ['D', T('训练 token 数')],
        ['E', T('不可约损失：模型再大、数据再多也降不掉的部分')],
        ['A/N^{\\alpha}', T('模型项：参数有限带来的额外损失')],
        ['B/D^{\\beta}', T('数据项：训练 token 有限带来的额外损失')],
      ],
      explanation: (c) =>
        T(
          '当前配置 N = {#0}、D = {#1}：不可约项 E = {#2}，模型项 {#3}，数据项 {#4}，合计 L = {#5}。D 不变时，模型再大，L 也只能降到 E + 数据项 = {#6}，就是图中较高的那条横线。',
          c.text('N'),
          c.text('D'),
          fmt(c.metric('E'), 4),
          fmt(c.metric(T('模型项')), 4),
          fmt(c.metric(T('数据项')), 4),
          fmt(c.metric('L'), 4),
          fmt(c.metric(T('D 固定时的下限')), 4),
        ),
      prompt: T('D 不变、只把 N 做大，损失最多能降到哪里？为什么降不到 E？'),
      takeaway: T('损失 = 不可约项 + 模型项 + 数据项；只加大一边，另一项就成了下限。'),
      book: [T('附录 A.1.2 · 幂律关系'), APPENDIX_A],
      source: ['Chinchilla · §3.3, Eq. 2', CHINCHILLA],
    }),
    lesson({
      name: T('幂律'),
      title: T('规模放大 10 倍，每一项缩小多少？'),
      formula: String.raw`\log_{10}\frac{A}{N^{\alpha}}=\log_{10}A-\alpha\log_{10}N`,
      symbols: [
        ['\\alpha', T('模型项的指数：双对数图上那条直线的斜率是 −α')],
        ['\\beta', T('数据项的指数')],
        ['10^{-\\alpha}', T('N 放大 10 倍时，模型项乘的系数')],
      ],
      explanation: (c) =>
        T(
          '在双对数坐标里，两项都是直线，斜率分别是 −α = {#0} 和 −β = {#1}。N 放大 10 倍，模型项变为原来的 {#2} 倍；D 放大 10 倍，数据项变为 {#3} 倍。按幂律缩小的是可降低的那部分，损失本身最低只到 E。',
          fmt(-c.metric('α'), 4),
          fmt(-c.metric('β'), 4),
          fmt(c.metric('10^(−α)'), 4),
          fmt(c.metric('10^(−β)'), 4),
        ),
      prompt: T('为什么要先减去 E 再取对数，才能看到直线？'),
      takeaway: T('可降低的损失按幂律缩小：规模每放大 10 倍，就乘同一个系数。'),
      book: [T('附录 A.1.2 · 幂律关系'), APPENDIX_A],
      source: ['Chinchilla · §3.3, Eq. 2', CHINCHILLA],
    }),
    lesson({
      name: T('算力账本'),
      title: T('训练一次要花多少算力？'),
      formula: String.raw`C\approx 6ND`,
      symbols: [
        ['C', T('训练总浮点运算数（FLOPs）')],
        ['6', T('每个参数每个 token：前向约 2 次、反向约 4 次浮点运算')],
        ['D/N', T('每个参数分到的训练 token 数')],
      ],
      explanation: (c) =>
        T(
          '当前配置花费 C = 6ND = {#0} FLOPs，每个参数分到 {#1} 个 token。同样的 C 若按“每参数 20 个 token”分配：C = 6N·20N，N = √(C/120) = {#2}，D = {#3}。C 固定时 N 放大 10 倍，D 就得缩小 10 倍，所以图中斜率为 −1 的直线上每一点花的算力都相同。',
          c.text('C'),
          fmt(c.metric('D/N'), 2),
          c.text(T('20 token 规则的 N')),
          c.text(T('20 token 规则的 D')),
        ),
      prompt: T('6 是怎么来的？C 固定时把 N 加倍，D 要变成多少？'),
      takeaway: T('C ≈ 6ND：预算固定时，参数和数据此消彼长。'),
      book: [T('附录 A.3.2 · 训练计算量公式'), APPENDIX_A],
      source: ['Scaling Laws · §2.1', KAPLAN],
    }),
    lesson({
      name: T('等算力曲线'),
      title: T('同样的算力，模型多大时损失最低？'),
      formula: String.raw`L_C(N)=E+\frac{A}{N^{\alpha}}+B\left(\frac{6N}{C}\right)^{\beta}`,
      symbols: [
        ['L_C(N)', T('预算固定为 C、按 D = C/(6N) 换算后的损失')],
        ['N^*', T('曲线最低点的参数量')],
        ['D^*', T('与 N* 配套的训练 token 数，D* = C/(6N*)')],
      ],
      explanation: (c) =>
        T(
          '沿着同一个 C 扫描 N：模型太小，模型项大；模型太大，分到的 token 太少，数据项大。最低点 N* = {#0}、D* = {#1}，每参数 {#2} 个 token，L* = {#3}。当前配置是 N* 的 {#4} 倍，损失多出 {#5}。曲线底部很平：N 取 2N* 时损失只多 {#6}。',
          c.text('N*'),
          c.text('D*'),
          fmt(c.metric('D*/N*'), 1),
          fmt(c.metric(T('最低损失')), 4),
          fmt(c.metric('N / N*'), 2),
          fmt(c.metric(T('多出的损失')), 4),
          fmt(c.metric(T('取 2N* 时多出的损失')), 4),
        ),
      prompt: T('模型太大为什么反而更差？最低点两侧各是哪一项在主导？'),
      takeaway: T('固定算力下，损失随 N 是一条 U 形曲线，最低点给出最优分配。'),
      book: [T('附录 A.4.4 · Chinchilla Optimal'), APPENDIX_A],
      source: ['Chinchilla · §3.3, Eq. 4', CHINCHILLA],
    }),
    lesson({
      name: T('换拟合'),
      title: T('同一种公式的三组系数，推荐的模型一样大吗？'),
      formula: String.raw`N^*=G\left(\frac{C}{6}\right)^{a},\quad a=\frac{\beta}{\alpha+\beta},\quad G=\left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha+\beta}}`,
      symbols: [
        ['a', T('N* 随预算增长的指数')],
        ['G', T('由四个拟合系数算出的常数')],
        ['C', T('训练预算（FLOPs）')],
      ],
      explanation: (c) =>
        T(
          '同一个预算下，论文印出的两位小数给出每参数 {#0} 个 token，未舍入的原值给出 {#1} 个，Besiroglu 等人的复现重拟合给出 {#2} 个；最大与最小的 N* 相差 {#3} 倍。曲线底部都很平，按所选拟合计算，几种推荐的损失相差不大，但“该造多大的模型”差别很大。复现研究指出原论文这组拟合与其另外两种方法不一致。',
          fmt(c.metric(T('D*/N*：论文印出值')), 1),
          fmt(c.metric(T('D*/N*：未舍入值')), 1),
          fmt(c.metric(T('D*/N*：复现重拟合')), 1),
          fmt(c.metric(T('最大与最小 N* 之比')), 2),
        ),
      prompt: T('为什么只改小数点后两位，推荐的模型大小就变了这么多？'),
      takeaway: T('最优分配对拟合指数很敏感：这是经验拟合，不是物理定律。'),
      book: [T('附录 A.4.4 · Chinchilla Optimal'), APPENDIX_A],
      source: ['Besiroglu et al. 2024 · §3', REPLICATION],
    }),
    lesson({
      name: T('预算放大'),
      title: T('预算放大 k 倍，模型和数据各该放大多少？'),
      formula: String.raw`\frac{N^*(kC)}{N^*(C)}=k^{a},\qquad \frac{D^*(kC)}{D^*(C)}=k^{b},\qquad a+b=1`,
      symbols: [
        ['k', T('预算放大倍数')],
        ['a', T('N* 的增长指数，a = β/(α+β)')],
        ['b', T('D* 的增长指数，b = α/(α+β)')],
      ],
      explanation: (c) =>
        T(
          '按所选拟合，a = {#0}、b = {#1}。预算放大 k 倍，N* 放大 {#2} 倍，D* 放大 {#3} 倍，每参数 token 数从 {#4} 变为 {#5}。只有 a = b = 0.5 时这个比例才不随预算变化；Chinchilla 论文的前两种方法估计 a ≈ b ≈ 0.5，这才有了“每参数约 20 个 token”的说法。作为对照，Kaplan 等人 2020 年的指数 0.73 会让 N 放大 {#6} 倍，新增预算大多给了参数。',
          fmt(c.metric('a'), 4),
          fmt(c.metric('b'), 4),
          fmt(c.metric(T('N* 放大倍数')), 2),
          fmt(c.metric(T('D* 放大倍数')), 2),
          fmt(c.metric(T('放大前的 D*/N*')), 1),
          fmt(c.metric(T('放大后的 D*/N*')), 1),
          fmt(c.metric(T('按 Kaplan 指数 N 放大倍数')), 2),
        ),
      prompt: T(
        '如果 a = b，预算放大后每参数 token 数会怎样？Kaplan 与 Chinchilla 的建议差在哪里？',
      ),
      takeaway: T('最优 N 与 D 随预算按幂律增长；比例是否恒定，取决于 a 是否等于 b。'),
      book: [T('附录 A.5.1 · 资源规划'), APPENDIX_A],
      source: ['Chinchilla · §3.4, Table 2', CHINCHILLA],
    }),
  ],
  compute,
  examples: [
    { name: T('Gopher：280B 参数、300B token'), input: [magnitude(280e9), magnitude(300e9)] },
    {
      name: T('Chinchilla：70B、1.4T'),
      input: [magnitude(70e9), magnitude(1.4e12)],
      book: true,
    },
    { name: T('GPT-3：175B、300B'), input: [magnitude(175e9), magnitude(300e9)], book: true },
    { name: T('LLaMA-7B：7B、1T'), input: [magnitude(7e9), magnitude(1e12)], book: true },
    {
      name: T('复现拟合下的 Chinchilla'),
      input: [magnitude(70e9), magnitude(1.4e12)],
      parameters: { fit: 2 },
    },
  ],
  prediction: {
    key: 'growth',
    target: 1000,
    question: T(
      '把预算放大倍数从 ×10 改成 ×1000，按当前拟合，放大后的最优每参数 token 数 D*/N* 会变吗？',
    ),
    label: T('放大后的 D*/N*'),
  },
  sources: [
    { title: T('原书附录 A · Scaling Law 与计算量估算'), url: APPENDIX_A },
    {
      title: 'Hoffmann et al. 2022 · Training Compute-Optimal Large Language Models',
      url: CHINCHILLA,
    },
    {
      title: 'Besiroglu et al. 2024 · Chinchilla Scaling: A replication attempt (v2)',
      url: REPLICATION,
    },
    { title: 'Kaplan et al. 2020 · Scaling Laws for Neural Language Models', url: KAPLAN },
    { title: 'Touvron et al. 2023 · LLaMA', url: LLAMA },
  ],
  limits: [
    T(
      '拟合来自 DeepMind 在同一数据集上训练的 400 多个模型（7000 万到 160 多亿参数、50 亿到 5000 亿 token，见论文摘要）。损失数值只对那份数据和 tokenizer 有意义；预设中的 GPT-3、LLaMA 用的是其他数据，图上的损失只是代入同一拟合式的估算，不是这些模型的实测。超出拟合范围的预算是外推。',
    ),
    T(
      'C ≈ 6ND 忽略了注意力的 s² 项与 Embedding 等差别（逐项计数见“参数量与计算量”）。这里的“最优”只针对训练算力，不含推理成本：LLaMA 论文明确选择用更多 token 训练较小的模型，因为推理更便宜。',
    ),
    T(
      '三组系数：Hoffmann 等人 2022 论文印出的两位小数；同一拟合的未舍入值，按 Besiroglu 等人 2024（v2）表 1，取自原论文 TeX 源码中的注释；以及 Besiroglu 等人 2024（v2）式 3 的复现重拟合。页面只用点估计，不展示置信区间。',
    ),
  ],
  bookNotes: [
    T(
      '原书 A.4.4 写“训练 token 数应该是参数量的 20 倍”。约 20 来自 Chinchilla 论文表 3（方法 1）的预测，例如 1B 参数对应 20.2B token、10B 对应 205.1B token；同一篇论文的方法 3 拟合给出的比例随预算变化。本页把 20 当作经验起点，不当作定律。',
    ),
    T(
      '原书 A.1.2 的 $L(N)=(N_c/N)^{\\alpha_N}$、$\\alpha_N \\approx 0.076$ 来自 Kaplan 等人 2020：整条损失是幂律、没有不可约项，N 不含 Embedding 参数。本页用 Chinchilla 的 $E + A/N^{\\alpha} + B/D^{\\beta}$，两组指数不能直接比较。',
    ),
    T(
      '原书 A.5.2 的 $L(C) \\approx 1.69 \\times C^{-0.048}$ 没有给出单位与出处，本页不使用；页面上的损失全部来自所选拟合的 $L(N, D)$。',
    ),
  ],
  verifiedDate: '2026-12-06',
};
export default topic;
