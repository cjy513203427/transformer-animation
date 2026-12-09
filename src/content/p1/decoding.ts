import { decodingSymbols } from '../notation/decoding';
import { formatNumber as fmt } from '../../math/attention';
import { sampling } from '../../math/p1/sampling';
import { BOOK } from '../book';
import { choice, field, lesson, vec, type TopicDefinition } from './types';
import { T } from '../../i18n';
export default {
  id: 'decoding',
  path: '/decoding',
  title: T('解码：从分数到下一个 token'),
  chapter: T('第 16 章、附录 B'),
  intro: T(
    '这里的词表只有 a、b、c 三个候选。调一调温度、Top-K 和 Top-P，看概率怎样被拉平、被截掉、再重新分配；用固定的随机种子重放一次抽样；比较贪心和束搜索在两步之内会不会选出不同的结果；最后看重复惩罚和长度归一化怎样改写分数。',
  ),
  question: T('这一页想弄明白：同一个概率分布，怎样选出下一个 token'),
  headline: T('概率有了，到底选哪个词？总挑最大的，还是按概率抽？'),
  why: {
    question: T('模型给出了分数，怎样选出下一个 token？'),
    points: [
      T(
        '模型每一步输出一个 logits 向量，长度等于词表大小。第一步是确定的：用 Softmax 把 logits 变成概率。第二步有很多选法：总选最大的、按概率抽、只在前几名里抽……这就是解码策略。',
      ),
      T(
        '不同策略在“稳定”和“多样”之间取舍。本页用 a、b、c 三个候选手算；默认数字是附录 B.4.2 的 logits [2.0, 1.0, 0.5]，温度为 1 时概率约为 [0.63, 0.23, 0.14]，可与书中表格对照。',
      ),
    ],
    book: [T('附录 B.1 · 为什么需要解码策略'), BOOK.appB],
  },
  input: [2, 1, 0.5],
  inputNames: [T('a 的 logit'), T('b 的 logit'), T('c 的 logit')],
  fields: [
    field('temperature', T('温度 τ'), 1, 0.25, 4, 0.25),
    choice(
      'k',
      'Top-K',
      3,
      [
        { value: 1, label: '1' },
        { value: 2, label: '2' },
        { value: 3, label: T('全部3') },
      ],
      [2, 3, 4, 5],
    ),
    field('topP', 'Top-P', 1, 0.1, 1, 0.05, [3, 4, 5]),
    field('penalty', T('重复惩罚 θ'), 1.2, 1, 2, 0.1, [6]),
    field('presence', T('存在惩罚 α_p'), 0, 0, 2, 0.1, [6]),
    field('frequency', T('频率惩罚 α_f'), 0, 0, 2, 0.1, [6]),
    field('alpha', T('长度归一化 α'), 0.6, 0, 2, 0.1, [7]),
  ],
  steps: [
    lesson({
      name: T('分数分布'),
      title: T('先把 logits 变成概率'),
      symbols: decodingSymbols[0],
      formula: String.raw`p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}`,
      explanation: (c) =>
        T(
          '三个候选 a、b、c 的 logits 是 {#0}，Softmax 后的概率为 {#1}，和为 1。a、b、c 是玩具词表，没有语义，也没有调用语言模型。解码只决定怎样从这个分布里选，不会改变模型权重。',
          vec(c.input),
          vec(c.values('Softmax(logits)')),
        ),
      prompt: T('概率最高的 token 一定会被选中吗？'),
      takeaway: T('概率分布是解码策略的输入；策略决定怎样从中选。'),
      book: [T('附录 B.1.1 · 从 Logits 到 Token'), BOOK.appB],
    }),
    lesson({
      name: T('温度'),
      title: T('温度：先除以 τ，分布变尖或变平'),
      symbols: decodingSymbols[1],
      formula: String.raw`p_i(\tau)=softmax(z/\tau)_i,\quad\tau>0`,
      explanation: (c) =>
        T(
          '当前 τ = {#0}，温度分布为 {#1}。τ < 1 时高分更占优，分布变尖；τ > 1 时更平均。书中 [2.0, 1.0, 0.5] 这组 logits 在 τ = 0.5 时约为 [0.84, 0.11, 0.04]，τ = 2 时约为 [0.48, 0.29, 0.23]。所有分数相同时，温度改变不了均匀分布。',
          fmt(c.metric(T('温度 τ'))),
          vec(c.values(T('温度分布'))),
        ),
      prompt: T('给所有 logits 加同一个常数，温度后的概率会变吗？'),
      takeaway: T('温度控制分布的集中程度，不是质量开关。'),
      book: [T('附录 B.4.2 · Temperature 的效果'), BOOK.appB],
    }),
    lesson({
      name: 'Top-K',
      title: T('Top-K：只留前 K 名，再重新分配概率'),
      symbols: decodingSymbols[2],
      formula: String.raw`A=TopK(p,K),\quad p'_i=\frac{p_i\mathbf1[i\in A]}{\sum_{j\in A}p_j}`,
      explanation: (c) =>
        T(
          '按概率从大到小保留 K = {#0} 个（当前保留 {#1}），删掉其余项后，把留下的概率除以它们的和，让总和回到 1。附录 B.5.2 的例子：保留 [0.4, 0.3, 0.15] 后变成 [0.47, 0.35, 0.18]。并列时本例按 token 编号取，恰好留下 K 个。',
          fmt(c.config.k),
          c.text(T('保留 ID')),
        ),
      prompt: T('过滤后为什么不能直接用原来的概率采样？'),
      takeaway: T('先选集合，再重新归一化，是两个步骤。'),
      book: [T('附录 B.5 · Top-K Sampling'), BOOK.appB],
    }),
    lesson({
      name: 'Top-P',
      title: T('Top-P：累计概率跨过阈值的那一项也要留下'),
      symbols: decodingSymbols[3],
      formula: String.raw`m=\min\{k:\sum_{i=1}^k p_{(i)}\ge P\}`,
      explanation: (c) =>
        T(
          '在 Top-K 之后的分布上，按概率从大到小累加，直到累计值第一次 ≥ P = {#0}；跨过阈值的那一项也保留。当前保留 {#1}，累计 {#2}。附录 B.6.2：[0.4, 0.3, 0.15, 0.08, …] 在 P = 0.9 时保留前 4 个，因为累计到第 4 个才是 0.93。',
          fmt(c.metric(T('阈值 P'))),
          c.text(T('保留 ID')),
          fmt(c.metric(T('截止累计质量'))),
        ),
      prompt: T('阈值 0.6，第一项 0.5，第二项 0.3，应该保留几项？'),
      takeaway: T('跨过阈值的 token 必须保留，然后重新归一化。'),
      book: [T('附录 B.6 · Top-P（Nucleus）Sampling'), BOOK.appB],
    }),
    lesson({
      name: T('种子采样'),
      title: T('抽一次：随机数落在哪一段，就选谁'),
      symbols: decodingSymbols[4],
      formula: String.raw`u\sim U[0,1),\quad i=\min\{k:\sum_{j\le k}p'_j>u\}`,
      explanation: (c) =>
        T(
          '把筛选后的概率按 a、b、c 的顺序排成首尾相接的区间，用固定种子生成 u = {#0}，它落在哪个区间就选哪个：这次选中 {#1}。同样的分布、策略和种子可以完全重放；一次抽样不能说明长期频率。',
          fmt(c.metric('u ∈ [0,1)'), 4),
          c.text(T('本次 token')),
        ),
      prompt: T('相同输入、参数与种子，为什么可以重放？'),
      takeaway: T('可复现需要同时记下分布、策略和随机种子。'),
      book: [T('附录 B.3 · Random Sampling'), BOOK.appB],
    }),
    lesson({
      name: T('短序列搜索'),
      title: T('多看一步：贪心与束搜索可能选出不同的序列'),
      symbols: decodingSymbols[5],
      formula: String.raw`\log p(y_1,y_2)=\log p(y_1)+\log p(y_2\mid y_1)`,
      explanation: (c) => {
        const greedy = c.text('Greedy'),
          best = c.text(T('穷举最优'));
        return T(
          '把两步的概率相乘，比较整条路径。贪心每步都取最大：{#0}；Beam-2 每步保留两条最好的前缀：{#1}；穷举 9 条路径的最优是 {#2}。{#3}最后先预测：收紧 Top-P，筛选后的分布会不会变？',
          greedy,
          c.text('Beam-2'),
          best,
          greedy.startsWith(best + ' ')
            ? T('这组数里贪心恰好也是最优；调高温度或换预设再看。')
            : T('贪心第一步取了最大，整条路径却不是最优。'),
        );
      },
      prompt: T('为什么第一步概率最大的前缀，整条路径不一定最大？'),
      takeaway: T('束宽限制了搜索范围，不能普遍保证找到全局最优。'),
      book: [T('附录 B.7 · Beam Search'), BOOK.appB],
    }),
    lesson({
      name: T('重复惩罚'),
      title: T('重复惩罚：出现过的 token，分数要往下压'),
      symbols: decodingSymbols[6],
      formula: String.raw`z_i'=\begin{cases}z_i/\theta,&c_i>0,\ z_i>0\\ z_i\,\theta,&c_i>0,\ z_i\le0\\ z_i,&c_i=0\end{cases}\qquad z_i''=z_i'-\alpha_f c_i-\alpha_p\mathbf1[c_i>0]`,
      explanation: (c) =>
        T(
          '已生成的文本是 a a b：a 出现 2 次，b 1 次，c 没出现。重复惩罚只看出现过没有：θ = {#0} 时，正的 logit 除以 θ，负的乘以 θ，两种情况都变小。存在惩罚给出现过的 token 统一减 α_p = {#1}；频率惩罚按次数减 α_f × c，α_f = {#2}，a 出现两次，减得最多。合起来，a 的概率从 {#3} 变为 {#4}。CTRL 论文的公式写成一律除以 θ：分数为负时这样做反而把它往 0 抬高，此时 a 的概率是 {#5}。',
          fmt(c.metric(T('重复惩罚 θ'))),
          fmt(c.metric(T('存在惩罚'))),
          fmt(c.metric(T('频率惩罚'))),
          fmt(c.metric(T('a 的概率：惩罚前')), 4),
          fmt(c.metric(T('a 的概率：惩罚后')), 4),
          fmt(c.metric(T('一律除以 θ 时 a 的概率')), 4),
        ),
      prompt: T('被重复的 token 分数为负时，把它除以 1.2，它会更容易还是更难再出现？'),
      takeaway: T(
        '重复惩罚要让出现过的 token 分数变低：正数除以 θ，负数乘以 θ；频率惩罚还按次数加重。',
      ),
      book: [T('附录 B.9 · 重复惩罚'), BOOK.appB],
      source: ['CTRL · §4.1', 'https://arxiv.org/abs/1909.05858'],
    }),
    lesson({
      name: T('长度归一化'),
      title: T('长度归一化：别让短句子总是占便宜'),
      symbols: decodingSymbols[7],
      formula: String.raw`s(Y)=\frac{\log P(Y)}{|Y|^{\alpha}},\qquad \operatorname{lp}(Y)=\left(\frac{5+|Y|}{6}\right)^{\alpha}`,
      explanation: (c) =>
        T(
          '三个候选都已生成到结束符 EOS，长度（含 EOS）为 2、3、4。不归一化时 {#0} 得分最高{#5}除以 |Y|^α 之后，α = {#1} 时赢家是 {#2}；{#3}log P 是负数，α 越大，长候选的分母越大，负分被压得越接近 0，所以 α 越大越偏向长序列。GNMT 的 lp(Y) = ((5 + |Y|)/6)^α 增长更慢，同样的 α 下赢家是 {#4}。',
          c.text(T('不归一化的赢家')),
          fmt(c.metric(T('长度归一化 α'))),
          c.text(T('按 |Y|^α 的赢家')),
          c.text(T('赢家改变的 α')) === '—'
            ? T('在 0 到 2 之间赢家不变。')
            : T('α 到 {#0} 时赢家改变。', fmt(c.metric(T('赢家改变的 α')), 3)),
          c.text(T('按 GNMT lp 的赢家')),
          c.text(T('不归一化的赢家')) === 'a EOS'
            ? T('：每多一个 token 就多乘一个小于 1 的概率，log P 只会更负，短的天然占便宜。')
            : T('：这组 logits 里第一个 token 选 a 的概率太低，最短的候选本身就不占优。'),
        ),
      prompt: T('log P 是负数，α 变大时，长句子和短句子谁更占便宜？'),
      takeaway: T('长度归一化抵消“越长越亏”：α 越大越偏向长序列，α = 0 就是不归一化。'),
      book: [T('附录 B.7.4 · 长度归一化'), BOOK.appB],
      source: ['GNMT · §7, Eq. 14', 'https://arxiv.org/abs/1609.08144'],
    }),
  ],
  examples: [
    { name: T('书中 B.4.2：[2, 1, 0.5]'), input: [2, 1, 0.5], book: true },
    { name: '0.5 / 0.3 / 0.2', input: [Math.log(0.5), Math.log(0.3), Math.log(0.2)] },
    { name: T('全部同分'), input: [0, 0, 0] },
    { name: T('重复的 a 分数为负'), input: [-1, 1, 0.5] },
  ],
  compute: sampling,
  prediction: {
    key: 'topP',
    target: 0.6,
    question: T('只收紧 Top-P，当前筛选分布会保持不变吗？'),
    label: T('筛选后概率'),
  },
  sources: [
    { title: T('原书附录 B · 解码策略详解'), url: BOOK.appB },
    { title: T('原书第 16 章 · 训练与推理的异同'), url: BOOK.ch16 },
    { title: T('Nucleus Sampling 原论文'), url: 'https://arxiv.org/abs/1904.09751' },
    {
      title: T('Transformers 解码实现'),
      url: 'https://github.com/huggingface/transformers/blob/main/src/transformers/generation/logits_process.py',
    },
    {
      title: T('官方生成策略'),
      url: 'https://huggingface.co/docs/transformers/main/en/generation_strategies',
    },
  ],
  limits: [
    T('明确采用先温度、再 Top-K、再 Top-P 的顺序；库与模型可能提供其他组合。'),
    T(
      '束搜索一步固定长度 2、没有 EOS；长度归一化一步只比较三个已完成的候选，不做完整的束搜索。条件概率表固定，第一个 token 的概率来自当前分布。',
    ),
    T(
      '重复、存在与频率惩罚作用在一段固定的已生成文本 a a b 上，单独演示，前几步的分布没有施加惩罚。Transformers 的重复惩罚默认把 prompt 也算作已出现。',
    ),
    T('本例恰好 K 个的同分规则与部分库的阈值规则可能不同。'),
  ],
  bookNotes: [
    T('附录 B.6.1 的代码以“累计概率 ≥ p 的第一个位置”为截止并保留该位置，与本页规则一致。'),
    T(
      '附录 B 的 Top-K、Top-P 例子有 6 个候选；本页词表只有 3 个，说明里引用书中数字，交互用 3 个候选核对同一规则。',
    ),
    T(
      '附录 B.9 的代码对正 logit 除以 θ、对负 logit 乘以 θ，与 Transformers 的 RepetitionPenaltyLogitsProcessor 一致；CTRL 论文的公式写成一律除以 θ，本页两种都算出来对照。英文版 B.9.2 说 θ = 1.2 约减少 17% 的概率，没有出处：减少多少取决于其余 token 的分数。',
    ),
    T(
      '英文版 B.7.3 写“α 越大，对长度的惩罚越重”。log P 是负数，除以更大的 |Y|^α 会让长序列的分数更接近 0，所以 α 越大越偏向长序列，本页按实际计算说明。GNMT 论文式 14 用的是 ((5 + |Y|)/6)^α，实验取 α = 0.2；书中的 |Y|^α 是论文提到的更早做法，本页两种都算。重复惩罚与长度归一化两步于 2026-12-08 对照附录 B 中英文版、CTRL、GNMT 与 Transformers 源码核对。',
    ),
  ],
} satisfies TopicDefinition;
