import type { FormulaSymbol } from './notation/shared';
import { syncSymbols } from './notation/collective';
import type { WhyContent } from '../components/WhyIntro';
import { chapterUrl } from './book';
import { T } from '../i18n';

const CH02 = chapterUrl('第02章-大模型的本质-就是两个文件/');
const CH19 = chapterUrl('第19章-手写Train.py-训练循环/');
const CH30 = chapterUrl('第30章-Mixture-of-Experts-稀疏激活的秘密/');
const NCCL_COLLECTIVES =
  'https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html';
const NCCL_OVERVIEW = 'https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html';
const NCCL_TESTS = 'https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md';
const DDP_PAPER = 'https://arxiv.org/abs/2006.15704';
const DDP_DOCS =
  'https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html';

/** Online source check; the model, timing ledger and explanations are our teaching example. */
export const syncVerifiedDate = '2026-12-12';

export const syncSteps: {
  name: string;
  title: string;
  explanation: string;
  takeaway: string;
  prompt: string;
  formula: string;
  symbols: FormulaSymbol[];
  source: [string, string];
  /** The book section that explains this step. */
  book: [string, string];
}[] = [
  {
    name: T('各算各的梯度'),
    title: T('每张卡只看自己那段数据'),
    explanation: T(
      '全局批次有 8 个 token，按顺序平均切给 N 张卡。模型只有一个向量：8 个 logits $w$，经 Softmax 给出下一个 token 的概率（不看上下文的一元模型），损失是平均交叉熵。各卡的 $w$ 相同、数据不同，所以本地梯度 $g_i=p-c_i/m$ 各不相同。若各卡直接用自己的梯度更新，参数第一步就分开了。分片等大时，N 份梯度的平均正好等于整批数据的梯度，这就是梯度同步要算的量。',
    ),
    takeaway: T('同一份参数、不同的数据：同步后的平均梯度等于整批梯度，各卡才能做同一次更新。'),
    prompt: T(
      '四张卡的梯度为什么不同？不同步就更新，下一步各卡的 logits 还相同吗？平均梯度为什么等于整批梯度？',
    ),
    symbols: syncSymbols[0],
    formula: String.raw`g_i=\nabla_w\mathcal L(w;B_i)=p-\frac{c_i}{m},\qquad \bar g=\frac1N\sum_{i=0}^{N-1}g_i=\nabla_w\mathcal L(w;B)`,
    source: [T('Li et al., 2020 · PyTorch DDP §2.2 数据并行、§3.2.1'), DDP_PAPER],
    book: [T('第 19.1.3 节 · 训练循环的四步'), CH19],
  },
  {
    name: T('汇到一张卡'),
    title: T('最直接的办法：全交给 0 号卡'),
    explanation: T(
      '先试最直接的做法：其余 N − 1 张卡把整份梯度发给 0 号卡，0 号卡相加后再把总和发回各卡。NCCL 文档也写明，Reduce 之后接 Broadcast 等价于 AllReduce。用“下一阶段”分两段看：先汇集，再广播。结果是对的，但 0 号卡要接收、发送各 (N − 1)P 个数，其余卡各只收发 P 个。卡越多，0 号卡的链路越拥挤，别的卡都在等它。',
    ),
    takeaway: T('集中式求和结果正确，但流量压在根卡上：根卡的收发量随卡数线性增长。'),
    prompt: T('N = 8 时，0 号卡要接收多少个数？其他卡呢？瓶颈在哪里？'),
    symbols: syncSymbols[1],
    formula: String.raw`G=\sum_{i=0}^{N-1}g_i\ \text{at}\ \mathrm{GPU}_0,\quad G\to\mathrm{GPU}_1,\dots,\mathrm{GPU}_{N-1},\qquad V_{\mathrm{root}}=(N-1)P,\quad V_{\mathrm{other}}=P`,
    source: [
      T('NCCL 文档 · Collective Operations（Reduce、Broadcast、AllReduce）'),
      NCCL_COLLECTIVES,
    ],
    book: [T('第 30.5.3 节 · 通信开销：数据并行的 AllReduce'), CH30],
  },
  {
    name: T('环形相加'),
    title: T('切成 N 块，沿环接力相加'),
    explanation: T(
      '环形 AllReduce 把每张卡的梯度切成 N 块，所有卡排成一个环，每轮每张卡同时向下一张卡发一块。前 N − 1 轮叫 Reduce-Scatter：收到的块加到自己的同号块上，下一轮再往下传。第一轮环上位置 k 发第 k 块，之后每轮往前错一块。N − 1 轮后，位置 k 正好持有第 (k + 1) mod N 块的完整总和：N 块总和分散在 N 张卡上。图下方格子里的数字表示这一块已经加进了几张卡的梯度。',
    ),
    takeaway: T('Reduce-Scatter 之后，每张卡各持有一块完整总和，其余块还只是部分和。'),
    prompt: T('N = 4 时，第 1 轮 0 号位置发哪一块？3 轮之后，谁持有第 0 块的完整总和？'),
    symbols: syncSymbols[2],
    formula: String.raw`r=0,\dots,N-2:\quad \mathrm{pos}_k\xrightarrow{\ (k-r)\bmod N\ }\mathrm{pos}_{k+1},\quad x\leftarrow x+\text{recv};\qquad \mathrm{pos}_k\ \text{holds}\ G^{[(k+1)\bmod N]}=\sum_i g_i^{[(k+1)\bmod N]}`,
    source: [T('NCCL 文档 · ReduceScatter 与 AllGather'), NCCL_COLLECTIVES],
    book: [T('第 30.5.3 节 · 通信开销：数据并行的 AllReduce'), CH30],
  },
  {
    name: T('环形分发'),
    title: T('再转 N − 1 轮，每张卡拿到全部总和'),
    explanation: T(
      '后 N − 1 轮叫 All-Gather：每张卡把已经完整的总和块往下传，接收方直接覆盖，不再相加。2(N − 1) 轮之后，每张卡都有完整的总和 G，除以 N 得到平均梯度，各卡用它做同一次更新。每轮每张卡只收发 P/N 个数，全程各 2(N − 1)P/N 个，始终少于 2P；集中式的根卡要收发 (N − 1)P 个。',
    ),
    takeaway: T('环形 AllReduce 让每张卡收发同样多的数据：2(N − 1)P/N，始终少于 2P。'),
    prompt: T('All-Gather 为什么是覆盖而不是相加？N 从 4 变成 8，每张卡的收发量怎样变？根卡呢？'),
    symbols: syncSymbols[3],
    formula: String.raw`r=0,\dots,N-2:\quad \mathrm{pos}_k\xrightarrow{\ (k+1-r)\bmod N\ }\mathrm{pos}_{k+1},\quad x\leftarrow\text{recv};\qquad V_{\mathrm{ring}}=2(N-1)\frac PN,\quad \bar g=\frac GN,\quad w'=w-\eta\,\bar g`,
    source: [T('nccl-tests · AllReduce 的 2(n − 1)/n 带宽系数'), NCCL_TESTS],
    book: [T('第 19.7.2 节 · 每一步详解'), CH19],
  },
  {
    name: T('拓扑'),
    title: T('一轮要等最慢的那条链路'),
    explanation: T(
      '环的每一轮，所有卡同时发送；下一轮要用这一轮收到的块，所以一轮的时长由最慢的边决定。本页的计时假设：机内链路传一整份梯度用 1 u，一轮每条边只传 1/N 份，用 1/N u；两台机器之间只有一条网络链路，慢 s 倍，同一方向同时跨机的传输平分它。顺序环只跨机两次，去、回各一次；交错环每条边都跨机，每个方向挤着 N/2 份。换拓扑不改变求和结果，只改变时间，所以通信库要知道哪些卡离得近、哪条链路宽。',
    ),
    takeaway: T('环形算法的流量与拓扑无关，耗时却取决于最慢的边；排环时要让跨机的边尽量少。'),
    prompt: T(
      '交错环里哪些边跨机？s = 4、N = 4 时，顺序环与交错环的一轮各要多久？只有一台机器时呢？',
    ),
    symbols: syncSymbols[4],
    formula: String.raw`t_{\mathrm{round}}=\max_e t_e,\quad t_e=\begin{cases}1/N & \text{intra-node}\\ k_e\,s/N & \text{cross-node}\end{cases},\qquad T_{\mathrm{AR}}=2(N-1)\,t_{\mathrm{round}}`,
    source: [T('NCCL 文档 · 拓扑感知的通信库'), NCCL_OVERVIEW],
    book: [T('第 30.5.3 节 · 优化方案：减少跨机器通信'), CH30],
  },
  {
    name: T('计算与通信重叠'),
    title: T('梯度一算好就开始同步'),
    explanation: T(
      '一步训练先逐层前向，再从最后一层往回反向；本页假设一层反向耗时是前向的 2 倍，每层梯度各做一次 AllReduce，耗时取自上一步的拓扑。不重叠时，通信要等整个反向结束，这段时间所有卡都在空等。重叠时，某层梯度一算好就开始同步（PyTorch DDP 按桶这样做），通信藏到其余层的反向计算后面。但最后算好的是第 0 层的梯度，之后已没有计算可以遮挡，至少这一次同步会露在外面。',
    ),
    takeaway: T('重叠不减少通信量，只把通信藏到计算后面；藏不住的部分仍是空等。'),
    prompt: T('为什么最后一个梯度的同步一定藏不住？计算变快（f 变小）时，重叠还能藏住多少？'),
    symbols: syncSymbols[5],
    formula: String.raw`T_{\mathrm{off}}=3Lf+Lc,\qquad T_{\mathrm{on}}=\max(3Lf+c,\ Lf+2f+Lc),\qquad U=\frac{3Lf}{T}`,
    source: [T('Li et al., 2020 · PyTorch DDP §3.2.3 计算与通信重叠'), DDP_PAPER],
    book: [T('第 30.5.3 节 · 优化方案：计算-通信重叠'), CH30],
  },
];

export const syncWhy: WhyContent = {
  question: T('为什么多卡训练要同步梯度？'),
  points: [
    T(
      '原书 2.4.2 用 LLaMA-2-70B 说明训练规模：约 6000 张 A100 训练 12 天。一张卡算不完，最常见的分工是数据并行：每张卡保存同一份参数，各自处理批次中的一段数据。',
    ),
    T(
      '各卡算出的梯度不同，更新前必须求平均（AllReduce），否则各卡的参数从第一步起就不再相同。原书 30.5.3 把数据并行的通信概括为“AllReduce 梯度，复杂度 O(参数量)”：每一步都要做，数据量与参数量成正比。通信一慢，昂贵的卡就只能原地等待。',
    ),
    T(
      '本页用 4 张卡、8 个 token 的最小语言模型，逐轮拆开梯度同步：汇到一张卡与环形 AllReduce 的流量有何不同，拓扑怎样决定一轮要等多久，计算与通信重叠又能藏住多少时间。',
    ),
  ],
  book: [T('第 2.4.2 节 · 算力需求'), CH02],
};

/** Where the page deliberately differs from the book's wording, with the reason. */
export const syncBookNotes = [
  T(
    '原书 2.4.2 写 LLaMA-2-70B 用 6000 张 A100 训练 12 天；英文版说明这是由 Meta 报告的约 172 万 A100 GPU 小时折算的等效说法。中文版括号里的总计算量 10²¹ 偏小，按 6ND 估算约为 8.4 × 10²³ 次浮点运算，英文版已改正。',
  ),
  T(
    '原书 30.5.3 只写“数据并行：AllReduce 梯度，复杂度 O(参数量)”，没有展开算法；本页补上集中式与环形两种 AllReduce 的逐轮过程。英文版 30.5.3 只讨论 MoE 的 All-to-All。',
  ),
  T(
    '原书第 19 章的训练循环是单卡写法：backward 之后直接 optimizer.step()。数据并行在两者之间插入梯度同步；PyTorch DDP 在 backward 期间自动完成，训练循环的写法基本不变。',
  ),
];

export const syncSources = [
  { title: T('原书第 2 章 · 算力需求（训练规模）'), url: CH02 },
  { title: T('原书第 19 章 · 训练循环'), url: CH19 },
  { title: T('原书第 30 章 · 通信开销与优化方案'), url: CH30 },
  { title: T('NVIDIA NCCL 用户指南 · Collective Operations'), url: NCCL_COLLECTIVES },
  { title: T('NVIDIA NCCL 用户指南 · Overview（拓扑感知的通信原语）'), url: NCCL_OVERVIEW },
  { title: T('NVIDIA nccl-tests · PERFORMANCE.md（总线带宽口径）'), url: NCCL_TESTS },
  {
    title: T('Li et al., 2020 · PyTorch Distributed（VLDB 2020），§2.2–2.3、§3.2'),
    url: DDP_PAPER,
  },
  { title: T('PyTorch 文档 · DistributedDataParallel（bucket_cap_mb）'), url: DDP_DOCS },
];

export const syncMyths = [
  T(
    '本页的模型只有 8 个 logits（不看上下文的一元语言模型），P = 8、L = 4 都是教学设定；真实模型的梯度有数十亿个元素，每一步同步的仍是与参数等长的梯度。',
  ),
  T('平均梯度等于整批梯度，前提是各卡分片一样大、损失按 token 平均；分片不等时要按 token 数加权。'),
  T(
    '时间单位 u 是教学假设：机内链路传一整份梯度用 1 u，跨机链路慢 s 倍，同向跨机的传输平分带宽；不计启动延迟、拥塞和计算对通信的干扰。它不是任何硬件的实测，不能用来推算真实的加速比。',
  ),
  T(
    '环形 AllReduce 每卡流量接近 2P，但轮数 2(N − 1) 随卡数增长；实际每轮还有固定的启动延迟，卡很多时这一项不可忽略，本页没有计入。',
  ),
  T(
    '真实的通信库会按拓扑选择不同的算法、同时使用多条链路；本页只演示一个环和集中式对照，不代表 NCCL 的实际调度。',
  ),
  T(
    '环形与集中式的结果在数学上相同；浮点加法顺序不同，最后几位可能不同，本页按 1e-12 容差核对。环形各卡的结果逐位相同，因为每一块的总和只在一张卡上算一次，再原样复制。',
  ),
  T('数据并行不省显存：每张卡都保存一整份参数和梯度。切分这些状态是另一类方法，本页不涉及。'),
  T('重叠不减少通信量，也不保证藏住全部通信：计算越短、通信越慢，露在外面的空等越多。'),
  T(
    '一层反向按前向的 2 倍计（常见的估算口径），优化器时间忽略。PyTorch DDP 默认按约 25 MiB 把梯度分桶，本页简化为每层一个桶。',
  ),
];
