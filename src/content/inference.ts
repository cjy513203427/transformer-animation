import type { FormulaSymbol } from './notation/shared';
import { inferenceSymbols } from './notation/inference';
import { chapterUrl } from './book';
import { T } from '../i18n';

const CH16 = '第16章-训练与推理的异同-为什么推理要一个字一个字生成/';
const CH22 = '第22章-KV-Cache-推理加速/';

export const inferenceSteps: {
  name: string;
  title: string;
  explanation: string;
  takeaway: string;
  prompt: string;
  formula: string;
  symbols: FormulaSymbol[];
  chapter: [string, string];
}[] = [
  {
    name: T('训练并行'),
    title: T('训练：一次前向，同时算出每个位置的预测'),
    explanation: T(
      '训练样本 a b c d e 是完整已知的。把它错开一位：输入 x = a b c d，目标 y = b c d e。因果 Mask 让第 $t$ 行只读得到 $x_0,\\dots,x_t$，所以一次矩阵运算就能同时得到 4 个位置的预测，每个位置各自和目标比出一个 loss。目标已知，不等于前向偷看了答案：第 $t$ 行的输出根本没有用到 $x_{t+1}$ 及之后的输入。',
    ),
    takeaway: T('训练能并行，是因为整条序列事先已知；不会偷看，是因为因果 Mask。两件事同时成立。'),
    prompt: T('为什么训练能一次算出所有位置？把第 2 个输入换掉，第 0、1 行的输出会不会变？'),
    symbols: inferenceSymbols[0],
    formula:
      '\\mathcal{L}=\\frac{1}{T}\\sum_{t=0}^{T-1}-\\log p\\left(y_t\\mid x_0,\\dots,x_t\\right),\\qquad y_t=x_{t+1}',
    chapter: [T('第 16.2 节 · Teacher Forcing 与 Causal Mask'), CH16],
  },
  {
    name: T('无缓存基线'),
    title: T('生成：下一个输入，要等这一步的输出'),
    explanation: T(
      '推理时只有提示 a b c。模型算出最后一个位置的分布，选出下一个 token，接到序列末尾，再把整条序列重新算一遍。每一步只用最后一行的输出，可前面那些行在上一步已经算过，而且结果完全相同。重复计算就藏在这里。',
    ),
    takeaway: T(
      '生成必须一步一步来，因为下一个输入要等这一步的输出。不用缓存时，每一步都在重算前面早已算完的行。',
    ),
    prompt: T('不用缓存时，第 3 步重算的那些行里，哪些在上一步已经算过？它们的值会不会变？'),
    symbols: inferenceSymbols[1],
    formula: T(
      'x_n=\\arg\\max_{v}\\ p\\left(v\\mid x_0,\\dots,x_{n-1}\\right),\\qquad \\text{只用最后一行 } h_{n-1}',
    ),
    chapter: [T('第 16.4 节 · 一个不带 KV Cache 的基线循环'), CH16],
  },
  {
    name: 'Prefill',
    title: T('Prefill：一次处理整段提示，写好每层的 K、V'),
    explanation: T(
      'Prefill 和训练时的前向一样：提示的 3 个位置在一次因果前向里并行计算。不同的是，它把每一层、每个位置的 K 和 V 留下来，作为后面每一步都要读的历史。Prefill 也算出了每个位置的输出，但生成只用最后一个位置的分布，用它选出第一个新 token。',
    ),
    takeaway: T('Prefill 并行处理已有上下文，写好每一层的 K、V 缓存，并给出第一个新 token。'),
    prompt: T('Prefill 之后，缓存里一共有几组 K、V？为什么每一层都要各存一份？'),
    symbols: inferenceSymbols[2],
    formula:
      'K^{(\\ell)}=H^{(\\ell-1)}W_K^{(\\ell)},\\quad V^{(\\ell)}=H^{(\\ell-1)}W_V^{(\\ell)},\\qquad \\ell=1,\\dots,L',
    chapter: [T('第 16.3.1 节 · Prefill 和 Decode'), CH16],
  },
  {
    name: T('Decode 一步'),
    title: T('Decode：只为新 token 算 Q、K、V，再读全部历史'),
    explanation: T(
      '每一步只喂入一个新 token。每一层只为它算一组 $q$、$k$、$v$，把 $k$、$v$ 追加进缓存，再用新的 $q$ 去读缓存里全部可见的 K、V。旧位置的 Q 不用保存：它们对应的输出早在之前的步骤里算完了，后面的位置只会用自己的新 Q 去查询历史。',
    ),
    takeaway: T('缓存存的是每层每个位置的 K、V，不存 Q。新 Query 仍要读完全部可见历史。'),
    prompt: T('一次 Decode 里，每层新算了几组向量？读了几组？为什么不缓存旧的 Q？'),
    symbols: inferenceSymbols[3],
    formula:
      'q_n=h_nW_Q,\\ \\ k_n=h_nW_K,\\ \\ v_n=h_nW_V,\\qquad K\\leftarrow\\begin{bmatrix}K\\\\ k_n\\end{bmatrix},\\ \\ V\\leftarrow\\begin{bmatrix}V\\\\ v_n\\end{bmatrix},\\qquad o_n=\\operatorname{softmax}\\!\\left(\\frac{q_nK^{\\top}}{\\sqrt d}\\right)V',
    chapter: [T('第 22.2 节 · Cache 里存什么，每一步又算什么'), CH22],
  },
  {
    name: T('缓存对照重算'),
    title: T('对照：结果相同，省掉的是重复工作'),
    explanation: T(
      '同一个提示、同一组权重、同样的位置编号和 Mask，分别用“缓存 + 只算新 token”和“每步整段重算”生成。两条路线每一步的 logits 一致，选出的 token 也一样。区别在工作量：序列长为 $n$ 时，重算每层要做 $n$ 次 K/V 投影和 $n(n+1)/2$ 次打分；用缓存只做 1 次投影和 $n$ 次打分。省下的是重复的投影和打分，读取全部历史这件事省不掉。',
    ),
    takeaway: T(
      '缓存不改变结果，只省掉重复计算。新 Query 仍要访问全部可见历史，所以不能承诺固定的加速倍数。',
    ),
    prompt: T('为什么两条路线的 logits 一样？用缓存时，每一步的打分次数随什么增长？'),
    symbols: inferenceSymbols[4],
    formula: T(
      '\\text{重算：}\\ L\\cdot\\frac{n(n+1)}{2}\\ \\text{次打分}\\qquad\\text{缓存：}\\ L\\cdot n\\ \\text{次打分}',
    ),
    chapter: [T('第 22.3 节 · 计算量：先说清楚在数哪一部分'), CH22],
  },
  {
    name: T('缓存失效'),
    title: T('改了前缀，哪些缓存不能再用？'),
    explanation: T(
      '第 1 层的 K、V 只取决于本位置的 token 和位置编号。从第 2 层开始，每个位置的输入已经混入了它之前所有 token 的信息。所以改动第 $j$ 个 token，第 1 层只有位置 $j$ 失效，第 2 层从位置 $j$ 起全部失效。滑动窗口丢掉最早的 token 时，剩下的位置编号整体减 1，在加法位置编码下，每个旧条目都不能直接复用。',
    ),
    takeaway: T(
      '缓存只对完全相同的前缀、位置编号、权重和运行模式有效。改动一个 token，它之后的高层缓存都要重算。',
    ),
    prompt: T(
      '改动第 1 个 token，第 1 层和第 2 层分别有哪些位置的缓存失效？多轮对话为什么不会自动复用缓存？',
    ),
    symbols: inferenceSymbols[5],
    formula: T(
      'h^{(1)}_t=f\\left(x_0,\\dots,x_t\\right)\\ \\Rightarrow\\ K^{(2)}_t,\\ V^{(2)}_t\\ \\text{依赖 } x_0,\\dots,x_t',
    ),
    chapter: [T('第 22.6 节 · 多轮对话不是自动白送'), CH22],
  },
  {
    name: T('Padding 与批量'),
    title: T('批量推理：补齐用的 PAD 会不会混进结果？'),
    explanation: T(
      '把提示 a b c 和更短的 e e 放进同一批，短的那条要用 PAD 补到同样长，才能拼成一个矩阵。PAD 只是占位，不是上下文：要在 Softmax 之前把 PAD 所在的 Key 设为 $-\\infty$（padding mask），和因果 Mask 一起用。补在左边时，真实 token 的位置编号要从第一个真实 token 起算，否则同一句话会被当成从位置 1 开始。下一个词从每一行最后一个真实 token 读：右侧补齐时那不是最后一列。检查标准只有一个：批里每条序列的结果，都要和它单独计算时一样。',
    ),
    takeaway: T(
      'PAD 只用来凑齐形状：用 padding mask 把它挡在 Softmax 之外，位置从真实 token 起算，下一个词从每行最后一个真实 token 读。',
    ),
    prompt: T('右侧补齐时，不屏蔽 PAD 会影响真实 token 吗？左侧补齐呢？下一个词应该从哪一列读？'),
    symbols: inferenceSymbols[6],
    formula: T(
      'M_{ij}=\\begin{cases}0 & j\\le i\\ \\text{且}\\ m_j=1\\\\-\\infty & \\text{其他}\\end{cases},\\qquad \\mathrm{pos}_i=\\sum_{j<i} m_j',
    ),
    chapter: [T('第 16.5 节 · Padding 和批量推理'), CH16],
  },
  {
    name: T('缓存淘汰'),
    title: T('缓存装不下：留下哪些 K、V？'),
    explanation: T(
      '上下文越长，KV 缓存就越大。一种省法是只留 $B$ 个条目，其余丢掉：新 Query 只能在留下的集合 $S$ 里做 Softmax，丢掉的历史再也读不到。这和前面“缓存不改变结果”的优化不同，它改变了模型看到的上下文。三种留法：只留最近的 $B$ 个（滑动窗口）；StreamingLLM 先留开头 4 个 token，再留最近的；H2O 一半留最近的，一半留累计注意力最高的位置。本例把位置 0 构造成吸走大量注意力，模拟论文观察到的 attention sink：只留最近窗口时它被丢掉，Softmax 只好把这份权重分给别处。',
    ),
    takeaway: T('淘汰省下内存，但改变了可见的上下文；留下哪些位置，决定了输出偏离多少。'),
    prompt: T(
      '只留最近 8 个，和“开头 4 个 + 最近 4 个”，哪种保住的注意力更多？为什么淘汰不再是“结果不变”的优化？',
    ),
    symbols: inferenceSymbols[7],
    formula:
      'o_S=\\sum_{j\\in S}p_jv_j,\\qquad p_j=\\frac{\\exp(q\\cdot k_j/\\sqrt d)}{\\sum_{i\\in S}\\exp(q\\cdot k_i/\\sqrt d)},\\qquad |S|\\le B',
    chapter: [T('第 22.8 节 · 优化方向与容易混淆的地方'), CH22],
  },
  {
    name: T('缓存量化'),
    title: T('缓存量化：每个数少用几位'),
    explanation: T(
      '另一种省法是不丢条目，而是用更少的位存每个数。把一组数的最小值记作零点 $z$，刻度 $s=(\\max-\\min)/(2^b-1)$，每个数存成 0 到 $2^b-1$ 之间的整数，用时再还原成 $\\hat x$。每组还要多存一个 $z$ 和一个 $s$。分组方向很要紧：本例 K 的第 2 个通道对所有 token 都在 10 附近，模拟 KIVI 观察到的 K 离群通道。按 token 分组时，每一行的刻度都被这个通道撑大，其余通道几乎被抹平；按通道分组，离群值只影响自己那一列。KIVI 因此对 K 按通道量化、对 V 按 token 量化。',
    ),
    takeaway: T(
      '量化少存位数，但多了 scale、zero 这些元数据，也带来误差；按哪个轴分组，要看离群值沿哪个轴分布。',
    ),
    prompt: T(
      'K 有一整列都很大的通道时，为什么按 token 分组的误差更大？每组多存的 scale、zero 算不算缓存？',
    ),
    symbols: inferenceSymbols[8],
    formula:
      '\\hat x=z+s\\cdot\\operatorname{round}\\!\\left(\\frac{x-z}{s}\\right),\\qquad z=\\min x,\\quad s=\\frac{\\max x-\\min x}{2^b-1}',
    chapter: [T('第 22.8 节 · 优化方向与容易混淆的地方'), CH22],
  },
];

export const inferenceSources = [
  {
    title: T('原书第 2 章 · 大模型的本质（预测下一个 token）'),
    url: chapterUrl('第02章-大模型的本质-就是两个文件/'),
  },
  { title: T('原书第 16 章 · 训练与推理的异同'), url: chapterUrl(CH16) },
  { title: T('原书第 22 章 · KV Cache'), url: chapterUrl(CH22) },
  {
    title: T('Attention Is All You Need · §3.2.3 解码器中的 Mask'),
    url: 'https://arxiv.org/abs/1706.03762',
  },
  {
    title: T('Hugging Face Transformers · LLM 教程 · Pitfalls：Padding side（批量生成用左侧补齐）'),
    url: 'https://huggingface.co/docs/transformers/llm_tutorial',
  },
  {
    title: T(
      'Efficiently Scaling Transformer Inference · Pope et al., 2022（Prefill 与 Decode 两个阶段）',
    ),
    url: 'https://arxiv.org/abs/2211.05102',
  },
  {
    title:
      'Efficient Streaming Language Models with Attention Sinks · Xiao et al., 2023 (StreamingLLM)',
    url: 'https://arxiv.org/abs/2309.17453',
  },
  {
    title:
      'H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models · Zhang et al., 2023',
    url: 'https://arxiv.org/abs/2306.14048',
  },
  {
    title: 'KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache · Liu et al., 2024',
    url: 'https://arxiv.org/abs/2402.02750',
  },
];

/** Common misconceptions, each answered by something the page computes. */
export const inferenceMyths = [
  T('缓存存的不是“上一轮的输出”，而是每一层、每个位置的 K 和 V。'),
  T('不缓存 Q：旧位置的输出已经算完，新位置只用自己的新 Q 去查询历史。'),
  T('缓存不改变结果，只省掉重复的 K/V 投影和打分；新 Query 仍要读全部可见的 K、V。'),
  T('训练时标签已知，但前向仍受因果 Mask 约束：第 $t$ 行的输出不使用 $x_{t+1}$ 之后的输入。'),
  T('不承诺固定的加速倍数：实际耗时还取决于内存带宽、批大小和实现。'),
  T('多轮对话界面本身不证明缓存被复用：需要完全相同的 token 前缀、位置编号、权重和运行模式。'),
  T(
    'PAD 的分数接近 0 不等于权重为 0：Softmax 里 $e^0 = 1$，只有 $-\\infty$ 才得到 0，所以必须用 Mask。',
  ),
  T(
    '右侧补齐时，统一读 logits 的最后一列会读到 PAD 那一行；要按每行的长度读最后一个真实 token，或改用左侧补齐。',
  ),
  T('padding mask 屏蔽的是 Key（不让 PAD 被读）；PAD 自己那一行照样算出数字，只是没人使用。'),
  T('淘汰 KV 条目不是无损优化：丢掉的位置之后再也读不到，输出会变。这和“缓存不改变结果”是两回事。'),
  T('量化后的缓存大小要算上每组的 scale 和 zero；分组越细，元数据越多。'),
];
