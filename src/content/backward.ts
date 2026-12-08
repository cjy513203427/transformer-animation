import { backwardSymbols } from './notation/backward';
import type { FormulaSymbol } from './notation/shared';
import { chapterUrl } from './book';
import { T } from '../i18n';

const CH12 = '第12章-QKV输出的本质/';
const CH15 = '第15章-Transformer完整前向传播-从输入到输出/';
const CH21 = '第21章-Flash-Attention-内存优化原理/';

export const backwardSteps: {
  name: string;
  title: string;
  takeaway: string;
  prompt: string;
  formula: string;
  symbols: FormulaSymbol[];
  chapter: [string, string];
}[] = [
  {
    name: T('前向与损失'),
    title: T('先做一次前向，算出损失和 dO'),
    takeaway: T('反向传播从损失对输出的梯度 dO 开始；dO 与 O 形状相同，没有误差的行 dO 为 0。'),
    prompt: T('dO 是什么形状？如果某一行输出恰好等于目标，这一行的 dO 是多少？'),
    formula:
      'L=\\frac12\\sum_{i\\in R}\\lVert O_i-Y_i\\rVert^2,\\qquad dO_i=\\frac{\\partial L}{\\partial O_i}=[i\\in R]\\,(O_i-Y_i)',
    symbols: backwardSymbols[0],
    chapter: [T('第 15.9 节 · 训练时的反向传播'), CH15],
  },
  {
    name: T('穿过 O = PV'),
    title: T('穿过 O = PV：dV 与 dP 各从哪里来'),
    takeaway: T(
      'V 的一行只从读过它的 Query 收到梯度，按权重 P 分配；dP 说明每个权重该往哪个方向调。',
    ),
    prompt: T('加因果 Mask 时，最后一个 token 的 V 从哪些 Query 收到梯度？dP 与 P 形状一样吗？'),
    formula:
      'dV=P^\\top dO\\in\\mathbb R^{T\\times d_v},\\qquad dP=dO\\,V^\\top\\in\\mathbb R^{T\\times T}',
    symbols: backwardSymbols[1],
    chapter: [T('第 15.9.2 节 · 梯度流动'), CH15],
  },
  {
    name: T('穿过 Softmax'),
    title: T('穿过 Softmax：每一行先减去加权平均'),
    takeaway: T(
      'Softmax 的梯度要减去本行的加权平均 Dᵢ，所以 dS 每行之和为 0；被屏蔽的格子 P = 0，梯度也是 0。',
    ),
    prompt: T('dS 每一行加起来为什么是 0？被屏蔽的位置 dP 不为 0，dS 却为 0，为什么？'),
    formula: 'D_i=\\sum_j P_{ij}\\,dP_{ij}=dO_i\\cdot O_i,\\qquad dS_{ij}=P_{ij}\\,(dP_{ij}-D_i)',
    symbols: backwardSymbols[2],
    chapter: [T('第 15.9.2 节 · 梯度流动'), CH15],
  },
  {
    name: T('穿过打分'),
    title: T('穿过打分：dQ 与 dK'),
    takeaway: T('Qᵢ 的梯度汇集这一行能看到的各个 K；Kⱼ 的梯度汇集所有能看到位置 j 的 Query。'),
    prompt: T('加因果 Mask 时，只能看自己的 t0，它的 Q 会收到梯度吗？缩放因子在反向时出现在哪里？'),
    formula: 'dQ=\\frac{dS\\,K}{\\sqrt{d_k}},\\qquad dK=\\frac{dS^\\top Q}{\\sqrt{d_k}}',
    symbols: backwardSymbols[3],
    chapter: [T('第 15.9.2 节 · 梯度流动'), CH15],
  },
  {
    name: T('回到 W 和 X'),
    title: T('回到 W 和 X：参数梯度与三条路径相加'),
    takeaway: T(
      'X 同时生成了 Q、K、V，所以 dX 是三条路径之和；W 是参数，梯度留给优化器；dX 继续传给前一层。',
    ),
    prompt: T('dX 为什么是三项相加？dW_Q 和 dX，哪一个会被优化器用来改参数？'),
    formula:
      'dW_Q=X^\\top dQ,\\quad dW_K=X^\\top dK,\\quad dW_V=X^\\top dV,\\qquad dX=dQ\\,W_Q^\\top+dK\\,W_K^\\top+dV\\,W_V^\\top',
    symbols: backwardSymbols[4],
    chapter: [T('第 12.7 节 · 训练的本质：不断调准'), CH12],
  },
  {
    name: T('核对与更新'),
    title: T('核对与更新：差分验算、走一步、FlashAttention 的重算'),
    takeaway: T(
      '解析梯度要与差分结果对得上；优化器只改 W，X 是激活；FlashAttention 反向不存 P，只存每行的 LSE，再把 P 重算出来。',
    ),
    prompt: T(
      '不推公式，怎样检查梯度对不对？学习率太大时损失一定下降吗？FlashAttention 反向为什么不用存 P？',
    ),
    formula:
      '\\frac{\\partial L}{\\partial w}\\approx\\frac{L(w+h)-L(w-h)}{2h},\\qquad W\\leftarrow W-\\eta\\,dW,\\qquad P_{ij}=\\exp(S_{ij}-\\mathrm{LSE}_i)',
    symbols: backwardSymbols[5],
    chapter: [T('第 21.7.2 节 · 反向传播的开销'), CH21],
  },
];

export const backwardSources = [
  { title: T('原书第 15.9 节 · 训练时的反向传播'), url: chapterUrl(CH15) },
  {
    title: T(
      'FlashAttention（Dao et al., 2022）· 附录 B.2 与算法 4：标准 Attention 的梯度，反向时由 m、ℓ 重算 P',
    ),
    url: 'https://arxiv.org/abs/2205.14135',
  },
  {
    title: T('FlashAttention-2（Dao, 2023）· §2.2 反向公式与 §3.1 只存 logsumexp'),
    url: 'https://arxiv.org/abs/2307.08691',
  },
];

export const backwardMyths = [
  T(
    '反向传播不等于更新参数：它只算出梯度；改变 W 的是之后的优化器步骤。推理时既不反向，也不更新。',
  ),
  T(
    'Q、K、V 是激活，不会被“更新”；被更新的是 W_Q、W_K、W_V。dQ、dK、dV 只是通往参数和前一层的中间梯度。',
  ),
  T('Softmax 的梯度不是逐元素的 $P(1-P)$：同一行的权重此消彼长，要减去整行的加权平均 Dᵢ。'),
  T(
    '因果 Mask 在反向时同样起作用：被屏蔽的格子 P = 0，dS = 0，靠后位置的 K、V 不会从更早的 Query 收到梯度。',
  ),
  T(
    'FlashAttention 反向要重算分数块，FLOPs 更多，但读写 HBM 更少；原论文测得反向仍比标准实现快，并不是“省了显存就一定更慢”。',
  ),
];
