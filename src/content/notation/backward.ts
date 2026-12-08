import { T } from '../../i18n';
import { commonSymbols, createNotation, type FormulaSymbol } from './shared';

const terms = {
  ...commonSymbols,
  loss: [
    'L',
    T('损失：本例用平方误差，只对有误差的行求和；真实模型的梯度来自后面各层和最后的交叉熵。'),
  ],
  target: ['Y_i', T('第 i 行的目标输出：教学用的固定数字，不是训练好的模型给出的值。')],
  rowSet: ['R,\\,[i\\in R]', T('有误差的行的集合；[i ∈ R] 在第 i 行属于 R 时为 1，否则为 0。')],
  norm: ['\\lVert v\\rVert^2', T('向量各分量的平方和。')],
  gradOutputRow: [
    'dO_i,\\,\\frac{\\partial L}{\\partial O_i}',
    T('损失对第 i 行输出的梯度；整个 dO 与 O 形状相同 [T, d_v]。'),
  ],
  gradOutput: ['dO', T('损失对输出 O 的梯度，从上一步传来，形状 [T, d_v]。')],
  gradValue: ['dV', T('损失对 V 的梯度；第 j 行 = Σᵢ Pᵢⱼ dOᵢ，只有读过 Vⱼ 的 Query 有贡献。')],
  gradWeight: ['dP', T('损失对注意力权重 P 的梯度；dPᵢⱼ = dOᵢ · Vⱼ，被屏蔽的格子也有数值。')],
  rowAverage: [
    'D_i',
    T('第 i 行 dP 按权重 P 的加权平均；也等于 dOᵢ 与 Oᵢ 的点积，FlashAttention 用后者计算。'),
  ],
  gradScoreEntry: ['dS_{ij}', T('损失对缩放后分数的梯度；每行之和为 0，被屏蔽的格子为 0。')],
  entries: ['P_{ij},\\,dP_{ij}', T('P 与 dP 第 i 行、第 j 列的元素。')],
  dot: ['\\cdot', T('两个向量的点积：对应分量相乘再相加。')],
  gradScore: ['dS', T('上一步得到的分数梯度矩阵，形状 [T, T]。')],
  gradQuery: ['dQ', T('损失对 Q 的梯度；第 i 行汇集这一行能看到的各个 Kⱼ。')],
  gradKey: ['dK', T('损失对 K 的梯度；第 j 行汇集所有能看到位置 j 的 Query。')],
  weights: [
    'W_Q,W_K,W_V',
    T('把 X 投影为 Q、K、V 的参数矩阵；反向传播只算出它们的梯度，不改变它们。'),
  ],
  gradWeights: ['dW_Q,dW_K,dW_V', T('参数梯度：形状与对应的 W 相同；优化器用它们更新 W。')],
  gradInput: ['dX', T('输入隐藏状态的梯度：三条路径相加，再传给前一层；X 是激活，本身不被更新。')],
  perturb: ['w,\\,h', T('w 是任意一个参数或输入元素；h 是很小的扰动，本页取 10⁻⁶。')],
  eta: ['\\eta', T('学习率：沿负梯度方向走多远。')],
  assign: ['\\leftarrow', T('用右边算出的值替换左边：这是优化器的更新，不是反向传播本身。')],
  lse: [
    '\\mathrm{LSE}_i',
    T(
      '第 i 行的 log-sum-exp：mᵢ + log Σⱼ exp(Sᵢⱼ − mᵢ)。FlashAttention-2 前向只为每行存这一个数。',
    ),
  ],
  maskedScore: ['S_{ij}', T('第 i 行、第 j 列的缩放分数；被屏蔽处为 −∞，重算出的权重为 0。')],
} satisfies Record<string, FormulaSymbol>;

/** One local glossary for each step of the backpropagation lesson. */
export const backwardSymbols = createNotation(terms, [
  ['loss', 'target', 'rowSet', 'norm', 'gradOutputRow', 'sum'],
  [
    'gradValue',
    'gradWeight',
    'gradOutput',
    'probability',
    'value',
    'transpose',
    'realShape',
    'tokens',
  ],
  ['rowAverage', 'gradScoreEntry', 'entries', 'dot', 'sum'],
  ['gradQuery', 'gradKey', 'gradScore', 'query', 'key', 'keyDim', 'transpose'],
  [
    'gradWeights',
    'gradInput',
    'weights',
    'input',
    'gradQuery',
    'gradKey',
    'gradValue',
    'transpose',
  ],
  ['perturb', 'loss', 'eta', 'assign', 'lse', 'maskedScore', 'exp'],
]);
