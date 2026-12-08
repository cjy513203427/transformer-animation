import { T } from '../../i18n';
import { commonSymbols, createNotation, type FormulaSymbol } from './shared';

const terms = {
  ...commonSymbols,
  decoder: [
    'H_{\\mathrm{dec}}',
    T('解码器在这一层的隐藏状态：每行一个已经写出的目标 token（已先经过带因果 Mask 的自注意力）。'),
  ],
  encoder: [
    'H_{\\mathrm{enc}}',
    T('编码器的输出：每行一个源句 token；整句一次算好，生成过程中不再变。'),
  ],
  crossQuery: ['Q', T('查询矩阵：由解码器状态投影得到，每行一个目标位置。')],
  crossKey: ['K', T('键矩阵：由编码器输出投影得到，每行一个源句 token。')],
  crossValue: ['V', T('值矩阵：由编码器输出投影得到，按权重被各目标位置取用。')],
  crossScore: ['S', T('分数矩阵：行是目标位置（Query），列是源句 token（Key）。')],
  lengths: [
    'T_{\\mathrm{tgt}},T_{\\mathrm{src}}',
    T('目标句已有的 token 数与源句的 token 数；两者可以不同，所以 S 不必是方阵。'),
  ],
  padMask: [
    'M_{ij},m_j',
    T(
      '源句的 padding mask：mⱼ = 1 表示真实 token，0 表示 PAD；PAD 列取 −∞。每一行都一样，没有因果项。',
    ),
  ],
  crossOutput: [
    'O_i,P_{ij},V_j',
    T('Oᵢ 是第 i 个目标位置的输出；Pᵢⱼ 是它分给源 token j 的权重；Vⱼ 是该源 token 的 Value。'),
  ],
  attn: [
    '\\operatorname{Attn}',
    T('缩放点积 Attention：softmax(QKᵀ/√dₖ + M)V。自注意力与交叉注意力共用这一个函数。'),
  ],
  selfInput: ['X', T('自注意力的输入：Q、K、V 都由同一个 X 投影而来。')],
  outputs: [
    'O_{\\mathrm{self}},O_{\\mathrm{cross}}',
    T('自注意力与交叉注意力的输出；行数都等于 Query 的个数。'),
  ],
} satisfies Record<string, FormulaSymbol>;

/** One local glossary for each step of the cross-attention lesson. */
export const crossSymbols = createNotation(terms, [
  ['decoder', 'encoder', 'crossQuery', 'crossKey', 'crossValue', 'projection'],
  ['crossScore', 'lengths', 'keyDim', 'transpose', 'realShape'],
  ['probability', 'softmax', 'crossScore', 'padMask'],
  ['output', 'lengths', 'valueDim', 'realShape', 'crossOutput', 'sum'],
  ['attn', 'outputs', 'selfInput', 'decoder', 'encoder', 'projection'],
]);
