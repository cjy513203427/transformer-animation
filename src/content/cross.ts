import { crossSymbols } from './notation/cross';
import type { FormulaSymbol } from './notation/shared';
import { chapterUrl } from './book';
import { LOCALE, T } from '../i18n';

export const CH09 = '第09章-Attention的几何逻辑-为什么是点积/';
const CH12 = '第12章-QKV输出的本质/';

/** Source tokens of the encoder (the sentence being translated), plus the padded slot. */
export const SOURCE_WORDS = ['Hello', 'World', '!', '<pad>'] as const;
/**
 * The target prefix the decoder has written so far. A position label like the attention
 * example's words, but fixed per language (as in the position lab): Chinese follows the book's
 * §9.9.2 “Hello World → 你好”; the English and German pages translate into French and German.
 */
export const TARGET_WORDS: readonly string[] = {
  zh: ['你', '好'],
  en: ['Bonjour', 'le'],
  de: ['Hallo', 'Welt'],
}[LOCALE];

export const crossSteps: {
  name: string;
  title: string;
  takeaway: string;
  prompt: string;
  formula: string;
  symbols: FormulaSymbol[];
  chapter: [string, string];
}[] = [
  {
    name: T('两路输入'),
    title: T('两路输入：Q 来自解码器，K、V 来自编码器'),
    takeaway: T('Q 来自要“提问”的解码器，K、V 来自被读取的编码器输出：同一套公式，两份输入。'),
    prompt: T('Q、K、V 各从哪一条序列来？编码器输出在生成过程中会不会变？'),
    formula: 'Q=H_{\\mathrm{dec}}W_Q,\\quad K=H_{\\mathrm{enc}}W_K,\\quad V=H_{\\mathrm{enc}}W_V',
    symbols: crossSymbols[0],
    chapter: [T('第 9.9.2 节 · Cross-Attention（交叉注意力）'), CH09],
  },
  {
    name: T('打分'),
    title: T('打分：S 的行是目标位置，列是源句 token'),
    takeaway: T(
      'S 的形状是 [目标长度, 源句长度]：行是 Query（目标），列是 Key（源句），不必是方阵。',
    ),
    prompt: T('源句有 3 个 token、目标句有 2 个时，S 是什么形状？Softmax 沿哪一维做？'),
    formula:
      'S=\\frac{QK^\\top}{\\sqrt{d_k}}\\in\\mathbb R^{T_{\\mathrm{tgt}}\\times T_{\\mathrm{src}}}',
    symbols: crossSymbols[1],
    chapter: [T('第 9 章 · 点积、缩放与注意力'), CH09],
  },
  {
    name: T('屏蔽与归一化'),
    title: T('不用因果 Mask：整句源文都能读，只挡住 PAD'),
    takeaway: T('交叉注意力不用因果 Mask，源句整句可读；只有源句里的 PAD 要屏蔽。'),
    prompt: T('交叉注意力为什么不需要因果 Mask？防止偷看目标句未来 token 的是哪一层？'),
    formula:
      'P=\\operatorname{softmax}(S+M),\\qquad M_{ij}=\\begin{cases}0 & m_j=1\\\\-\\infty & m_j=0\\end{cases}',
    symbols: crossSymbols[2],
    chapter: [T('第 9.9.3 节 · GPT 只用 Self-Attention'), CH09],
  },
  {
    name: T('加权求和'),
    title: T('加权求和：每个目标位置得到一份源句摘要'),
    takeaway: T('O 的行数等于目标长度，与源句长短无关；每一行是这个目标位置从源句读到的内容。'),
    prompt: T('源句变长，O 的形状会不会变？O 的一行代表什么？'),
    formula: 'O=PV\\in\\mathbb R^{T_{\\mathrm{tgt}}\\times d_v},\\qquad O_i=\\sum_j P_{ij}V_j',
    symbols: crossSymbols[3],
    chapter: [T('第 12 章 · QKV 输出的本质'), CH12],
  },
  {
    name: T('与自注意力对照'),
    title: T('对照：两种 Attention 只差在输入从哪里来'),
    takeaway: T('改源句的一个 token 会影响每个目标位置；改一个目标位置，只影响它自己那一行。'),
    prompt: T(
      '让 Q 也取自源句、不加 Mask，交叉注意力变成了什么？生成时它的 K、V 为什么只用算一次？',
    ),
    formula:
      'O_{\\mathrm{self}}=\\operatorname{Attn}(XW_Q,\\,XW_K,\\,XW_V),\\qquad O_{\\mathrm{cross}}=\\operatorname{Attn}(H_{\\mathrm{dec}}W_Q,\\,H_{\\mathrm{enc}}W_K,\\,H_{\\mathrm{enc}}W_V)',
    symbols: crossSymbols[4],
    chapter: [T('第 9.9 节 · Self-Attention 与 Cross-Attention'), CH09],
  },
];

export const crossSources = [
  { title: T('原书第 9.9 节 · Self-Attention 与 Cross-Attention'), url: chapterUrl(CH09) },
  {
    title: T(
      'Attention Is All You Need · §3.2.3 编码器–解码器注意力：Q 来自解码器，K、V 来自编码器输出',
    ),
    url: 'https://arxiv.org/html/1706.03762v7#S3.SS2',
  },
];

export const crossMyths = [
  T('交叉注意力不是“两句话互相看”：只有目标位置发出 Query，源句只提供 K 和 V。'),
  T('S 不必是方阵：行数是目标长度，列数是源句长度。'),
  T(
    '交叉注意力不加因果 Mask，但解码器仍然不能偷看目标句的未来：那由同一个 Block 里带因果 Mask 的自注意力负责。',
  ),
  T('GPT 这类 Decoder-only 模型没有编码器，也就没有交叉注意力层。'),
];
