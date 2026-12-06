import { T } from '../i18n';
import { chapterUrl } from './book';
import type { TopicId } from './topics';

/**
 * Chapter 1's history, reduced to technical turning points that an experiment on this site can
 * check. Dates are the first arXiv version or the official announcement page, checked 2026-12-06;
 * each summary states only what that source says.
 */
export type MilestoneKind = 'architecture' | 'training' | 'scale' | 'efficiency' | 'reasoning';

export interface Milestone {
  /** YYYY-MM, shown as YYYY.MM. */
  date: string;
  title: string;
  kind: MilestoneKind;
  summary: string;
  /** Experiments that compute the mechanism; empty when none does. */
  topics: TopicId[];
  source: { label: string; url: string };
}

export const HISTORY_CHAPTER = chapterUrl('第01章-GPT是什么-LLM发展简史与核心思想/');
export const HISTORY_CHECKED = '2026-12-06';

export const MILESTONE_KINDS: { id: MilestoneKind; label: string }[] = [
  { id: 'architecture', label: T('架构') },
  { id: 'training', label: T('训练与对齐') },
  { id: 'scale', label: T('规模与算力') },
  { id: 'efficiency', label: T('效率') },
  { id: 'reasoning', label: T('推理模型') },
];

const arxiv = (id: string, who: string) => ({
  label: `${who} · arXiv ${id}`,
  url: `https://arxiv.org/abs/${id}`,
});

export const MILESTONES: Milestone[] = [
  {
    date: '2014-09',
    title: T('注意力进入机器翻译'),
    kind: 'architecture',
    summary: T(
      '编码器-解码器翻译模型在生成每个目标词时，对源句各位置做“软搜索”，按相关程度加权汇总。注意力比 Transformer 早三年出现。',
    ),
    topics: ['attention'],
    source: arxiv('1409.0473', 'Bahdanau et al.'),
  },
  {
    date: '2017-06',
    title: 'Transformer',
    kind: 'architecture',
    summary: T('只用注意力，去掉了循环和卷积；同一序列的各个位置可以并行计算，训练更快。'),
    topics: ['attention', 'position'],
    source: arxiv('1706.03762', 'Vaswani et al.'),
  },
  {
    date: '2018-06',
    title: 'GPT-1',
    kind: 'training',
    summary: T(
      '先用语言建模（预测下一个词）在大量无标注文本上预训练 Transformer，再针对具体任务微调。',
    ),
    topics: ['inference'],
    source: {
      label: 'OpenAI · Improving language understanding with unsupervised learning',
      url: 'https://openai.com/index/language-unsupervised/',
    },
  },
  {
    date: '2019-02',
    title: 'GPT-2',
    kind: 'scale',
    summary: T('参数增加到 15 亿；不针对任务微调，只靠输入的文字就能完成一些任务（zero-shot）。'),
    topics: ['forward'],
    source: {
      label: 'OpenAI · Better language models and their implications',
      url: 'https://openai.com/index/better-language-models/',
    },
  },
  {
    date: '2020-01',
    title: T('Scaling Law（Kaplan 等）'),
    kind: 'scale',
    summary: T('损失随参数量、数据量和训练算力按幂律下降；据此建议预算增加时，主要用来扩大模型。'),
    topics: ['scaling'],
    source: arxiv('2001.08361', 'Kaplan et al.'),
  },
  {
    date: '2020-05',
    title: 'GPT-3',
    kind: 'scale',
    summary: T('1750 亿参数；在提示里给几个示例就能做新任务，不更新任何权重（few-shot）。'),
    topics: ['budget', 'prompt-chain'],
    source: arxiv('2005.14165', 'Brown et al.'),
  },
  {
    date: '2022-03',
    title: 'InstructGPT',
    kind: 'training',
    summary: T(
      '先用人工示范做监督微调，再用人工对回答的排序做强化学习（RLHF）。论文报告：13 亿参数的 InstructGPT 的回答比 1750 亿参数的 GPT-3 更受评审者偏好。',
    ),
    topics: ['policy'],
    source: arxiv('2203.02155', 'Ouyang et al.'),
  },
  {
    date: '2022-03',
    title: 'Chinchilla',
    kind: 'scale',
    summary: T(
      '固定训练算力时，参数量和训练 token 数应同比例增长；70B 的 Chinchilla 与 Gopher 用同样的算力、4 倍的数据。',
    ),
    topics: ['scaling'],
    source: arxiv('2203.15556', 'Hoffmann et al.'),
  },
  {
    date: '2022-05',
    title: 'FlashAttention',
    kind: 'efficiency',
    summary: T('分块计算精确的注意力，减少显存（HBM）读写；结果与标准注意力相同。'),
    topics: ['flash'],
    source: arxiv('2205.14135', 'Dao et al.'),
  },
  {
    date: '2022-11',
    title: 'ChatGPT',
    kind: 'training',
    summary: T(
      'OpenAI 发布对话产品 ChatGPT。官方说明：由 GPT-3.5 系列模型微调而来，训练方法与 InstructGPT 相同（RLHF），数据收集略有不同。',
    ),
    topics: ['policy', 'decoding'],
    source: { label: 'OpenAI · Introducing ChatGPT', url: 'https://openai.com/index/chatgpt/' },
  },
  {
    date: '2023-02',
    title: 'LLaMA',
    kind: 'scale',
    summary: T(
      '公开 7B–65B 的模型；7B、13B 用 1.0T token 训练，比算力最优的配置训练得更久，因为小模型推理更便宜。采用 RMSNorm 预归一化、SwiGLU 和 RoPE。',
    ),
    topics: ['scaling', 'normalization', 'position'],
    source: arxiv('2302.13971', 'Touvron et al.'),
  },
  {
    date: '2023-12',
    title: 'Mamba',
    kind: 'architecture',
    summary: T('选择性状态空间模型：状态更新的参数随输入变化，计算量随序列长度线性增长。'),
    topics: ['ssm', 'hybrid'],
    source: arxiv('2312.00752', 'Gu & Dao'),
  },
  {
    date: '2024-01',
    title: 'Mixtral 8x7B',
    kind: 'efficiency',
    summary: T('稀疏 MoE：每层 8 个专家，路由网络为每个 token 选 2 个。'),
    topics: ['moe'],
    source: arxiv('2401.04088', 'Jiang et al.'),
  },
  {
    date: '2024-05',
    title: 'DeepSeek-V2',
    kind: 'efficiency',
    summary: T('多头潜在注意力（MLA）把 KV 缓存压缩成低维潜向量，并使用 DeepSeekMoE。'),
    topics: ['kv', 'moe'],
    source: arxiv('2405.04434', 'DeepSeek-AI'),
  },
  {
    date: '2024-09',
    title: 'OpenAI o1',
    kind: 'reasoning',
    summary: T(
      'OpenAI 称用大规模强化学习训练模型先写思维链再回答，训练和推理时投入的计算越多，表现越好。训练细节没有公开，本站没有对应实验。',
    ),
    topics: [],
    source: {
      label: 'OpenAI · Learning to reason with LLMs',
      url: 'https://openai.com/index/learning-to-reason-with-llms/',
    },
  },
  {
    date: '2025-01',
    title: 'DeepSeek-R1',
    kind: 'reasoning',
    summary: T(
      '公开用强化学习（GRPO）激发推理能力的方法；R1-Zero 跳过强化学习之前的监督微调，直接做强化学习。',
    ),
    topics: ['preference'],
    source: arxiv('2501.12948', 'DeepSeek-AI'),
  },
];
