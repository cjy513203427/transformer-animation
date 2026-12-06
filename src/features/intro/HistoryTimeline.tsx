import { useState } from 'react';
import {
  HISTORY_CHECKED,
  MILESTONES,
  MILESTONE_KINDS,
  type MilestoneKind,
} from '../../content/history';
import { TOPICS } from '../../content/topics';
import { T } from '../../i18n';
import { Tx } from '../../i18n/jsx';

const kindLabel = (kind: MilestoneKind) => MILESTONE_KINDS.find((k) => k.id === kind)!.label;

/**
 * Chapter 1 as a short list of turning points. Filtering and hiding the summaries only change
 * what is shown; each entry links to the experiment that computes it and to its original source.
 */
export function HistoryTimeline() {
  const [kind, setKind] = useState<MilestoneKind | 'all'>('all'),
    [recall, setRecall] = useState(false);
  const shown = kind === 'all' ? MILESTONES : MILESTONES.filter((m) => m.kind === kind);
  return (
    <div className="intro-history">
      <div className="intro-history-tools">
        <div className="intro-history-filter" role="group" aria-label={T('按类别筛选时间线')}>
          {[{ id: 'all' as const, label: T('全部') }, ...MILESTONE_KINDS].map((option) => (
            <button
              key={option.id}
              type="button"
              aria-pressed={kind === option.id}
              onClick={() => setKind(option.id)}
            >
              {option.label}
            </button>
          ))}
        </div>
        <button
          type="button"
          className="intro-history-toggle"
          aria-pressed={recall}
          onClick={() => setRecall((v) => !v)}
        >
          {recall ? T('显示摘要') : T('隐藏摘要，自己复述')}
        </button>
      </div>
      <p className="intro-history-count" aria-live="polite">
        {Tx('显示 {#0} / {#1} 条', shown.length, MILESTONES.length)}
      </p>
      {recall && (
        <p className="intro-history-recall">
          {T(
            '只看年份和名称，说出每一条改变了什么：哪些改了架构，哪些改了训练方法，哪些主要是把规模做大？再打开摘要核对。',
          )}
        </p>
      )}
      <ol className="intro-history-list">
        {shown.map((m) => (
          <li key={m.date + m.title}>
            <time dateTime={m.date}>{m.date.replace('-', '.')}</time>
            <div>
              <h3>
                {m.title} <span className="intro-history-kind">{kindLabel(m.kind)}</span>
              </h3>
              {!recall && <p>{m.summary}</p>}
              <p className="intro-history-links">
                {m.topics.map((id) => {
                  const topic = TOPICS.find((t) => t.id === id)!;
                  return (
                    <a key={id} href={topic.href}>
                      {topic.number} · {topic.title} →
                    </a>
                  );
                })}
                <a href={m.source.url} target="_blank" rel="noreferrer">
                  {m.source.label} ↗
                </a>
              </p>
            </div>
          </li>
        ))}
      </ol>
      <p className="intro-note">
        {Tx(
          '原书 1.6.2 把“GPT-3.5 / ChatGPT（2022.11）”列为一项；按 OpenAI 的发布说明，ChatGPT 是由 GPT-3.5 系列模型微调出的对话产品。日期取论文 arXiv 第一版或官方发布页，核对于 {#0}。',
          HISTORY_CHECKED,
        )}
      </p>
    </div>
  );
}
