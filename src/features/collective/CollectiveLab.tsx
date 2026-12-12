import { useEffect, useMemo, useState } from 'react';
import { AppShell } from '../../components/AppShell';
import { RelatedNotes } from '../../components/RelatedNotes';
import { Formula } from '../../components/Formula';
import { Rich } from '../../components/Tex';
import { StepSources, WhyIntro } from '../../components/WhyIntro';
import { computeSync } from '../../math/collective';
import {
  syncBookNotes,
  syncMyths,
  syncSources,
  syncSteps,
  syncVerifiedDate,
  syncWhy,
} from '../../content/collective';
import {
  SYNC_STEP_COUNT,
  enterStep,
  initialSyncState,
  restoreSyncState,
  roundCount,
  serializeSyncState,
  type SyncState,
} from '../../state/collective';
import { ClusterDiagram, type Pulse } from './ClusterDiagram';
import { CollectiveInputs, CollectiveWidget } from './CollectiveWidgets';
import { localePath, T } from '../../i18n';
import { Tx } from '../../i18n/jsx';
import '../../styles/lesson.css';
import '../../styles/experiment.css';
import '../../styles/circuit.css';
import '../../styles/collective.css';
import '../../styles/editorial.css';

/** Auto-play: ring rounds advance quickly, whole steps slowly (both divided by the speed). */
const ROUND_DELAY = 2200;
const STEP_DELAY = 8000;

export default function CollectiveLab() {
  const [restored] = useState(() => restoreSyncState(window.location.hash));
  const [state, setState] = useState(restored.state);
  const [notice, setNotice] = useState(restored.warning ?? '');
  const [playing, setPlaying] = useState(false);
  const [revision, setRevision] = useState(0);
  const [pulse, setPulse] = useState<Pulse | null>(null);
  const [manualLink, setManualLink] = useState('');
  const [recallOpen, setRecallOpen] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(
    () => window.matchMedia('(prefers-reduced-motion: reduce)').matches,
  );
  const step = syncSteps[state.step];
  const hide = !state.view.explanations;
  const { config, seed } = state;
  const { tokens, logits } = state.input;
  const result = useMemo(
    () => computeSync(config, { tokens, logits }, seed),
    [config, tokens, logits, seed],
  );

  function edit(next: SyncState, preservePrediction = false) {
    setPlaying(false);
    setPulse(null);
    if (!preservePrediction) setRevision((value) => value + 1);
    setState(next);
  }
  function jump(target: number) {
    setPlaying(false);
    setPulse(null);
    setState((s) => enterStep(s, target));
  }
  /** One round forward or back inside the current step; only forward moves are animated. */
  function moveRound(delta: number) {
    setPlaying(false);
    const last = roundCount(state.step, state.config.gpus);
    const round = Math.max(0, Math.min(last, state.input.round + delta));
    if (round === state.input.round) return;
    setPulse(delta > 0 ? { id: Date.now(), step: state.step, round } : null);
    setState((s) => ({ ...s, input: { ...s.input, round } }));
  }
  function togglePlay() {
    if (!playing && state.step === SYNC_STEP_COUNT - 1) setState((s) => enterStep(s, 0));
    setPlaying((p) => !p);
  }
  useEffect(() => {
    if (!playing) return;
    const rounds = roundCount(state.step, state.config.gpus);
    const delay = (rounds > 0 ? ROUND_DELAY : STEP_DELAY) / state.view.speed;
    const timer = window.setTimeout(() => {
      if (state.input.round < rounds) {
        const round = state.input.round + 1;
        setPulse({ id: Date.now(), step: state.step, round });
        setState((s) => ({ ...s, input: { ...s.input, round } }));
      } else if (state.step < SYNC_STEP_COUNT - 1) {
        const next = state.step + 1;
        // The timed demos of the last two steps play once when auto-play reaches them.
        setPulse(next >= 4 ? { id: Date.now(), step: next, round: 0 } : null);
        setState((s) => enterStep(s, next));
      }
    }, delay);
    return () => window.clearTimeout(timer);
  }, [playing, state.step, state.input.round, state.config.gpus, state.view.speed]);
  useEffect(() => {
    if (state.step === SYNC_STEP_COUNT - 1) setPlaying(false);
  }, [state.step]);
  useEffect(() => {
    const pause = () => {
      if (document.hidden) setPlaying(false);
    };
    const restore = () => {
      const next = restoreSyncState(window.location.hash);
      setPlaying(false);
      setPulse(null);
      setState(next.state);
      setRevision((value) => value + 1);
      setRecallOpen(false);
      setManualLink('');
      setNotice(next.warning ?? T('已从链接恢复实验。'));
    };
    const media = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onMotion = () => {
      setReducedMotion(media.matches);
      setPlaying(false);
      setPulse(null);
    };
    document.addEventListener('visibilitychange', pause);
    window.addEventListener('hashchange', restore);
    media.addEventListener('change', onMotion);
    return () => {
      document.removeEventListener('visibilitychange', pause);
      window.removeEventListener('hashchange', restore);
      media.removeEventListener('change', onMotion);
    };
  }, []);

  async function copyLink() {
    const url = new URL(localePath('/gradient-sync'), window.location.origin);
    url.hash = serializeSyncState(state);
    try {
      await navigator.clipboard.writeText(url.href);
      setManualLink('');
      setNotice(T('已复制当前实验状态的链接。'));
    } catch {
      setManualLink(url.href);
      setNotice(T('浏览器未允许剪贴板访问，请从下方选择并复制链接。'));
    }
  }

  return (
    <AppShell
      active="gradient-sync"
      crumb={T('梯度同步')}
      indicator={T('浏览器内计算')}
      title={T('多卡训练与梯度同步')}
    >
      <section className="page-heading">
        <div>
          <div className="eyebrow">
            {Tx(
              '原书导读 {#0} 第 2、19、30 章 {#1} 算完梯度，还要对齐',
              <span>·</span>,
              <span>·</span>,
            )}
          </div>
          <h1>{Tx('多卡训练：{#0}', <span>{T('梯度怎样同步，谁在空等？')}</span>)}</h1>
          <p>
            {T(
              '数据并行让每张卡保存同一份参数、各算一段数据的梯度，更新前必须把梯度求平均。这里用 4 张卡、8 个 token 的最小语言模型，把同步一轮一轮拆开：先汇到一张卡，再看环形 AllReduce 怎样让每张卡收发一样多；最后看拓扑和计算–通信重叠怎样决定卡的空等时间。所有数字都在浏览器里实算，时间是标明假设的教学账本。',
            )}
          </p>
        </div>
        <button className="button secondary share-button" onClick={() => void copyLink()}>
          {Tx('{#0} 复制实验链接', <span aria-hidden="true">↗</span>)}
        </button>
      </section>
      {notice && (
        <div className="notice" role="status">
          {notice}
          <button aria-label={T('关闭提示')} onClick={() => setNotice('')}>
            ×
          </button>
        </div>
      )}
      {manualLink && (
        <label className="manual-share">
          {T('手动复制链接')}
          <input readOnly value={manualLink} onFocus={(event) => event.target.select()} />
        </label>
      )}
      <WhyIntro why={syncWhy} />

      <section className="lesson-panel sync-panel" aria-label={T('梯度同步逐步实验')}>
        <div className="lesson-panel-heading">
          <div>
            <span className="lesson-eyebrow">
              {T('动手验证：换一种拓扑，结果变不变？时间变不变？')}
            </span>
            <h2>{T('各算各的梯度，再一轮一轮把它们对齐。')}</h2>
          </div>
          <span className="lesson-progress">
            {state.step + 1} / {SYNC_STEP_COUNT}
          </span>
        </div>
        <div className="lesson-steps sync-steps" aria-label={T('梯度同步步骤')}>
          {syncSteps.map((item, i) => (
            <button
              key={item.name}
              aria-current={state.step === i ? 'step' : undefined}
              onClick={() => jump(i)}
            >
              <span>{i + 1}</span>
              {item.name}
            </button>
          ))}
        </div>
        <CollectiveInputs state={state} result={result} onChange={edit} />
        <div className="lesson-columns sync-columns">
          <div className="diagram-panel">
            <ClusterDiagram
              state={state}
              result={result}
              onChange={edit}
              pulse={pulse}
              reducedMotion={reducedMotion}
              onRound={moveRound}
              onRestart={() => {
                setPlaying(false);
                setPulse(null);
                setState((s) => ({ ...s, input: { ...s.input, round: 0 } }));
              }}
              onDemo={() => {
                setPlaying(false);
                setPulse({ id: Date.now(), step: state.step, round: state.input.round });
              }}
            />
          </div>
          <div className="lesson-reading">
            <div className="lesson-reading-top">
              <span>{T('这一步')}</span>
              <button
                onClick={() =>
                  edit({
                    ...state,
                    view: { ...state.view, explanations: !state.view.explanations },
                  })
                }
              >
                {hide ? T('显示说明') : T('隐藏说明')}
              </button>
            </div>
            <h3>{step.title}</h3>
            {hide ? (
              <div className="lesson-recall">
                <strong>{T('先自己说一遍')}</strong>
                <p>
                  <Rich text={step.prompt} />
                </p>
              </div>
            ) : (
              <p className="lesson-explanation">
                <Rich text={step.explanation} />
              </p>
            )}
            <CollectiveWidget
              key={`${state.step}:${revision}`}
              state={state}
              result={result}
              onChange={edit}
            />
            <div className="lesson-takeaway">
              <strong>{T('这一步，记住一句话')}</strong>
              <p>
                <Rich text={hide ? T('先自己复述，再点击“显示说明”核对。') : step.takeaway} />
              </p>
            </div>
            <details className="lesson-formula">
              <summary>{T('公式与符号说明')}</summary>
              <Formula expression={step.formula} symbols={step.symbols} />
            </details>
            <StepSources book={step.book} source={step.source} />
          </div>
        </div>
        <div className="lesson-controls">
          <div>
            <button
              className="button secondary"
              disabled={state.step === 0}
              onClick={() => jump(state.step - 1)}
            >
              {T('← 上一步')}
            </button>
            <button
              className="button primary"
              disabled={state.step === SYNC_STEP_COUNT - 1}
              onClick={() => jump(state.step + 1)}
            >
              {state.step === SYNC_STEP_COUNT - 1
                ? T('已到最后一步')
                : T('下一步：{#0} →', syncSteps[state.step + 1].name)}
            </button>
          </div>
          <div>
            <button className="lesson-text-button" onClick={() => jump(0)}>
              {T('从头看')}
            </button>
            <button
              className="lesson-text-button"
              onClick={() => {
                edit({ ...initialSyncState(), view: state.view });
                setNotice(T('已恢复默认示例。'));
              }}
            >
              {T('恢复默认示例')}
            </button>
            <button
              className="lesson-text-button"
              aria-label={playing ? T('暂停自动逐步') : T('播放自动逐步')}
              onClick={togglePlay}
            >
              {playing ? T('Ⅱ 暂停') : T('▶ 自动逐步')}
            </button>
            <label>
              {T('速度')}
              <select
                aria-label={T('播放速度')}
                value={state.view.speed}
                onChange={(e) =>
                  edit({ ...state, view: { ...state.view, speed: Number(e.target.value) } })
                }
              >
                <option value="0.5">0.5×</option>
                <option value="1">1×</option>
                <option value="2">2×</option>
              </select>
            </label>
          </div>
        </div>
        {reducedMotion && (
          <p className="lesson-motion">
            {T('已遵循减少动态效果偏好；图表直接切换，不做过渡动画。')}
          </p>
        )}
      </section>

      <section className="recall-card">
        <div>
          <span className="section-kicker">{T('离开之前 · 试着复述')}</span>
          <h2>{T('不看图，解释环形 AllReduce 为什么每张卡只收发约 2P。')}</h2>
          <p>
            {T(
              'Reduce-Scatter 与 All-Gather 各做几轮、每轮传多少？集中到一张卡的方案慢在哪里？为什么换拓扑不改变结果却改变时间？重叠为什么藏不住最后一次同步？',
            )}
          </p>
        </div>
        <button
          className="button secondary"
          aria-expanded={recallOpen}
          onClick={() => {
            setPlaying(false);
            setRecallOpen((v) => !v);
            setState((s) => ({ ...s, view: { ...s.view, explanations: false } }));
          }}
        >
          {recallOpen ? T('收起参考解释') : T('查看参考解释')}
        </button>
        {recallOpen && (
          <p className="recall-answer">
            {T(
              '每张卡的梯度切成 N 块。Reduce-Scatter 做 N − 1 轮，每轮每张卡把一块交给环上的下一张卡，对方加到自己的同号块上；结束时每张卡各有一块完整总和。All-Gather 再做 N − 1 轮，把完整的块原样转一圈。每轮每张卡只收发 P/N 个数，合计 2(N − 1)P/N，少于 2P。集中式方案让 GPU 0 收发 (N − 1)P，卡越多越拥挤。环的每一轮都要等最慢的边，所以排环时少跨机；求和结果与排法无关，最多差在浮点加法顺序。重叠让通信在反向计算期间进行，但最后算好的梯度之后已没有计算可以遮挡。',
            )}
          </p>
        )}
      </section>
      <RelatedNotes path="/gradient-sync" />
      <details className="details-panel source-panel">
        <summary>
          <span>{T('适用条件与来源')}</span>
          <span className="summary-hint">{T('简化假设 · 常见误区 · 参考文献')}</span>
        </summary>
        <div className="details-body">
          <p>
            {T(
              '教学配置：一元语言模型（8 个 logits，不看上下文），全局批次 8 个 token，按顺序等分给 N = 2、4、8 张卡；学习率 η = 0.5，普通 SGD 更新。梯度是实际求出的交叉熵梯度，两种 AllReduce 都逐块真实相加，结果与逐项相加对照。“训练中途的 logits”由种子生成，取值在 −2 到 2 之间、间隔 0.25。',
            )}
          </p>
          <p>
            {T(
              '计时只是教学账本：机内链路传一整份梯度用 1 u，跨机链路慢 s 倍、同向共享；没有启动延迟。一步训练按 L = 4 层、反向耗时为前向 2 倍、每层一次 AllReduce 计算，忽略优化器。内部使用 JavaScript float64，展示时才舍入；这些数字不代表任何 GPU、网络或 NCCL 的实测性能。',
            )}
          </p>
          <strong className="exp-notes-title">{T('与原书说法的对照')}</strong>
          <ul>
            {syncBookNotes.map((note) => (
              <li key={note}>
                <Rich text={note} />
              </li>
            ))}
          </ul>
          <strong className="exp-notes-title">{T('常见误区')}</strong>
          <ul>
            {syncMyths.map((myth) => (
              <li key={myth}>
                <Rich text={myth} />
              </li>
            ))}
          </ul>
          <ul>
            {syncSources.map((source) => (
              <li key={source.url}>
                <a href={source.url} target="_blank" rel="noreferrer">
                  {source.title} ↗
                </a>
              </li>
            ))}
          </ul>
          <p className="subtle">
            {Tx('来源核对日期：{#0}。图形与说明为本项目编写。', syncVerifiedDate)}
          </p>
        </div>
      </details>
    </AppShell>
  );
}
