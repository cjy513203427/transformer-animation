import { useEffect, useState } from 'react';
import { AppShell } from '../../components/AppShell';
import { RelatedNotes } from '../../components/RelatedNotes';
import { Formula } from '../../components/Formula';
import { Rich } from '../../components/Tex';
import { StepSources, WhyIntro } from '../../components/WhyIntro';
import { computeMoE, PARALLEL_STAGES } from '../../math/moe';
import {
  moeBookNotes,
  moeMyths,
  moeSources,
  moeSteps,
  moeVerifiedDate,
  moeWhy,
} from '../../content/moe';
import {
  autoplayMoE,
  initialMoEState,
  moeAutoplayDone,
  MOE_STEP_COUNT,
  restoreMoEState,
  serializeMoEState,
  type MoEState,
} from '../../state/moe';
import { ExpertParallel, type ParallelPulse } from './ExpertParallel';
import { MoEDiagram } from './MoEDiagram';
import { MoEInputs, MoEWidget } from './MoEWidgets';
import { localePath, T } from '../../i18n';
import { Tx } from '../../i18n/jsx';
import '../../styles/lesson.css';
import '../../styles/attention-diagram.css';
import '../../styles/experiment.css';
import '../../styles/circuit.css';
import '../../styles/moe.css';
import '../../styles/editorial.css';

/** Auto-play: one step, or one stage of the step-6 expert-parallel diagram, per delay (ms at 1×). */
const STEP_DELAY = 8000;
const STAGE_DELAY = 2600;
const LAST_STEP = MOE_STEP_COUNT - 1;

export default function MoELab() {
  const [restored] = useState(() => restoreMoEState(window.location.hash));
  const [state, setState] = useState(restored.state);
  const [notice, setNotice] = useState(restored.warning ?? '');
  const [playing, setPlaying] = useState(false);
  const [revision, setRevision] = useState(0);
  const [pulse, setPulse] = useState<ParallelPulse | null>(null);
  const [manualLink, setManualLink] = useState('');
  const [recallOpen, setRecallOpen] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(
    () => window.matchMedia('(prefers-reduced-motion: reduce)').matches,
  );
  const step = moeSteps[state.step];
  const hide = !state.view.explanations;
  const result = computeMoE(state);

  /** Any edit by the learner pauses playback; every number is recomputed from the new state. */
  function edit(next: MoEState, preservePrediction = false) {
    setPlaying(false);
    setPulse(null);
    if (!preservePrediction) setRevision((value) => value + 1);
    setState(next);
  }
  function jump(target: number) {
    setPlaying(false);
    setPulse(null);
    setState((s) => {
      const step = Math.max(0, Math.min(LAST_STEP, target));
      // Arriving at the expert-parallel diagram starts it from the routes.
      const stage = step === LAST_STEP && s.step !== LAST_STEP ? 0 : s.input.stage;
      return { ...s, step, input: { ...s.input, stage } };
    });
  }
  /** One stage forward or back in the step-6 diagram; only a single step forward is animated. */
  function moveStage(delta: number) {
    setPlaying(false);
    const stage = Math.max(0, Math.min(PARALLEL_STAGES.length - 1, state.input.stage + delta));
    if (stage === state.input.stage) return;
    setPulse(delta === 1 ? { id: Date.now(), stage } : null);
    setState((s) => ({ ...s, input: { ...s.input, stage } }));
  }
  function togglePlay() {
    if (!playing && moeAutoplayDone(state)) {
      setPulse(null);
      setState((s) => ({ ...s, step: 0 }));
    }
    setPlaying((p) => !p);
  }

  useEffect(() => {
    if (!playing) return;
    const delay = (state.step === LAST_STEP ? STAGE_DELAY : STEP_DELAY) / state.view.speed;
    const timer = window.setTimeout(() => {
      // Anything that changes other fields also stops play, so this state is still current.
      const next = autoplayMoE(state);
      if (!next) return setPlaying(false);
      setPulse(
        next.step === LAST_STEP && next.input.stage > 0
          ? { id: Date.now(), stage: next.input.stage }
          : null,
      );
      setState(next);
    }, delay);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, state.step, state.input.stage, state.view.speed]);
  useEffect(() => {
    if (moeAutoplayDone(state)) setPlaying(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [state.step, state.input.stage]);

  useEffect(() => {
    const pause = () => {
      if (document.hidden) setPlaying(false);
    };
    const restore = () => {
      const next = restoreMoEState(window.location.hash);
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
    const url = new URL(localePath('/moe'), window.location.origin);
    url.hash = serializeMoEState(state);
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
      active="moe"
      crumb={T('MoE 与专家并行')}
      indicator={T('浏览器内计算')}
      title={T('MoE 与专家并行')}
    >
      <section className="page-heading">
        <div>
          <div className="eyebrow">
            {Tx('原书导读 {#0} 第 30 章 {#1} 稀疏激活的计算链', <span>·</span>, <span>·</span>)}
          </div>
          <h1>{Tx('MoE：一个 token {#0}', <span>{T('怎样经过多个专家')}</span>)}</h1>
          <p>
            {T(
              'MoE 模型里有很多个“专家”网络，但每个 token 只会被送到其中几个。这里有 4 个 token、4 个专家，你可以一步步手算：Router 怎样打分、怎样选出 Top-K、结果怎样加权合并。改一改输入和 Top-K，看看谁被选中、哪些参数真的参与了计算，以及多张卡之间要传些什么。',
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

      <WhyIntro why={moeWhy} />
      <section className="lesson-panel moe-panel" aria-label={T('MoE 逐步实验')}>
        <div className="lesson-panel-heading">
          <div>
            <span className="lesson-eyebrow">{T('动手验证：只改专家的输出，会改变路由吗？')}</span>
            <h2>{T('先给专家打分、选出几个，让它们各自计算，最后按原来的 token 合并回去。')}</h2>
          </div>
          <span className="lesson-progress">
            {state.step + 1} / {MOE_STEP_COUNT}
          </span>
        </div>
        <div className="lesson-steps moe-steps" aria-label={T('MoE 步骤')}>
          {moeSteps.map((item, i) => (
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
        <MoEInputs state={state} onChange={edit} result={result} />
        <div className="lesson-columns moe-columns">
          <div className="diagram-panel">
            {state.step === LAST_STEP ? (
              <ExpertParallel
                state={state}
                result={result}
                pulse={pulse}
                reducedMotion={reducedMotion}
                onStage={moveStage}
              />
            ) : (
              <MoEDiagram state={state} result={result} />
            )}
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
            <MoEWidget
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
              disabled={state.step === MOE_STEP_COUNT - 1}
              onClick={() => jump(state.step + 1)}
            >
              {state.step === MOE_STEP_COUNT - 1
                ? T('已到最后一步')
                : T('下一步：{#0} →', moeSteps[state.step + 1].name)}
            </button>
          </div>
          <div>
            <button className="lesson-text-button" onClick={() => jump(0)}>
              {T('从头看')}
            </button>
            <button
              className="lesson-text-button"
              onClick={() => {
                setPlaying(false);
                setPulse(null);
                setState({ ...initialMoEState(), view: state.view });
                setRevision((value) => value + 1);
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
          <h2>{T('不看图，讲清一个 token 的 MoE 计算。')}</h2>
          <p>
            {T(
              'Router 和专家各自做什么？为什么 Top-2 要保留 token 身份？ 总参数、每 token 激活参数、专家负载和通信量分别在数什么？',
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
              '输入先乘 Router 权重，再沿专家轴做 Softmax。取分数最大的 K 个专家， 本例在选中集合内重新归一化门控。每个选中专家分别做两层 ReLU FFN， 用门值加权后按 token 身份求和。改变专家输出不改变这次前向的路由。 Top-K 只减少参与计算的专家；全部权重仍需存储。多个 token 可能集中到同一专家， 所以激活参数少也可能负载不均。专家并行把输入激活送往专家所在设备， 再把输出送回原 token 所在设备；本例不传输权重。',
            )}
          </p>
        )}
      </section>

      <RelatedNotes path="/moe" />
      <details className="details-panel source-panel">
        <summary>
          <span>{T('适用条件与来源')}</span>
          <span className="summary-hint">{T('简化假设 · 常见误区 · 参考文献')}</span>
        </summary>
        <div className="details-body">
          <p>
            {T(
              '教学配置：4 个 token、D = 2、4 个路由专家（可选 1 个共享专家），每个专家是中间维度 F = 3 的两层 ReLU FFN。行向量记法，忽略 batch 与偏置；只演示一个 MoE 子层的前向与辅助损失计算，不含反向训练。先沿全部专家做 Softmax，再取 Top-K 并在选中集合内重新归一化；设置容量上限时按 token 顺序接纳并丢弃溢出分支。',
            )}
          </p>
          <p>
            {T(
              '账本只统计本 MoE 子层。MAC 是一次乘加，未把 ReLU、Softmax、Top-K、门控合并计入矩阵乘加。 通信以每元素 4 B 计数，仅包含跨设备的输入与输出激活；忽略元数据、协议、集体通信算法、 带宽与延迟，不是 GPU 运行时间或显存实测。内部使用 float64，展示时才舍入，等价容差为 1e-12。',
            )}
          </p>
          <strong className="exp-notes-title">{T('与原书说法的对照')}</strong>
          <ul>
            {moeBookNotes.map((note) => (
              <li key={note}>
                <Rich text={note} />
              </li>
            ))}
          </ul>
          <strong className="exp-notes-title">{T('常见误区')}</strong>
          <ul>
            {moeMyths.map((myth) => (
              <li key={myth}>
                <Rich text={myth} />
              </li>
            ))}
          </ul>
          <ul>
            {moeSources.map((source) => (
              <li key={source.url}>
                <a href={source.url} target="_blank" rel="noreferrer">
                  {source.title} ↗
                </a>
              </li>
            ))}
          </ul>
          <p className="subtle">
            {Tx('来源核对日期：{#0}。图形与说明为本项目编写。', moeVerifiedDate)}
          </p>
        </div>
      </details>
    </AppShell>
  );
}
