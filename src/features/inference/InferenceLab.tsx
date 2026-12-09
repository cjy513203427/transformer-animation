import { useEffect, useMemo, useState } from 'react';
import { AppShell } from '../../components/AppShell';
import { RelatedNotes } from '../../components/RelatedNotes';
import { Formula } from '../../components/Formula';
import { LinkedCode } from '../../components/LinkedCode';
import { Rich } from '../../components/Tex';
import { INFERENCE_PY_CODE, INFERENCE_PY_HIGHLIGHTS } from '../../content/codeViews';
import { inferenceMyths, inferenceSources, inferenceSteps } from '../../content/inference';
import { chapterUrl } from '../../content/book';
import {
  generate,
  invalidatedByEdit,
  invalidatedByWindowSlide,
  MAX_DECODE_STEPS,
  paddedBatch,
  TOY_MODEL,
  trainingWithEditedInput,
} from '../../math/inference';
import {
  BATCH_PROMPTS,
  INFERENCE_STEP_COUNT,
  initialInferenceState,
  moveInferenceStep,
  PROMPT,
  restoreInferenceState,
  serializeInferenceState,
  TRAIN_SEQUENCE,
  type InferenceState,
} from '../../state/inference';
import { CacheDiagram } from './CacheDiagram';
import {
  BaselineWidget,
  CompareWidget,
  DecodeWidget,
  InvalidationWidget,
  EvictionWidget,
  PaddingWidget,
  PrefillWidget,
  QuantWidget,
  TrainingWidget,
} from './InferenceWidgets';
import { localePath, T } from '../../i18n';
import { Tx } from '../../i18n/jsx';
import '../../styles/lesson.css';
import '../../styles/attention-diagram.css';
import '../../styles/experiment.css';
import '../../styles/inference.css';
import '../../styles/editorial.css';

/** Scenes whose widget is driven by the number of Decode steps. */
const DECODE_SCENES = new Set([1, 3, 4]);

export default function InferenceLab() {
  const [restored] = useState(() => restoreInferenceState(window.location.hash));
  const [state, setState] = useState(restored.state);
  const [notice, setNotice] = useState(restored.warning ?? '');
  const [playing, setPlaying] = useState(false);
  const [decodePlaying, setDecodePlaying] = useState(false);
  const [revealed, setRevealed] = useState(false);
  const [manualLink, setManualLink] = useState('');
  const [recallOpen, setRecallOpen] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(
    () => window.matchMedia('(prefers-reduced-motion: reduce)').matches,
  );
  const step = inferenceSteps[state.step];
  const hide = !state.view.explanations;

  // Every number on the page is rebuilt from the state; nothing is carried over between edits.
  const generation = useMemo(
    () => generate(TOY_MODEL, PROMPT, state.decode.steps),
    [state.decode.steps],
  );
  // The cache after the shown Decode steps holds the prompt plus every token fed so far.
  const cachedIds = useMemo(
    () => generation.tokens.slice(0, PROMPT.length + state.decode.steps),
    [generation, state.decode.steps],
  );
  const { mode, pos, token } = state.cache;
  const flags = useMemo(
    () =>
      mode === 'edit'
        ? invalidatedByEdit(TOY_MODEL, cachedIds, pos, token)
        : invalidatedByWindowSlide(TOY_MODEL, cachedIds),
    [cachedIds, mode, pos, token],
  );
  const padding = useMemo(() => paddedBatch(TOY_MODEL, BATCH_PROMPTS, state.pad), [state.pad]);
  const training = useMemo(() => {
    const { pos: editPos, token: editToken, applied } = state.train;
    return {
      inputs: TRAIN_SEQUENCE.slice(0, -1).map((id, i) =>
        applied && i === editPos ? editToken : id,
      ),
      targets: TRAIN_SEQUENCE.slice(1),
      changedRows: trainingWithEditedInput(TOY_MODEL, TRAIN_SEQUENCE, editPos, editToken)
        .changedRows,
      applied,
    };
  }, [state.train]);

  function stopAll() {
    setPlaying(false);
    setDecodePlaying(false);
  }
  /** Any edit by the learner pauses both timelines, then rebuilds from the new inputs. */
  function edit(next: InferenceState) {
    stopAll();
    if (
      next.cache.mode !== state.cache.mode ||
      next.cache.pos !== state.cache.pos ||
      next.cache.token !== state.cache.token ||
      next.decode.steps !== state.decode.steps
    )
      setRevealed(false);
    setState(next);
  }
  function jump(target: number) {
    stopAll();
    setState((s) => ({ ...s, step: Math.max(0, Math.min(INFERENCE_STEP_COUNT - 1, target)) }));
  }
  function toggleStepPlay() {
    setDecodePlaying(false);
    if (!playing && state.step === INFERENCE_STEP_COUNT - 1) setState((s) => ({ ...s, step: 0 }));
    setPlaying((p) => !p);
  }
  function toggleDecodePlay() {
    setPlaying(false);
    if (!decodePlaying && state.decode.steps >= MAX_DECODE_STEPS) {
      setRevealed(false);
      setState((s) => ({ ...s, decode: { steps: 1 } }));
    }
    setDecodePlaying((p) => !p);
  }

  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(
      () => setState((s) => moveInferenceStep(s, 1)),
      8000 / state.view.speed,
    );
    return () => window.clearInterval(timer);
  }, [playing, state.view.speed]);
  useEffect(() => {
    if (state.step === INFERENCE_STEP_COUNT - 1) setPlaying(false);
  }, [state.step]);

  useEffect(() => {
    if (!decodePlaying) return;
    const timer = window.setInterval(() => {
      setRevealed(false);
      setState((s) =>
        s.decode.steps < MAX_DECODE_STEPS ? { ...s, decode: { steps: s.decode.steps + 1 } } : s,
      );
    }, 1400 / state.view.speed);
    return () => window.clearInterval(timer);
  }, [decodePlaying, state.view.speed]);
  useEffect(() => {
    // Stop on the last step instead of looping, so the final frame stays readable.
    if (decodePlaying && state.decode.steps >= MAX_DECODE_STEPS) setDecodePlaying(false);
  }, [decodePlaying, state.decode.steps]);

  useEffect(() => {
    const pause = () => {
      if (document.hidden) stopAll();
    };
    const restore = () => {
      const next = restoreInferenceState(window.location.hash);
      stopAll();
      setState(next.state);
      setRevealed(false);
      setRecallOpen(false);
      setManualLink('');
      setNotice(next.warning ?? T('已从链接恢复实验。'));
    };
    const media = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onMotion = () => {
      setReducedMotion(media.matches);
      stopAll();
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
    const url = new URL(localePath('/inference-cache'), window.location.origin);
    url.hash = serializeInferenceState(state);
    try {
      await navigator.clipboard.writeText(url.href);
      setManualLink('');
      setNotice(T('已复制当前实验状态的链接。'));
    } catch {
      setManualLink(url.href);
      setNotice(T('浏览器未允许剪贴板访问，请从下方选择并复制链接。'));
    }
  }

  const widgetProps = { state, onChange: edit, generation };
  const widget = [
    <TrainingWidget key="train" state={state} onChange={edit} />,
    <BaselineWidget key="baseline" {...widgetProps} />,
    <PrefillWidget key="prefill" generation={generation} />,
    <DecodeWidget key="decode" {...widgetProps} />,
    <CompareWidget key="compare" {...widgetProps} />,
    <InvalidationWidget
      key="invalid"
      state={state}
      onChange={edit}
      ids={cachedIds}
      flags={flags}
      revealed={revealed}
      onReveal={() => {
        stopAll();
        setRevealed(true);
      }}
    />,
    <PaddingWidget key="padding" state={state} onChange={edit} rows={padding} />,
    <EvictionWidget key="evict" state={state} onChange={edit} />,
    <QuantWidget key="quant" state={state} onChange={edit} />,
  ][state.step];

  return (
    <AppShell
      active="inference"
      crumb={T('训练、生成与缓存')}
      indicator={T('浏览器内计算')}
      title={T('训练、生成与缓存')}
    >
      <section className="page-heading">
        <div>
          <div className="eyebrow">{Tx('原书导读 {#0} 第 2、16、22 章', <span>·</span>)}</div>
          <h1>{Tx('训练、生成与缓存：哪些结果{#0}', <span>{T('可以复用')}</span>)}</h1>
          <p>
            {T(
              '训练时整句话都已知，模型可以一次算出所有位置；真正生成时，却只能一个词一个词地往外出。这一页用一个两层的小模型把两种情况放在一起看：先用 Prefill 读入提示，再一步一个 Decode，看看 KV 缓存怎样省掉重复的计算；最后把长短不同的提示放进同一批，看补齐用的 PAD 怎样处理才不会改变结果。',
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

      <section className="lesson-panel inf-panel" aria-label={T('训练、生成与缓存逐步实验')}>
        <div className="lesson-panel-heading">
          <div>
            <span className="lesson-eyebrow">
              {T('这一页想弄明白：哪些计算必须做，哪些可以复用')}
            </span>
            <h2>{T('从训练到生成，跟着一个两层小模型，把每一笔计算都记下来。')}</h2>
          </div>
          <span className="lesson-progress">
            {state.step + 1} / {INFERENCE_STEP_COUNT}
          </span>
        </div>
        <div className="lesson-steps inf-steps" aria-label={T('训练与缓存步骤')}>
          {inferenceSteps.map((item, i) => (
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
        <div className="lesson-columns inf-columns">
          <div className="diagram-panel">
            <CacheDiagram
              step={state.step}
              generation={generation}
              decodeSteps={state.decode.steps}
              training={training}
              invalidation={{ mode, ids: cachedIds, flags, revealed }}
              padding={padding}
              evict={state.evict}
              quant={state.quant}
            />
            {DECODE_SCENES.has(state.step) && (
              <button
                className="button secondary inf-play"
                aria-label={decodePlaying ? T('暂停逐步 Decode') : T('播放逐步 Decode')}
                onClick={toggleDecodePlay}
              >
                {decodePlaying ? T('Ⅱ 暂停') : T('▶ 逐步 Decode')}
              </button>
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
            {widget}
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
            <LinkedCode spec={INFERENCE_PY_CODE} highlight={INFERENCE_PY_HIGHLIGHTS[state.step]} />
            <a
              className="lesson-source"
              href={chapterUrl(step.chapter[1])}
              target="_blank"
              rel="noreferrer"
            >
              {Tx('对应原书：{#0} ↗', step.chapter[0])}
            </a>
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
              disabled={state.step === INFERENCE_STEP_COUNT - 1}
              onClick={() => jump(state.step + 1)}
            >
              {state.step === INFERENCE_STEP_COUNT - 1
                ? T('已到最后一步')
                : T('下一步：{#0} →', inferenceSteps[state.step + 1].name)}
            </button>
          </div>
          <div>
            <button className="lesson-text-button" onClick={() => jump(0)}>
              {T('从头看')}
            </button>
            <button
              className="lesson-text-button"
              onClick={() => {
                stopAll();
                setRevealed(false);
                setState({ ...initialInferenceState(), view: state.view });
                setNotice(T('已恢复默认示例。'));
              }}
            >
              {T('恢复默认示例')}
            </button>
            <button
              className="lesson-text-button"
              aria-label={playing ? T('暂停自动逐步') : T('播放自动逐步')}
              onClick={toggleStepPlay}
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
            {T('已遵循减少动态效果偏好；表格与缓存格子直接切换，不做过渡动画。')}
          </p>
        )}
      </section>

      <section className="recall-card">
        <div>
          <span className="section-kicker">{T('离开之前 · 试着复述')}</span>
          <h2>{T('不看图，讲清楚训练、Prefill、Decode 各算什么。')}</h2>
          <p>
            {T(
              '再解释：训练为什么能一次算所有位置，又不会偷看答案？缓存里存什么，为什么不存 Q？改动一个提示 token 之后，哪些缓存要重算？把长短不同的提示放进一批时，PAD 要怎样处理？缓存装不下时，丢掉条目和降低位数各会带来什么变化？',
            )}
          </p>
        </div>
        <button
          className="button secondary"
          aria-expanded={recallOpen}
          onClick={() => {
            setRecallOpen((v) => !v);
            setState((s) => ({ ...s, view: { ...s.view, explanations: false } }));
          }}
        >
          {recallOpen ? T('收起参考解释') : T('查看参考解释')}
        </button>
        {recallOpen && (
          <p className="recall-answer">
            {T(
              '训练时整条序列已知，把它错开一位当作目标；因果 Mask 保证第 t 行只读 x0…xt，所以一次前向就得到所有位置的预测和 loss。推理时下一个输入要等这一步的输出，只能一步一个。Prefill 并行处理提示，把每层每个位置的 K、V 写进缓存；之后每次 Decode 只为新 token 算 Q、K、V，把 K、V 追加进缓存，用新 Q 读全部历史。旧 Q 的输出早已算完，所以不存 Q。缓存与重算的结果相同，省掉的是重复的投影与打分。改动第 j 个 token，第 1 层只有位置 j 失效，更高层从 j 起都要重算；位置编号整体平移时，旧条目都不能直接复用。批量推理时短的提示用 PAD 补齐：PAD 所在的 Key 在 Softmax 前设为 −∞，位置编号从真实 token 起算，下一个词从每行最后一个真实 token 读；左侧补齐让这一格总在最后一列。缓存装不下时可以淘汰条目：新 Query 只在留下的位置里做 Softmax，结果不再与完整缓存相同；丢掉吸走大量注意力的开头位置，整行权重都会重新分配。也可以量化：每个数用更少的位，每组另存 scale 和 zero；K 的离群值集中在少数通道，所以 K 按通道分组误差更小。',
            )}
          </p>
        )}
      </section>

      <RelatedNotes path="/inference-cache" />
      <details className="details-panel source-panel">
        <summary>
          <span>{T('适用条件与来源')}</span>
          <span className="summary-hint">{T('简化假设 · 常见误区 · 参考文献')}</span>
        </summary>
        <div className="details-body">
          <p>
            {T(
              '所有数值由浏览器实时计算。玩具模型：词表 a–f 六个符号（没有语义），2 层单头 Attention， d = 2，加法正弦位置编码，每层只有 Attention 与残差（省略 W_O、FFN、LayerNorm、偏置与 Dropout），输出头复用嵌入表，贪心解码。权重是固定教学数字，不是训练好的模型；训练一步只算前向和 loss，不做反向传播与参数更新。缓存与重算的比较使用同一提示、权重、位置编号、Mask 与运行模式，容差 1e-12。',
            )}
          </p>
          <p>
            {Tx(
              '工作量只统计 Attention 的 K/V 投影与 Q·K 打分，用来说明哪些计算被跳过，不代表真实 GPU 上的耗时。 缓存本身占用显存：第 22 章用 Llama 2 7B 手算了每个 token 的缓存字节数；字节公式与 MHA、GQA、MLA 的对照见 {#0}实验。',
              <a href={localePath('/kv-architectures')}>{T('KV 架构对照')}</a>,
            )}
          </p>
          <p>
            {T(
              'Padding 一步：批里是提示 a b c 与 e e。PAD 不在词表里，它的嵌入取零向量（教学设定）；真实模型里 PAD 的向量可以是任何值，只能靠 Mask 排除。同一批的各行互不读取，所以逐行计算；每个真实 token 的最终隐藏状态与单独计算比较，容差 1e-12。“位置按格子序号”是常见的错误设置，用来对照。',
            )}
          </p>
          <p>
            {T(
              '淘汰与量化两步不用上面的 2 层模型，而是单独一个注意力头：16 个历史位置，d = 4，数字为固定教学设定。位置 0 被构造成吸走大量注意力（模拟 attention sink），K 的第 2 通道被构造成离群通道（模拟 KIVI 的观察），都不是从真实模型测得。输出偏差只说明本例的趋势，不代表真实模型的精度损失。',
            )}
          </p>
          <p>
            {T(
              '与原书的对照：中文版 16.5 用右侧补齐，并在最后一个真实位置读下一个词；英文版 16.5 改用左侧补齐，让每一行的最后一列都是真实 token。两种做法在本页都能核对。中文版的例子写两句分别有 15 个和 6 个 token，却只补了 5 个 <pad>，按这两个数应补 9 个；本页以实际计算的格子为准。',
            )}
          </p>
          <strong className="exp-notes-title">{T('常见误区')}</strong>
          <ul>
            {inferenceMyths.map((myth) => (
              <li key={myth}>
                <Rich text={myth} />
              </li>
            ))}
          </ul>
          <ul>
            {inferenceSources.map((source) => (
              <li key={source.url}>
                <a href={source.url} target="_blank" rel="noreferrer">
                  {source.title} ↗
                </a>
              </li>
            ))}
          </ul>
          <p className="subtle">
            {T(
              '来源核对日期：2026-11-07；Padding 一步 2026-12-08（原书中英文版第 16.5 节、Hugging Face LLM 教程）；淘汰与量化两步 2026-12-08（原书第 22.8 节、StreamingLLM、H2O、KIVI 论文）。图形与说明为本项目编写。',
            )}
          </p>
        </div>
      </details>
    </AppShell>
  );
}
