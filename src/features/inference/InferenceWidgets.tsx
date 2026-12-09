import { useState } from 'react';
import {
  Prediction as SharedPrediction,
  PredictionResult as SharedResult,
  Segment,
} from '../../components/Controls';
import { Tex } from '../../components/Tex';
import { formatNumber as fmt } from '../../math/attention';
import {
  greedyToken,
  MAX_DECODE_STEPS,
  NUM_LAYERS,
  TOY_MODEL,
  trainingRows,
  trainingWithEditedInput,
  VOCAB,
  type BatchRowResult,
  type Generation,
  type Slot,
} from '../../math/inference';
import { BATCH_PROMPTS, PROMPT, TRAIN_SEQUENCE, type InferenceState } from '../../state/inference';
import {
  AXES,
  BITS,
  BUDGETS,
  cacheHistory,
  evictionReports,
  fullBits,
  HISTORY,
  POLICIES,
  quantizeMatrix,
  quantReports,
  type Axis,
  type Policy,
} from '../../math/cacheBudget';
import { axisName, policyName } from './cacheLabels';
import { LOCALE, T } from '../../i18n';
import { Tx } from '../../i18n/jsx';

const name = (id: number) => VOCAB[id];
const vec = (values: number[]) => `[${values.map((v) => fmt(v)).join(', ')}]`;
const pct = (p: number) => `${(p * 100).toFixed(1)}%`;
const list = (indices: number[]) => (indices.length ? indices.join(T('、')) : T('无'));
const diffText = (value: number) => (value === 0 ? '0' : value.toExponential(1));

interface WidgetProps {
  state: InferenceState;
  onChange: (next: InferenceState) => void;
}

function Tokens({
  ids,
  label,
  from = 0,
  highlight,
}: {
  ids: number[];
  label: string;
  from?: number;
  highlight?: number;
}) {
  return (
    <div className="exp-tokens" role="group" aria-label={label}>
      <span className="exp-tokens-label">{label}</span>
      {ids.map((id, i) => (
        <span key={i} className={`exp-chip ${highlight === from + i ? 'exp-chip-on' : ''}`}>
          <small>{from + i}</small>
          {name(id)}
        </span>
      ))}
    </div>
  );
}

// ---------------------------------------------------------------- predictions

type Spread = 'only' | 'after' | 'all';
const SPREAD_LABEL: Record<Spread, string> = {
  only: T('只有被改的这一个位置'),
  after: T('被改的位置及之后'),
  all: T('所有位置'),
};
/** Does the predicted pattern match the computed changed/unchanged flags exactly? */
function predictionHolds(choice: Spread, changed: boolean[], pos: number): boolean {
  return changed.every(
    (flag, i) => flag === (choice === 'only' ? i === pos : choice === 'after' ? i >= pos : true),
  );
}

const SPREAD_OPTIONS = (['only', 'after', 'all'] as const).map((value) => ({
  value,
  label: SPREAD_LABEL[value],
}));

function Prediction({
  question,
  choice,
  onChoose,
}: {
  question: string;
  choice: Spread | null;
  onChoose: (choice: Spread) => void;
}) {
  return (
    <SharedPrediction
      question={question}
      options={SPREAD_OPTIONS}
      choice={choice}
      onChoose={onChoose}
    />
  );
}

function PredictionResult({ choice, holds }: { choice: Spread | null; holds: boolean }) {
  return <SharedResult label={choice && SPREAD_LABEL[choice]} holds={holds} />;
}

// ---------------------------------------------------------------- shared controls

function DecodeSlider({ state, onChange, label }: WidgetProps & { label: string }) {
  return (
    <label className="exp-range">
      <span>{label}</span>
      <input
        type="range"
        min={1}
        max={MAX_DECODE_STEPS}
        value={state.decode.steps}
        aria-label={label}
        onChange={(e) => onChange({ ...state, decode: { steps: Number(e.target.value) } })}
      />
      <output>{state.decode.steps}</output>
    </label>
  );
}

function GeneratedText({
  generation,
  decodeSteps,
}: {
  generation: Generation;
  decodeSteps: number;
}) {
  return (
    <div className="exp-stack">
      <Tokens ids={PROMPT} label={T('提示')} />
      <Tokens
        ids={generation.tokens.slice(PROMPT.length, PROMPT.length + decodeSteps + 1)}
        label={T('生成')}
        from={PROMPT.length}
      />
    </div>
  );
}

// ---------------------------------------------------------------- 1 训练并行

export function TrainingWidget({ state, onChange }: WidgetProps) {
  const [choice, setChoice] = useState<Spread | null>(null);
  const { pos, token, applied } = state.train;
  const base = trainingRows(TOY_MODEL, TRAIN_SEQUENCE);
  const edited = trainingWithEditedInput(TOY_MODEL, TRAIN_SEQUENCE, pos, token);
  const rows = applied ? edited.rows : base;
  const changed = applied ? edited.changedRows : base.map(() => false);
  const mean = rows.reduce((sum, row) => sum + row.loss, 0) / rows.length;
  const changedRows = edited.changedRows.flatMap((flag, i) => (flag ? [i] : []));
  const sameRows = edited.changedRows.flatMap((flag, i) => (flag ? [] : [i]));
  const noChange = TRAIN_SEQUENCE[pos] === token;
  const setTrain = (patch: Partial<InferenceState['train']>) => {
    setChoice(null);
    onChange({ ...state, train: { ...state.train, applied: false, ...patch } });
  };

  return (
    <div className="exp-widget">
      <div className="exp-stack">
        <Tokens ids={TRAIN_SEQUENCE.slice(0, -1)} label={T('输入 x')} />
        <Tokens ids={TRAIN_SEQUENCE.slice(1)} label={T('目标 y')} />
        <p className="exp-caption">
          {T('同一条已知序列错开一位：第 t 个输入的目标，就是第 t + 1 个 token。')}
        </p>
      </div>
      <div className="exp-table-wrap">
        <table className="exp-table" aria-label={T('每个位置的预测与 loss')}>
          <thead>
            <tr>
              <th>{T('行 t')}</th>
              <th>{T('输入')}</th>
              <th>{T('能读到的输入')}</th>
              <th>{T('目标')}</th>
              <th>{T('p(目标)')}</th>
              <th>loss</th>
              {applied && <th>{T('输出分布')}</th>}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, t) => (
              <tr key={t} className={changed[t] ? 'exp-changed' : undefined}>
                <th scope="row">{t}</th>
                <td>{name(row.input)}</td>
                <td>{row.visible.map((i) => name(rows[i].input)).join(' ')}</td>
                <td>{name(row.target)}</td>
                <td>{pct(row.targetProb)}</td>
                <td>{fmt(row.loss)}</td>
                {applied && <td>{changed[t] ? T('已变') : T('逐位不变')}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="exp-caption">
        {Tx(
          '平均 loss = {#0}。权重是固定教学数字，没有训练过，概率大小本身没有意义；要看的是每一行用到了哪些输入。',
          fmt(mean),
        )}
      </p>

      <div className="exp-experiment">
        <strong>{T('反事实：只改一个输入，目标不动')}</strong>
        <Segment
          label={T('改哪个输入')}
          options={[0, 1, 2, 3]}
          value={pos}
          onSelect={(value) => setTrain({ pos: value })}
          render={(option) => `x${option}`}
        />
        <Segment
          label={T('换成')}
          options={VOCAB.map((_, i) => i)}
          value={token}
          onSelect={(value) => setTrain({ token: value })}
          render={name}
        />
        <Prediction
          question={T('把 x{#0} 换成 {#1}，哪些行的输出分布会变？', pos, name(token))}
          choice={choice}
          onChoose={setChoice}
        />
        <div className="exp-actions">
          <button
            className="button primary"
            disabled={applied}
            onClick={() => onChange({ ...state, train: { ...state.train, applied: true } })}
          >
            {T('应用改动并核对 →')}
          </button>
          {applied && (
            <button className="button secondary" onClick={() => setTrain({})}>
              {T('撤销改动')}
            </button>
          )}
        </div>
        {applied && (
          <p className="exp-verdict ok" role="status">
            {noChange ? (
              T('x{#0} 本来就是 {#1}，没有任何改动。', pos, name(token))
            ) : (
              <>
                {Tx(
                  '输出分布逐位不变的行：{#0}；发生变化的行：{#1}。',
                  list(sameRows),
                  list(changedRows),
                )}
                <PredictionResult
                  choice={choice}
                  holds={choice ? predictionHolds(choice, edited.changedRows, pos) : false}
                />
              </>
            )}
          </p>
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- 2 无缓存基线

export function BaselineWidget({
  state,
  onChange,
  generation,
}: WidgetProps & { generation: Generation }) {
  const passes = [generation.prefill, ...generation.steps.map((s) => s.recompute)];
  const produced = [generation.first, ...generation.steps.map((s) => s.produced)];
  /** Largest difference between this pass and the previous one over the rows both computed. */
  const repeatDiff = (s: number) => {
    let max = 0;
    passes[s].layers.forEach((layer, l) =>
      passes[s - 1].layers[l].output.forEach((row, i) =>
        row.forEach((value, d) => {
          max = Math.max(max, Math.abs(value - layer.output[i][d]));
        }),
      ),
    );
    return max;
  };
  const worst = Math.max(...passes.slice(1).map((_, i) => repeatDiff(i + 1)));
  return (
    <div className="exp-widget">
      <DecodeSlider state={state} onChange={onChange} label={T('生成步数')} />
      <GeneratedText generation={generation} decodeSteps={state.decode.steps} />
      <div className="exp-table-wrap">
        <table className="exp-table" aria-label={T('不用缓存时每一步的工作')}>
          <thead>
            <tr>
              <th>{T('步骤')}</th>
              <th>{T('序列长度')}</th>
              <th>{T('重算的行')}</th>
              <th>{T('用到的行')}</th>
              <th>{T('与上一步重复（最大差）')}</th>
              <th>{T('选出')}</th>
            </tr>
          </thead>
          <tbody>
            {passes.map((pass, s) => {
              const n = pass.hidden.length;
              return (
                <tr key={s}>
                  <th scope="row">{s === 0 ? T('第一次前向') : T('第 {#0} 步', s)}</th>
                  <td>{n}</td>
                  <td>{n}</td>
                  <td>{Tx('1（第 {#0} 行）', n - 1)}</td>
                  <td>{s === 0 ? '—' : T('{#0} 行（{#1}）', n - 1, diffText(repeatDiff(s)))}</td>
                  <td>{name(produced[s])}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="exp-verdict ok" role="status">
        {Tx(
          '每一步重算出的旧行，与上一步的结果相比，两层输出的最大差为 {#0}。真正新的只有最后一行。',
          diffText(worst),
        )}
      </p>
    </div>
  );
}

// ---------------------------------------------------------------- 3 Prefill

export function PrefillWidget({ generation }: { generation: Generation }) {
  const last = generation.prefill.probs[PROMPT.length - 1];
  return (
    <div className="exp-widget">
      <Tokens ids={PROMPT} label={T('提示')} />
      <p className="exp-caption">
        {T('3 个位置在一次因果前向里并行计算；每一层都把各位置的 K、V 写进缓存。')}
      </p>
      {generation.prefill.layers.map((layer, l) => (
        <div className="exp-table-wrap" key={l}>
          <table className="exp-table" aria-label={T('第 {#0} 层写入缓存的 K、V', l + 1)}>
            <caption>
              {Tx(
                '第 {#0} 层写入缓存（这一层的输入是{#1}）',
                l + 1,
                l === 0 ? T('词嵌入 + 位置编码') : T('第 1 层的输出'),
              )}
            </caption>
            <thead>
              <tr>
                <th>{T('位置')}</th>
                <th>token</th>
                <th>K</th>
                <th>V</th>
              </tr>
            </thead>
            <tbody>
              {PROMPT.map((id, p) => (
                <tr key={p}>
                  <th scope="row">{p}</th>
                  <td>{name(id)}</td>
                  <td>{vec(layer.k[p])}</td>
                  <td>{vec(layer.v[p])}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ))}
      <div className="exp-bars" role="group" aria-label={T('最后一个提示位置的输出分布')}>
        <strong>
          {Tx('只用最后一个位置（pos {#0}）的分布选第一个新 token', PROMPT.length - 1)}
        </strong>
        {last.map((p, id) => (
          <div key={id} className={id === generation.first ? 'exp-bar exp-bar-on' : 'exp-bar'}>
            <span>{name(id)}</span>
            <i style={{ width: `${Math.max(1, p * 100)}%` }} />
            <em>{pct(p)}</em>
          </div>
        ))}
      </div>
      <p className="exp-verdict ok" role="status">
        {Tx(
          '贪心选概率最大的：第一个新 token 是 {#0}。它还没有 K、V，要等下一次 Decode 把它喂进去才会算。',
          name(generation.first),
        )}
      </p>
    </div>
  );
}

// ---------------------------------------------------------------- 4 Decode 一步

export function DecodeWidget({
  state,
  onChange,
  generation,
}: WidgetProps & { generation: Generation }) {
  const step = generation.steps[state.decode.steps - 1];
  const { decode } = step;
  return (
    <div className="exp-widget">
      <DecodeSlider state={state} onChange={onChange} label={T('看第几次 Decode')} />
      <p className="exp-caption">
        {Tx(
          '这一步喂入 {#0}（位置 {#1}）。缓存里已有 {#2} 个位置；每层只为新 token 算一组 {#3}。',
          <strong>{name(step.input)}</strong>,
          decode.position,
          decode.position,
          <Tex tex="q,\ k,\ v" />,
        )}
      </p>
      {decode.layers.map((layer, l) => (
        <div className="exp-table-wrap" key={l}>
          <table className="exp-table" aria-label={T('第 {#0} 层：新 Query 读缓存', l + 1)}>
            <caption>
              {Tx(
                '第 {#0} 层新算：{#1} = {#2}，{#3} = {#4}，{#5} = {#6}',
                l + 1,
                <Tex tex="q" />,
                vec(layer.q),
                <Tex tex="k" />,
                vec(layer.k),
                <Tex tex="v" />,
                vec(layer.v),
              )}
            </caption>
            <thead>
              <tr>
                <th>{T('位置')}</th>
                <th>token</th>
                <th>{T('K、V 的来源')}</th>
                <th>
                  <Tex tex="q\cdot k/\sqrt{2}" />
                </th>
                <th>{T('权重')}</th>
              </tr>
            </thead>
            <tbody>
              {layer.weights.map((w, p) => (
                <tr key={p} className={p === decode.position ? 'exp-new-row' : undefined}>
                  <th scope="row">{p}</th>
                  <td>{name(generation.tokens[p])}</td>
                  <td>{p === decode.position ? T('本步新算') : T('读缓存')}</td>
                  <td>{fmt(layer.scores[p])}</td>
                  <td>{pct(w)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ))}
      <p className="exp-verdict ok" role="status">
        {Tx(
          '本步每层：新算 1 组 Q/K/V，从缓存读 {#0} 组 K/V，打分 {#1} 次。输出分布选出 {#2}（{#3}）。',
          decode.position,
          decode.position + 1,
          name(step.produced),
          pct(decode.probs[step.produced]),
        )}
      </p>
    </div>
  );
}

// ---------------------------------------------------------------- 5 缓存对照重算

export function CompareWidget({
  state,
  onChange,
  generation,
}: WidgetProps & { generation: Generation }) {
  const prefill = generation.prefill.work;
  const totals = generation.steps.reduce(
    (sum, s) => ({
      recomputeKV: sum.recomputeKV + s.recompute.work.kvProjections,
      cacheKV: sum.cacheKV + s.decode.work.kvProjections,
      recomputeScores: sum.recomputeScores + s.recompute.work.scorePairs,
      cacheScores: sum.cacheScores + s.decode.work.scorePairs,
    }),
    { recomputeKV: 0, cacheKV: 0, recomputeScores: 0, cacheScores: 0 },
  );
  const maxDiff = Math.max(...generation.steps.map((s) => s.logitsDiff));
  const sameTokens = generation.steps.every((s) => {
    const row = s.recompute.probs[s.recompute.probs.length - 1];
    return row.indexOf(Math.max(...row)) === s.produced;
  });
  return (
    <div className="exp-widget">
      <DecodeSlider state={state} onChange={onChange} label={T('Decode 步数')} />
      <div className="exp-table-wrap">
        <table className="exp-table" aria-label={T('缓存与重算的工作量对照')}>
          <thead>
            <tr>
              <th rowSpan={2}>{T('步骤')}</th>
              <th rowSpan={2}>{T('长度')}</th>
              <th colSpan={2}>{T('K/V 投影')}</th>
              <th colSpan={2}>{T('打分次数')}</th>
              <th rowSpan={2}>{T('logits 最大差')}</th>
            </tr>
            <tr>
              <th>{T('重算')}</th>
              <th>{T('缓存')}</th>
              <th>{T('重算')}</th>
              <th>{T('缓存')}</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">{T('Prefill（相同）')}</th>
              <td>{PROMPT.length}</td>
              <td>{prefill.kvProjections}</td>
              <td>{prefill.kvProjections}</td>
              <td>{prefill.scorePairs}</td>
              <td>{prefill.scorePairs}</td>
              <td>—</td>
            </tr>
            {generation.steps.map((s, i) => (
              <tr key={i}>
                <th scope="row">Decode {i + 1}</th>
                <td>{s.recompute.hidden.length}</td>
                <td>{s.recompute.work.kvProjections}</td>
                <td>{s.decode.work.kvProjections}</td>
                <td>{s.recompute.work.scorePairs}</td>
                <td>{s.decode.work.scorePairs}</td>
                <td>{diffText(s.logitsDiff)}</td>
              </tr>
            ))}
            <tr className="exp-total">
              <th scope="row">{T('Decode 合计')}</th>
              <td>—</td>
              <td>{totals.recomputeKV}</td>
              <td>{totals.cacheKV}</td>
              <td>{totals.recomputeScores}</td>
              <td>{totals.cacheScores}</td>
              <td>{diffText(maxDiff)}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="exp-verdict ok" role="status">
        {Tx(
          '{#0} 步里两条路线{#1}，logits 最大差为 {#2}（容差 1e-12）。',
          state.decode.steps,
          sameTokens ? T('选出的 token 完全相同') : T('选出的 token 不同'),
          diffText(maxDiff),
        )}
      </p>
      <p className="exp-caption">
        {Tx(
          'K/V 投影按“位置 × 层”计数。计数来自本页实现里实际执行的操作，并与公式 {#0}、{#1} 核对过（{#2} 层、单头）。只统计 Attention 的 K/V 投影与打分，不含 FFN、输出头和读写内存，也不是实测时间。',
          <Tex tex="L\cdot n" />,
          <Tex tex="L\cdot n(n+1)/2" />,
          NUM_LAYERS,
        )}
      </p>
    </div>
  );
}

// ---------------------------------------------------------------- 6 缓存失效

export function InvalidationWidget({
  state,
  onChange,
  ids,
  flags,
  revealed,
  onReveal,
}: WidgetProps & {
  ids: number[];
  flags: (boolean | null)[][];
  revealed: boolean;
  onReveal: () => void;
}) {
  const [choice, setChoice] = useState<Spread | null>(null);
  const { mode, pos, token } = state.cache;
  const set = (patch: Partial<InferenceState['cache']>) => {
    setChoice(null);
    onChange({ ...state, cache: { ...state.cache, ...patch } });
  };
  const staleAt = (layer: number) => flags[layer].flatMap((flag, p) => (flag ? [p] : []));
  const noChange = mode === 'edit' && ids[pos] === token;
  // Compare the prediction with layer 2. After a slide the dropped column is not a cache entry.
  const upper = flags[NUM_LAYERS - 1];
  const holds = (option: Spread) =>
    mode === 'edit'
      ? predictionHolds(option, upper.map(Boolean), pos)
      : predictionHolds(option, upper.slice(1).map(Boolean), 0);

  return (
    <div className="exp-widget">
      <Segment
        label={T('改动方式')}
        options={['edit', 'slide'] as const}
        value={mode}
        onSelect={(value) => set({ mode: value })}
        render={(option) => (option === 'edit' ? T('改一个提示 token') : T('滑动窗口'))}
      />
      {mode === 'edit' ? (
        <>
          <Segment
            label={T('改哪个位置')}
            options={[0, 1, 2]}
            value={pos}
            onSelect={(value) => set({ pos: value })}
            render={(option) => `pos ${option}`}
          />
          <Segment
            label={T('换成')}
            options={VOCAB.map((_, i) => i)}
            value={token}
            onSelect={(value) => set({ token: value })}
            render={name}
          />
          <div className="exp-stack">
            <Tokens ids={ids} label={T('原序列')} highlight={pos} />
            <Tokens
              ids={ids.map((id, i) => (i === pos ? token : id))}
              label={T('改动后')}
              highlight={pos}
            />
          </div>
        </>
      ) : (
        <div className="exp-stack">
          <Tokens ids={ids} label={T('原序列')} />
          <Tokens ids={ids.slice(1)} label={T('窗口右移')} />
          <p className="exp-caption">
            {T('丢掉最早的 token。后面的 token 不变，位置编号都减了 1。')}
          </p>
        </div>
      )}
      <Prediction
        question={T('第 2 层哪些位置的缓存会失效？')}
        choice={choice}
        onChoose={setChoice}
      />
      <div className="exp-actions">
        <button className="button primary" disabled={revealed} onClick={onReveal}>
          {T('重算并核对 →')}
        </button>
      </div>
      {revealed && (
        <p className="exp-verdict ok" role="status">
          {noChange ? (
            T('pos {#0} 本来就是 {#1}，所有条目都可以复用。', pos, name(token))
          ) : (
            <>
              {Tx(
                '{#0}第 1 层失效的位置：{#1}；第 2 层失效的位置：{#2}。{#3}',
                mode === 'slide' && T('按原位置编号，'),
                list(staleAt(0)),
                list(staleAt(1)),
                mode === 'slide' && T('位置编号整体变了，加法位置编码下旧条目都要重算。'),
              )}
              <PredictionResult choice={choice} holds={choice ? holds(choice) : false} />
            </>
          )}
        </p>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- 7 Padding 与批量

const PAD_TOLERANCE = 1e-12;
const slotName = (slot: Slot) => (slot === null ? 'PAD' : name(slot));
const maxDiff = (a: number[], b: number[]) =>
  Math.max(0, ...a.map((value, i) => Math.abs(value - b[i])));

function SlotRow({
  slots,
  positions,
  label,
  readAt,
}: {
  slots: Slot[];
  positions: number[];
  label: string;
  readAt: number;
}) {
  return (
    <div className="exp-tokens" role="group" aria-label={label}>
      <span className="exp-tokens-label">{label}</span>
      {slots.map((slot, i) => (
        <span
          key={i}
          className={`exp-chip ${slot === null ? 'exp-chip-pad' : ''} ${readAt === i ? 'exp-chip-on' : ''}`}
        >
          <small>pos {positions[i]}</small>
          {slotName(slot)}
        </span>
      ))}
    </div>
  );
}

type Match = 'same' | 'differ';
const MATCH_OPTIONS: { value: Match; label: string }[] = [
  { value: 'same', label: T('和单独计算完全一样') },
  { value: 'differ', label: T('会和单独计算不同') },
];

export function PaddingWidget({ state, onChange, rows }: WidgetProps & { rows: BatchRowResult[] }) {
  const [choice, setChoice] = useState<Match | null>(null);
  const [checked, setChecked] = useState(false);
  const { side, maskPad, positions } = state.pad;
  const set = (patch: Partial<InferenceState['pad']>) => {
    setChoice(null);
    setChecked(false);
    onChange({ ...state, pad: { ...state.pad, ...patch } });
  };
  const [a, b] = rows;
  const worstA = Math.max(...a.realDiffs);
  const worstB = Math.max(...b.realDiffs);
  const same = worstB <= PAD_TOLERANCE;
  const lastColumn = b.batch.slots.length - 1;
  const pads = b.batch.slots.filter((slot) => slot === null).length;
  const aloneText = BATCH_PROMPTS[1].map(name).join(' ');
  const reasons =
    side === 'right'
      ? [
          T(
            'PAD 在真实 token 的右边，本来就被因果 Mask 挡住；屏蔽与否、位置怎样计，都碰不到真实 token。',
          ),
        ]
      : [
          !maskPad && T('PAD 在左边，因果 Mask 挡不住它：真实 token 读到了 PAD 的 K、V。'),
          positions === 'slot' &&
            T('位置按格子序号计，真实 token 的位置整体后移了 {#0} 格。', pads),
          maskPad &&
            positions === 'real' &&
            T('PAD 被屏蔽，位置也从真实 token 起算，所以批里的结果与单独计算相同。'),
        ].filter((reason): reason is string => Boolean(reason));
  const reads = [
    {
      label: T('单独计算 {#0}（最后一个位置）', aloneText),
      slot: BATCH_PROMPTS[1][BATCH_PROMPTS[1].length - 1] as Slot,
      probs: b.aloneNext,
      diff: null,
    },
    {
      label: T('批里最后一个真实 token（格 {#0}）', b.lastReal),
      slot: b.batch.slots[b.lastReal],
      probs: b.atLastReal,
      diff: maxDiff(b.atLastReal, b.aloneNext),
    },
    {
      label: T('logits[:, -1]（格 {#0}）', lastColumn),
      slot: b.batch.slots[lastColumn],
      probs: b.atLastColumn,
      diff: maxDiff(b.atLastColumn, b.aloneNext),
    },
  ];

  return (
    <div className="exp-widget">
      <Segment
        label={T('补齐方向')}
        options={['right', 'left'] as const}
        value={side}
        onSelect={(value) => set({ side: value })}
        render={(option) =>
          option === 'right' ? T('右侧（原书 16.5）') : T('左侧（批量生成常用）')
        }
      />
      <Segment
        label={T('屏蔽 PAD')}
        options={['on', 'off'] as const}
        value={maskPad ? 'on' : 'off'}
        onSelect={(value) => set({ maskPad: value === 'on' })}
        render={(option) => (option === 'on' ? T('屏蔽') : T('不屏蔽'))}
      />
      <Segment
        label={T('位置编号')}
        options={['real', 'slot'] as const}
        value={positions}
        onSelect={(value) => set({ positions: value })}
        render={(option) => (option === 'real' ? T('从真实 token 起算') : T('按格子序号'))}
      />
      <div className="exp-stack">
        {rows.map((row, r) => (
          <SlotRow
            key={r}
            slots={row.batch.slots}
            positions={row.batch.positions}
            label={r === 0 ? T('序列 A') : T('序列 B')}
            readAt={row.lastReal}
          />
        ))}
        <p className="exp-caption">
          {T(
            '格子上方的小字是位置编号；带下划线的格是每行最后一个真实 token，下一个词应该从这里读。PAD 不在词表里，它的嵌入取零向量（教学设定）。',
          )}
        </p>
      </div>
      <SharedPrediction
        question={T(
          '当前设置下，序列 B 的两个 e 在批里算出的结果，会和单独计算 {#0} 时一样吗？',
          aloneText,
        )}
        options={MATCH_OPTIONS}
        choice={choice}
        onChoose={(value) => {
          setChoice(value);
          setChecked(false);
        }}
      />
      <div className="exp-actions">
        <button className="button primary" disabled={checked} onClick={() => setChecked(true)}>
          {T('批量计算并核对 →')}
        </button>
      </div>
      {checked && (
        <>
          <div className="exp-table-wrap">
            <table className="exp-table" aria-label={T('序列 B：批量与单独计算逐格对照')}>
              <thead>
                <tr>
                  <th>{T('格')}</th>
                  <th>token</th>
                  <th>{T('批里的位置')}</th>
                  <th>{T('单独计算的位置')}</th>
                  <th>{T('最终隐藏状态最大差')}</th>
                </tr>
              </thead>
              <tbody>
                {b.batch.slots.map((slot, i) => {
                  const t = b.realSlots.indexOf(i);
                  return (
                    <tr
                      key={i}
                      className={
                        slot === null
                          ? 'lesson-muted-row'
                          : b.realDiffs[t] > PAD_TOLERANCE
                            ? 'exp-changed'
                            : undefined
                      }
                    >
                      <th scope="row">{i}</th>
                      <td>{slotName(slot)}</td>
                      <td>{b.batch.positions[i]}</td>
                      <td>{slot === null ? '—' : t}</td>
                      <td>
                        {slot === null ? T('PAD 行：算了，但没人使用') : diffText(b.realDiffs[t])}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div className="exp-table-wrap">
            <table className="exp-table" aria-label={T('下一个词从哪一格读')}>
              <thead>
                <tr>
                  <th>{T('读取方式')}</th>
                  <th>{T('这一格')}</th>
                  <th>{T('选出')}</th>
                  <th>{T('分布与单独计算的最大差')}</th>
                </tr>
              </thead>
              <tbody>
                {reads.map((read) => {
                  const pick = greedyToken(read.probs);
                  const wrong = read.diff !== null && read.diff > PAD_TOLERANCE;
                  return (
                    <tr key={read.label} className={wrong ? 'exp-changed' : undefined}>
                      <th scope="row">{read.label}</th>
                      <td>{slotName(read.slot)}</td>
                      <td>{T('{#0}（{#1}）', name(pick), pct(read.probs[pick]))}</td>
                      <td>{read.diff === null ? '—' : diffText(read.diff)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="exp-verdict ok" role="status">
            {Tx(
              '序列 B 的真实 token 与单独计算的最大差为 {#0}；序列 A 没有 PAD，最大差为 {#1}（同一批的序列互不读取）。{#2}',
              diffText(worstB),
              diffText(worstA),
              reasons.join(LOCALE === 'zh' ? '' : ' '),
            )}
            <SharedResult
              label={choice && MATCH_OPTIONS.find((option) => option.value === choice)!.label}
              holds={choice === (same ? 'same' : 'differ')}
            />
          </p>
          {b.batch.emptyRows.length > 0 && (
            <p className="exp-caption">
              {T(
                '格 {#0} 是 PAD，屏蔽后它没有任何能读的 Key：这一行的权重全为 0（本页约定），不会出现 NaN，这一行的结果也没人使用。',
                list(b.batch.emptyRows),
              )}
            </p>
          )}
          {side === 'right' && (
            <p className="exp-caption">
              {T(
                '右侧补齐时最后一列是 PAD：统一读 logits[:, -1] 读到的是 PAD 那一行。要么按每行的长度去读最后一个真实 token（原书中文版 16.5 的做法），要么改用左侧补齐，让每一行的最后一列都是真实 token。',
              )}
            </p>
          )}
        </>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- 8 缓存淘汰

export function EvictionWidget({ state, onChange }: WidgetProps) {
  const [choice, setChoice] = useState<Policy | null>(null);
  const [checked, setChecked] = useState(false);
  const { policy, budget } = state.evict;
  const set = (patch: Partial<InferenceState['evict']>) => {
    if (patch.budget !== undefined) {
      setChoice(null);
      setChecked(false);
    }
    onChange({ ...state, evict: { ...state.evict, ...patch } });
  };
  const { full, reports } = evictionReports(cacheHistory(), budget);
  const [recent, sink, h2o] = reports;
  const best = Math.min(...reports.map((r) => r.error));
  const options = POLICIES.map((value) => ({ value, label: policyName(value) }));
  return (
    <div className="exp-widget">
      <Segment
        label={T('缓存预算 B')}
        options={BUDGETS}
        value={budget}
        onSelect={(value) => set({ budget: value })}
        render={(b) => T('{#0} 个', b)}
      />
      <Segment
        label={T('淘汰策略')}
        options={POLICIES}
        value={policy}
        onSelect={(value) => set({ policy: value })}
        render={policyName}
      />
      <p className="exp-caption">
        {T(
          '缓存里有 16 个位置，最新的 token 在位置 15。左图第二行是完整缓存时它分给每个位置的权重，第三行是当前策略留下的位置：Softmax 只在留下的位置里重新归一化。',
        )}
      </p>
      <SharedPrediction
        question={T('预算 {#0} 个时，三种留法里哪种让输出偏离最小？', budget)}
        options={options}
        choice={choice}
        onChoose={(value) => {
          setChoice(value);
          setChecked(false);
        }}
      />
      <div className="exp-actions">
        <button className="button primary" disabled={checked} onClick={() => setChecked(true)}>
          {T('计算三种留法 →')}
        </button>
      </div>
      <div className="exp-table-wrap">
        <table className="exp-table" aria-label={T('三种留法的对照')}>
          <thead>
            <tr>
              <th>{T('留法')}</th>
              <th>{T('留下的位置')}</th>
              <th>{T('保住的注意力')}</th>
              <th>{T('输出最大偏差')}</th>
            </tr>
          </thead>
          <tbody>
            {reports.map((r) => (
              <tr key={r.policy} className={r.policy === policy ? 'exp-new-row' : undefined}>
                <th scope="row">{policyName(r.policy)}</th>
                <td>{r.kept.join(' ')}</td>
                <td>{checked ? pct(r.coverage) : '?'}</td>
                <td>{checked ? fmt(r.error) : '?'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {checked && (
        <p className="exp-verdict ok" role="status">
          {Tx(
            '完整缓存时，新 Query 把 {#0} 的注意力给了位置 0。只留最近 {#1} 个，它被丢掉，只保住 {#2}，输出偏差 {#3}；StreamingLLM 留下开头 4 个，保住 {#4}，偏差 {#5}；H2O {#6}保住 {#7}，偏差 {#8}。留下的权重会被放大来补足被丢掉的那部分，所以丢掉一个“吸走注意力”的位置，影响的是整行的分配。',
            pct(full.weights[0]),
            budget,
            pct(recent.coverage),
            fmt(recent.error),
            pct(sink.coverage),
            fmt(sink.error),
            h2o.kept.includes(0) ? T('按累计注意力也留下了位置 0，') : T('没有留下位置 0，'),
            pct(h2o.coverage),
            fmt(h2o.error),
          )}
          <SharedResult
            label={choice && policyName(choice)}
            holds={
              choice !== null && reports.find((r) => r.policy === choice)!.error <= best + 1e-12
            }
          />
        </p>
      )}
      <p className="exp-caption">
        {T(
          '累计注意力是每个位置被此前所有 Query 分到的权重之和。本页一次性按 16 个 Query 算出，再挑位置；H2O 原论文在生成时逐步更新、逐步淘汰。StreamingLLM 还会在缓存内重新编号位置，本例这个头不带位置编码，不涉及这一点。',
        )}
      </p>
    </div>
  );
}

// ---------------------------------------------------------------- 9 缓存量化

export function QuantWidget({ state, onChange }: WidgetProps) {
  const [choice, setChoice] = useState<Axis | null>(null);
  const [checked, setChecked] = useState(false);
  const { bits, keyAxis } = state.quant;
  const set = (patch: Partial<InferenceState['quant']>) => {
    if (patch.bits !== undefined) {
      setChoice(null);
      setChecked(false);
    }
    onChange({ ...state, quant: { ...state.quant, ...patch } });
  };
  const history = cacheHistory();
  const reports = quantReports(history, bits);
  const [token, channel] = reports;
  const scales = (axis: Axis) => quantizeMatrix(history.k, bits, axis).groups.map((g) => g.scale);
  const rowScale = scales('token').reduce((a, b) => a + b, 0) / HISTORY;
  const normalScale = scales('channel')[0];
  const full = fullBits();
  const options = AXES.map((value) => ({ value, label: axisName(value) }));
  return (
    <div className="exp-widget">
      <Segment
        label={T('每个数的位数 b')}
        options={BITS}
        value={bits}
        onSelect={(value) => set({ bits: value })}
        render={(b) => `${b} bit`}
      />
      <Segment
        label={T('左图 K 的分组')}
        options={AXES}
        value={keyAxis}
        onSelect={(value) => set({ keyAxis: value })}
        render={axisName}
      />
      <SharedPrediction
        question={T('{#0} bit 时，K 按 token 分组和按通道分组，哪种误差更小？', bits)}
        options={options}
        choice={choice}
        onChoose={(value) => {
          setChoice(value);
          setChecked(false);
        }}
      />
      <div className="exp-actions">
        <button className="button primary" disabled={checked} onClick={() => setChecked(true)}>
          {T('量化并核对 →')}
        </button>
      </div>
      <div className="exp-table-wrap">
        <table className="exp-table" aria-label={T('K 的两种分组对照')}>
          <thead>
            <tr>
              <th>{T('K 的分组')}</th>
              <th>{T('K 平均误差')}</th>
              <th>{T('新 Query 的注意力权重最大误差')}</th>
              <th>{T('缓存位数（K、V 合计）')}</th>
            </tr>
          </thead>
          <tbody>
            {reports.map((r) => (
              <tr key={r.axis} className={r.axis === keyAxis ? 'exp-new-row' : undefined}>
                <th scope="row">{axisName(r.axis)}</th>
                <td>{checked ? fmt(r.kError) : '?'}</td>
                <td>{checked ? fmt(r.weightError) : '?'}</td>
                <td>{T('{#0}（FP16 的 {#1}）', r.totalBits, pct(r.totalBits / full))}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {checked && (
        <p className="exp-verdict ok" role="status">
          {Tx(
            '按 token 分组时，每一行的刻度平均是 {#0}，被第 2 通道的 10 撑大，其余通道的值几乎都落到同一个刻度上；按通道分组，普通通道的刻度只有 {#1}。K 平均误差：按 token {#2}，按通道 {#3}；新 Query 的注意力权重最大误差：{#4} 对 {#5}。V 按 token 量化，平均误差 {#6}。',
            fmt(rowScale),
            fmt(normalScale),
            fmt(token.kError),
            fmt(channel.kError),
            fmt(token.weightError),
            fmt(channel.weightError),
            fmt(token.vError),
          )}
          <SharedResult
            label={choice && axisName(choice)}
            holds={choice === (channel.kError < token.kError ? 'channel' : 'token')}
          />
        </p>
      )}
      <p className="exp-caption">
        {T(
          '位数账本：16 个 token × 4 维 × K、V 两份，每个数 {#0} bit；每组再加一个 FP16 的 scale 和 zero。FP16 原始缓存是 {#1} bit。本例只有 16 个 token，元数据占比偏高。KIVI 还把最近的若干 token 留在全精度，本页没有实现。',
          bits,
          full,
        )}
      </p>
    </div>
  );
}
