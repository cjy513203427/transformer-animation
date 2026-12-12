import { useState } from 'react';
import { Prediction, PredictionResult, Segment } from '../../components/Controls';
import { formatNumber as fmt } from '../../math/attention';
import {
  GPU_COUNTS,
  LAYERS,
  LEARNING_RATE,
  SLOWDOWNS,
  TOKEN_NAMES,
  TOPOLOGIES,
  computeSync,
  maxAbsDifference,
  type SyncResult,
  type Topology,
} from '../../math/collective';
import { SYNC_PRESETS, presetOf, type SyncPreset, type SyncState } from '../../state/collective';
import { T } from '../../i18n';

export interface SyncProps {
  state: SyncState;
  result: SyncResult;
  onChange: (state: SyncState, preservePrediction?: boolean) => void;
}
export const vec = (values: number[]) => '[' + values.map((value) => fmt(value)).join(', ') + ']';
export const errorText = (value: number) => (value === 0 ? '0' : value.toExponential(2));
const percent = (value: number) => fmt(value * 100, 1) + '%';
const shardSize = (state: SyncState) => 8 / state.config.gpus;
const shardText = (state: SyncState, gpu: number) =>
  state.input.tokens
    .slice(gpu * shardSize(state), (gpu + 1) * shardSize(state))
    .map((t) => TOKEN_NAMES[t])
    .join(' ');

export const topologyName = (topology: Topology) =>
  topology === 'single'
    ? T('单机')
    : topology === 'contiguous'
      ? T('两机 · 顺序环')
      : T('两机 · 交错环');
const presetName = (preset: SyncPreset | 'custom') =>
  preset === 'different'
    ? T('各卡数据不同')
    : preset === 'same'
      ? T('各卡数据相同')
      : preset === 'trained'
        ? T('训练中途的 logits')
        : T('自定义');

export function CollectiveInputs({ state, onChange }: SyncProps) {
  const { config, input } = state;
  const size = shardSize(state);
  const setConfig = (next: Partial<SyncState['config']>) =>
    onChange({ ...state, config: { ...config, ...next }, input: { ...input, round: 0 } });
  const preset = presetOf(input);
  return (
    <div className="sync-inputs">
      <div className="sync-input-row">
        <Segment
          label={T('卡数 N')}
          options={GPU_COUNTS}
          value={config.gpus}
          onSelect={(gpus) => setConfig({ gpus })}
          render={(n) => 'N = ' + n}
        />
        <Segment
          label={T('拓扑')}
          options={TOPOLOGIES}
          value={config.topology}
          onSelect={(topology) => setConfig({ topology })}
          render={topologyName}
        />
        <Segment
          label={T('跨机慢 s 倍')}
          options={SLOWDOWNS}
          value={config.slowdown}
          onSelect={(slowdown) => setConfig({ slowdown })}
          render={(s) => 's = ' + s}
        />
      </div>
      <div className="sync-input-row">
        <Segment<SyncPreset | 'custom'>
          label={T('示例')}
          options={['different', 'same', 'trained']}
          value={preset ?? 'custom'}
          onSelect={(name) => {
            if (name === 'custom') return;
            const next = SYNC_PRESETS[name];
            onChange({
              ...state,
              input: { ...input, tokens: next.tokens.slice(), logits: next.logits },
            });
          }}
          render={presetName}
        />
        <label className="sync-field">
          {T('logits 种子')}
          <input
            aria-label={T('logits 种子')}
            disabled={input.logits !== 'trained'}
            type="number"
            min={1}
            max={9999}
            value={state.seed}
            onChange={(e) => {
              const seed = Number(e.target.value);
              if (Number.isInteger(seed) && seed >= 1 && seed <= 9999) onChange({ ...state, seed });
            }}
          />
        </label>
      </div>
      <div className="sync-shards" role="group" aria-label={T('全局批次：按顺序切给各卡')}>
        {Array.from({ length: config.gpus }, (_, gpu) => (
          <span key={gpu} className="sync-shard">
            <small>GPU {gpu}</small>
            {input.tokens.slice(gpu * size, (gpu + 1) * size).map((token, k) => {
              const index = gpu * size + k;
              return (
                <select
                  key={index}
                  aria-label={T('第 {#0} 个 token（GPU {#1}）', index + 1, gpu)}
                  value={token}
                  onChange={(e) => {
                    const tokens = input.tokens.slice();
                    tokens[index] = Number(e.target.value);
                    onChange({ ...state, input: { ...input, tokens } });
                  }}
                >
                  {TOKEN_NAMES.map((name, t) => (
                    <option key={t} value={t}>
                      {name}
                    </option>
                  ))}
                </select>
              );
            })}
          </span>
        ))}
      </div>
      <p className="exp-caption">
        {T(
          '全局批次的 8 个 token 按顺序平均切给 {#0} 张卡，每卡 {#1} 个；logits {#2}。改卡数或拓扑会从本步第 0 轮重新开始。',
          config.gpus,
          size,
          input.logits === 'uniform'
            ? T('全为 0（各 token 概率相同）')
            : T('由种子 {#0} 生成', state.seed),
        )}
      </p>
    </div>
  );
}

function GradientTable({ state, result }: SyncProps) {
  const row = (
    key: string,
    head: string,
    note: string,
    values: number[],
    loss: number | null,
    className = '',
  ) => (
    <tr key={key} className={className}>
      <th scope="row">
        {head}
        <small>{note}</small>
      </th>
      {values.map((x, v) => (
        <td key={v}>{fmt(x)}</td>
      ))}
      <td>{loss === null ? '—' : fmt(loss)}</td>
    </tr>
  );
  return (
    <div className="exp-table-wrap">
      <table className="exp-table sync-grad-table" aria-label={T('各卡的本地梯度')}>
        <caption>{T('本地梯度 g = p − c/m · 每列对应一个 token，最后一列是损失')}</caption>
        <thead>
          <tr>
            <th scope="col">{T('行')}</th>
            {TOKEN_NAMES.map((name) => (
              <th key={name} scope="col">
                {name}
              </th>
            ))}
            <th scope="col">{T('损失')}</th>
          </tr>
        </thead>
        <tbody>
          {row('w', 'w', T('各卡相同'), result.w, null)}
          {row('p', 'p', 'softmax', result.p, null)}
          {result.gradients.map((g, gpu) =>
            row(`g${gpu}`, `g${gpu}`, shardText(state, gpu), g, result.local[gpu].loss),
          )}
          {row('mean', 'ḡ', T('平均'), result.mean, null, 'exp-total')}
          {row('full', '∇', T('整批'), result.full.gradient, result.full.loss, 'exp-total')}
        </tbody>
      </table>
    </div>
  );
}

function LocalGradients(props: SyncProps) {
  const { state, result, onChange } = props;
  const pick = (first: number) => (first === 1 ? 2 : 1);
  const [replacement, setReplacement] = useState(pick(state.input.tokens[0]));
  const [choice, setChoice] = useState<'one' | 'all' | 'none' | null>(null);
  const [verdict, setVerdict] = useState<{
    synced: number;
    local: number;
    delta: number;
    correct: boolean;
  } | null>(null);
  const labels = { one: T('只有 GPU 0'), all: T('所有卡'), none: T('都不变') };
  // The token inputs above can make GPU 0's first token equal to the stored pick; never offer a no-op.
  const target = replacement === state.input.tokens[0] ? pick(state.input.tokens[0]) : replacement;
  return (
    <div className="exp-widget">
      <GradientTable {...props} />
      <p className="exp-verdict ok">
        {T(
          '平均梯度与整批梯度最大差 {#0}（容差 1e-12）：分片一样大时，两者相同。',
          errorText(result.checks.meanVsFull),
        )}
      </p>
      <p className="exp-caption">
        {T(
          '若不同步、各自更新（η = {#0}），各卡的 logits 最多相差 {#1}；同步后都用 ḡ 更新，各卡最多相差 {#2}。',
          LEARNING_RATE,
          fmt(result.checks.divergence, 4),
          errorText(result.checks.updatedReplicas),
        )}
      </p>
      <div className="exp-experiment">
        <strong>{T('改一张卡的数据，先预测影响范围。')}</strong>
        <label className="sync-field sync-field-inline">
          {T('把 GPU 0 的第 1 个 token 换成')}
          <select
            aria-label={T('替换成的 token')}
            value={target}
            onChange={(e) => {
              onChange(state, true);
              setReplacement(Number(e.target.value));
              setVerdict(null);
            }}
          >
            {TOKEN_NAMES.map((name, t) =>
              t === state.input.tokens[0] ? null : (
                <option key={t} value={t}>
                  {name}
                </option>
              ),
            )}
          </select>
        </label>
        <Prediction
          question={T('同步之后，哪些卡的平均梯度会变？')}
          options={[
            { value: 'one', label: labels.one },
            { value: 'all', label: labels.all },
            { value: 'none', label: labels.none },
          ]}
          choice={choice}
          onChoose={(next) => {
            onChange(state, true);
            setChoice(next);
            setVerdict(null);
          }}
        />
        <button
          className="button secondary"
          disabled={!choice}
          onClick={() => {
            const tokens = state.input.tokens.slice();
            tokens[0] = target;
            const next = { ...state, input: { ...state.input, tokens } };
            const computed = computeSync(next.config, next.input, next.seed);
            const moved = (a: number[][], b: number[][]) =>
              a.filter((g, i) => maxAbsDifference(g, b[i]) > 1e-12).length;
            const synced = moved(computed.synced, result.synced);
            const answer = synced === 0 ? 'none' : synced === state.config.gpus ? 'all' : 'one';
            setVerdict({
              synced,
              local: moved(computed.gradients, result.gradients),
              delta: Math.max(
                ...computed.synced.map((g, i) => maxAbsDifference(g, result.synced[i])),
              ),
              correct: choice === answer,
            });
            setReplacement(pick(target));
            onChange(next, true);
          }}
        >
          {T('验证预测并执行 →')}
        </button>
        {verdict && (
          <p className={`exp-verdict ${verdict.correct ? 'ok' : ''}`} role="status">
            {T(
              '同步后，{#0} 张卡的平均梯度变了，而且变得一样（最大变化 {#1}）；不同步时只有 {#2} 张卡的本地梯度变了。',
              verdict.synced,
              fmt(verdict.delta, 4),
              verdict.local,
            )}
            <PredictionResult label={choice ? labels[choice] : null} holds={verdict.correct} />
          </p>
        )}
      </div>
    </div>
  );
}

/** Numbers each GPU sends per AllReduce, measured by running both algorithms for N = 2, 4, 8. */
function TrafficTable({ state }: { state: SyncState }) {
  const rows = GPU_COUNTS.map((gpus) => {
    const r = computeSync({ ...state.config, gpus }, state.input, state.seed);
    return {
      gpus,
      ring: r.ringTraffic.sent,
      root: r.centralTraffic.sent[0],
      other: r.centralTraffic.sent[1],
    };
  });
  return (
    <div className="exp-table-wrap">
      <table className="exp-table" aria-label={T('两种 AllReduce 的每卡发送量')}>
        <caption>{T('每张卡发送的个数（接收一样多）；P = 8，由实际运行的两种算法统计')}</caption>
        <thead>
          <tr>
            <th scope="col">N</th>
            <th scope="col">{T('环形：每张卡')}</th>
            <th scope="col">{T('集中式：GPU 0')}</th>
            <th scope="col">{T('集中式：其他卡')}</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.gpus} className={row.gpus === state.config.gpus ? 'exp-changed' : ''}>
              <th scope="row">{row.gpus}</th>
              <td>
                {Math.max(...row.ring) === Math.min(...row.ring) ? row.ring[0] : row.ring.join('/')}
              </td>
              <td>{row.root}</td>
              <td>{row.other}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Central({ state, result }: SyncProps) {
  const t = result.centralTraffic;
  const round = state.input.round;
  return (
    <div className="exp-widget">
      <div className="exp-table-wrap">
        <table className="exp-table" aria-label={T('集中式 AllReduce 的收发量')}>
          <caption>{T('一次集中式 AllReduce 的收发个数（一份梯度 P = 8 个）')}</caption>
          <thead>
            <tr>
              <th scope="col">GPU</th>
              <th scope="col">{T('发送')}</th>
              <th scope="col">{T('接收')}</th>
            </tr>
          </thead>
          <tbody>
            {t.sent.map((sent, gpu) => (
              <tr key={gpu} className={gpu === 0 ? 'exp-changed' : ''}>
                <th scope="row">{gpu === 0 ? T('0（根）') : gpu}</th>
                <td>{sent}</td>
                <td>{t.received[gpu]}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="exp-verdict">
        {T(
          'GPU 0 收发各 {#0} 个，也就是 (N − 1)P；其余每张卡各 {#1} 个。卡数翻倍，GPU 0 的负担也近乎翻倍。',
          t.sent[0],
          t.sent[1],
        )}
      </p>
      {round > 0 && (
        <p className="exp-caption">
          {T(
            'GPU 0 加出的总和 G = {#0}；与逐项相加的结果最大差 {#1}。除以 {#2} 得平均梯度 ḡ = {#3}。',
            vec(result.centralSum),
            errorText(result.checks.centralVsReference),
            state.config.gpus,
            vec(result.centralSum.map((x) => x / state.config.gpus)),
          )}
        </p>
      )}
      <TrafficTable state={state} />
    </div>
  );
}

function RingRound({ state, result }: SyncProps) {
  const { gpus } = state.config;
  const gather = state.step === 3;
  const round = state.input.round;
  const index = (gather ? gpus - 1 : 0) + Math.max(0, round - 1);
  const transfers = result.ring.transfers[index];
  const after = result.ring.buffers[index + 1];
  const done = round > 0;
  const last = round === gpus - 1;
  const final = result.ring.buffers[gpus - 1];
  const holders = final.flatMap((chunks, gpu) =>
    chunks.flatMap((chunk, c) =>
      chunk.sources.length === gpus ? [T('GPU {#0} 有完整的 [{#1}]', gpu, c)] : [],
    ),
  );
  return (
    <div className="exp-widget">
      <div className="exp-table-wrap">
        <table className="exp-table" aria-label={T('本轮环形传输')}>
          <caption>
            {done
              ? T('第 {#0} 轮完成的传输 · 每块 {#1} 个数', round, result.ring.chunkSize)
              : T('第 1 轮将要发送的块 · 每块 {#0} 个数', result.ring.chunkSize)}
          </caption>
          <thead>
            <tr>
              <th scope="col">{T('发送 → 接收')}</th>
              <th scope="col">{T('块')}</th>
              <th scope="col">{T('传出的值')}</th>
              <th scope="col">{gather ? T('接收方覆盖后') : T('接收方相加后')}</th>
              <th scope="col">{T('已含哪些卡')}</th>
            </tr>
          </thead>
          <tbody>
            {transfers.map((t) => {
              const landed = after[t.to][t.chunk];
              return (
                <tr key={t.from}>
                  <th scope="row">
                    {t.from} → {t.to}
                  </th>
                  <td>[{t.chunk}]</td>
                  <td>{vec(t.values)}</td>
                  <td>{done ? vec(landed.values) : '—'}</td>
                  <td>{(done ? landed.sources : t.sources).join('+')}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="exp-caption">
        {T(
          '环的顺序：{#0}。每轮每张卡发 1 块、收 1 块；本步共 {#1} 轮，两步合计 2(N − 1) = {#2} 轮。',
          result.order.join(' → ') + ' → ' + result.order[0],
          gpus - 1,
          2 * (gpus - 1),
        )}
      </p>
      {!gather && last && (
        <p className="exp-verdict ok">{T('Reduce-Scatter 完成：{#0}。', holders.join(T('；')))}</p>
      )}
      {gather && last && (
        <>
          <p className="exp-verdict ok">
            {T(
              '每张卡的总和逐位相同（最大差 {#0}）；与逐项相加的结果最大差 {#1}，只因加法顺序不同。',
              errorText(result.checks.ringReplicas),
              errorText(result.checks.ringVsReference),
            )}
          </p>
          <p className="exp-caption">
            {T(
              '平均梯度 ḡ = G / {#0} = {#1}；更新后 w′ = w − {#2}ḡ = {#3}，每张卡相同。',
              gpus,
              vec(result.synced[0]),
              LEARNING_RATE,
              vec(result.updated[0]),
            )}
          </p>
          <TrafficTable state={state} />
        </>
      )}
    </div>
  );
}

function TopologyWidget({ state, result, onChange }: SyncProps) {
  const timing = result.timing;
  const current = state.config.topology;
  const [target, setTarget] = useState<Topology>(
    current === 'contiguous' ? 'interleaved' : 'contiguous',
  );
  type Outcome = 'slower' | 'faster' | 'same' | 'changed';
  const [choice, setChoice] = useState<Outcome | null>(null);
  const [verdict, setVerdict] = useState<{
    before: number;
    after: number;
    difference: number;
    from: Topology;
    correct: boolean;
  } | null>(null);
  const labels: Record<Outcome, string> = {
    slower: T('结果不变，更慢'),
    faster: T('结果不变，更快'),
    same: T('结果不变，一样快'),
    changed: T('求和结果会变'),
  };
  const longest = Math.max(...TOPOLOGIES.map((t) => result.timings[t].total));
  return (
    <div className="exp-widget">
      <div className="exp-table-wrap">
        <table className="exp-table" aria-label={T('一轮中每条边的耗时')}>
          <caption>{T('一轮中每条边传 1 块的耗时（u）· s = {#0}', state.config.slowdown)}</caption>
          <thead>
            <tr>
              <th scope="col">{T('边')}</th>
              <th scope="col">{T('链路')}</th>
              <th scope="col">{T('同向共享')}</th>
              <th scope="col">{T('用时')}</th>
              <th scope="col">{T('接收方空等')}</th>
            </tr>
          </thead>
          <tbody>
            {timing.edges.map((e) => (
              <tr key={e.from} className={e.wait <= 1e-9 ? 'exp-changed' : ''}>
                <th scope="row">
                  {e.from} → {e.to}
                </th>
                <td>{e.cross ? T('跨机') : T('机内')}</td>
                <td>{e.cross ? e.sharing : '—'}</td>
                <td>{fmt(e.duration)}</td>
                <td>{fmt(e.wait)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="exp-verdict">
        {T(
          '一次 AllReduce = 2(N − 1) 轮 × 一轮 = {#0} × {#1} u = {#2} u；链路平均只有 {#3} 的时间在传数据。',
          timing.rounds,
          fmt(timing.round),
          fmt(timing.total),
          percent(timing.linkUse),
        )}
      </p>
      <div className="sync-bars" role="group" aria-label={T('三种拓扑的 AllReduce 耗时')}>
        <strong>{T('同样的 N 与 s，三种拓扑各需多久（u）')}</strong>
        {TOPOLOGIES.map((t) => (
          <div key={t} className={`sync-bar-row ${t === current ? 'sync-bar-row-on' : ''}`}>
            <span>{topologyName(t)}</span>
            <i style={{ width: `${(result.timings[t].total / longest) * 100}%` }} />
            <em>{fmt(result.timings[t].total)}</em>
          </div>
        ))}
      </div>
      <div className="exp-experiment">
        <strong>{T('换一种拓扑，先预测求和结果与耗时。')}</strong>
        <Segment
          label={T('换成')}
          options={TOPOLOGIES.filter((t) => t !== current)}
          value={target === current ? TOPOLOGIES.find((t) => t !== current)! : target}
          onSelect={(next) => {
            onChange(state, true);
            setTarget(next);
            setVerdict(null);
          }}
          render={topologyName}
        />
        <Prediction
          question={T('AllReduce 的结果和耗时会怎样？')}
          options={(['slower', 'faster', 'same', 'changed'] as const).map((value) => ({
            value,
            label: labels[value],
          }))}
          choice={choice}
          onChoose={(next) => {
            onChange(state, true);
            setChoice(next);
            setVerdict(null);
          }}
        />
        <button
          className="button secondary"
          disabled={!choice}
          onClick={() => {
            const to = target === current ? TOPOLOGIES.find((t) => t !== current)! : target;
            const next = {
              ...state,
              config: { ...state.config, topology: to },
              input: { ...state.input, round: 0 },
            };
            const computed = computeSync(next.config, next.input, next.seed);
            const difference = Math.max(
              ...computed.synced.map((g, i) => maxAbsDifference(g, result.synced[i])),
            );
            const before = timing.total;
            const after = computed.timing.total;
            const outcome: Outcome =
              difference > 1e-12
                ? 'changed'
                : after > before + 1e-12
                  ? 'slower'
                  : after < before - 1e-12
                    ? 'faster'
                    : 'same';
            setVerdict({ before, after, difference, from: current, correct: choice === outcome });
            setTarget(current);
            onChange(next, true);
          }}
        >
          {T('验证预测并切换 →')}
        </button>
        {verdict && (
          <p className={`exp-verdict ${verdict.correct ? 'ok' : ''}`} role="status">
            {T(
              '{#0} → {#1}：一次 AllReduce {#2} u → {#3} u；各卡平均梯度最大差 {#4}（加法顺序可能不同）。',
              topologyName(verdict.from),
              topologyName(current),
              fmt(verdict.before),
              fmt(verdict.after),
              errorText(verdict.difference),
            )}
            <PredictionResult label={choice ? labels[choice] : null} holds={verdict.correct} />
          </p>
        )}
      </div>
    </div>
  );
}

function OverlapWidget({ state, result, onChange }: SyncProps) {
  const { off, on } = result.timeline;
  const f = state.config.compute;
  const c = result.timing.total;
  const L = LAYERS;
  const closedOn = Math.max(3 * L * f + c, L * f + 2 * f + L * c);
  type Outcome = 'all' | 'part' | 'none';
  const [choice, setChoice] = useState<Outcome | null>(null);
  const [verdict, setVerdict] = useState<boolean | null>(null);
  const labels: Record<Outcome, string> = {
    all: T('全部藏住'),
    part: T('藏住一部分'),
    none: T('一点也藏不住'),
  };
  const answer: Outcome = on.hidden <= 1e-12 ? 'none' : on.exposed <= 1e-12 ? 'all' : 'part';
  const rows: [string, string, string][] = [
    [T('一步总时长'), fmt(off.stepTime), fmt(on.stepTime)],
    [T('计算（前向 + 反向）'), fmt(off.computeTime), fmt(on.computeTime)],
    [T('通信合计'), fmt(off.syncTime), fmt(on.syncTime)],
    [T('露在外面的通信（空等）'), fmt(off.exposed), fmt(on.exposed)],
    [T('藏在计算后面的通信'), fmt(off.hidden), fmt(on.hidden)],
    [T('利用率 U'), percent(off.utilization), percent(on.utilization)],
  ];
  return (
    <div className="exp-widget">
      <div className="sync-overlap-controls">
        <label className="exp-range">
          {T('每层前向 f')}
          <input
            type="range"
            aria-label={T('每层前向时间 f')}
            min={0.25}
            max={4}
            step={0.25}
            value={f}
            onChange={(e) => {
              onChange(
                { ...state, config: { ...state.config, compute: Number(e.target.value) } },
                true,
              );
              setVerdict(null);
            }}
          />
          <output>{fmt(f)} u</output>
        </label>
        <label className="sync-check">
          <input
            type="checkbox"
            checked={state.config.overlap}
            onChange={(e) =>
              onChange({ ...state, config: { ...state.config, overlap: e.target.checked } }, true)
            }
          />
          {T('计算与通信重叠')}
        </label>
      </div>
      <div className="exp-table-wrap">
        <table className="exp-table" aria-label={T('重叠前后的一步训练')}>
          <caption>
            {T('L = {#0} 层，每层 AllReduce c = {#1} u（取自拓扑一步），单位 u', L, fmt(c))}
          </caption>
          <thead>
            <tr>
              <th scope="col">{T('指标')}</th>
              <th scope="col">{T('不重叠')}</th>
              <th scope="col">{T('重叠')}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, a, b]) => (
              <tr key={name}>
                <th scope="row">{name}</th>
                <td>{a}</td>
                <td>{b}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="exp-caption">
        {T(
          '公式核对：max(3Lf + c, Lf + 2f + Lc) = {#0} u，与逐段排出的 {#1} u 一致；不重叠时 3Lf + Lc = {#2} u。',
          fmt(closedOn),
          fmt(on.stepTime),
          fmt(off.stepTime),
        )}
      </p>
      <div className="exp-experiment">
        <strong>{T('打开重叠之前，先预测能藏住多少通信。')}</strong>
        <Prediction
          question={T('打开重叠后，{#0} 次 AllReduce 能藏住多少？', L)}
          options={(['all', 'part', 'none'] as const).map((value) => ({
            value,
            label: labels[value],
          }))}
          choice={choice}
          onChoose={(next) => {
            onChange(state, true);
            setChoice(next);
            setVerdict(null);
          }}
        />
        <button
          className="button secondary"
          disabled={!choice}
          onClick={() => {
            setVerdict(choice === answer);
            onChange({ ...state, config: { ...state.config, overlap: true } }, true);
          }}
        >
          {T('验证预测并打开重叠 →')}
        </button>
        {verdict !== null && (
          <p className={`exp-verdict ${verdict ? 'ok' : ''}`} role="status">
            {T(
              '藏住 {#0} u / {#1} u；空等 {#2} u → {#3} u；利用率 {#4} → {#5}。最后算好的梯度之后没有计算可以遮挡。',
              fmt(on.hidden),
              fmt(on.syncTime),
              fmt(off.exposed),
              fmt(on.exposed),
              percent(off.utilization),
              percent(on.utilization),
            )}
            <PredictionResult label={choice ? labels[choice] : null} holds={verdict} />
          </p>
        )}
      </div>
    </div>
  );
}

export function CollectiveWidget(props: SyncProps) {
  if (props.state.step === 0) return <LocalGradients {...props} />;
  if (props.state.step === 1) return <Central {...props} />;
  if (props.state.step === 2 || props.state.step === 3) return <RingRound {...props} />;
  if (props.state.step === 4) return <TopologyWidget {...props} />;
  return <OverlapWidget {...props} />;
}
