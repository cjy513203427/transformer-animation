import type { ReactNode } from 'react';
import {
  NUM_LAYERS,
  VOCAB,
  type BatchRowResult,
  type Generation,
  type Slot,
} from '../../math/inference';
import { PROMPT, type InferenceState } from '../../state/inference';
import { policyName } from './cacheLabels';
import {
  attendSubset,
  cacheHistory,
  evictionReports,
  HEAD_DIM,
  HISTORY,
  OUTLIER_CHANNEL,
  quantizeMatrix,
} from '../../math/cacheBudget';
import { formatNumber as fmt } from '../../math/attention';
import { T } from '../../i18n';

type Kind =
  | 'visible'
  | 'masked'
  | 'repeat'
  | 'fresh'
  | 'write'
  | 'read'
  | 'new'
  | 'empty'
  | 'stale'
  | 'keep'
  | 'dropped'
  | 'unknown'
  | 'target'
  | 'count'
  | 'real'
  | 'pad'
  | 'padmask'
  | 'padread'
  | 'kept'
  | 'evicted'
  | 'weight'
  | 'score'
  | 'value'
  | 'outlier';

interface Cell {
  text: string;
  kind: Kind;
}
interface Row {
  label: string;
  note?: string;
  changed?: boolean;
  cells: Cell[];
}

const LEGEND: Partial<Record<Kind, string>> = {
  visible: T('可见：这一行能读到的输入'),
  masked: T('屏蔽：未来位置，不参与计算'),
  repeat: T('重算：上一步已经算过，结果相同'),
  fresh: T('新：这一步真正需要的行'),
  write: T('写入：Prefill 算出并存进缓存'),
  read: T('读取：从缓存直接取用'),
  new: T('新增：本步为新 token 算出并追加'),
  empty: T('空：之后的 Decode 才会写入'),
  target: T('目标：这一行要预测的 token（来自同一条序列）'),
  stale: T('失效：数值变了，必须重算'),
  keep: T('可用：数值不变，可以直接复用'),
  dropped: T('丢弃：移出窗口'),
  unknown: T('？先预测，再核对'),
  count: T('数字：这个位置的 K、V 一共被算了几次'),
  real: T('真实 token；“·”后面是它的位置编号'),
  pad: T('PAD：只为凑齐长度；“·”后面是它的位置编号'),
  padmask: T('PAD 已屏蔽：Softmax 之前设为 −∞，权重为 0'),
  padread: T('PAD 被读到：它的 V 混进了这一行的结果'),
  kept: T('留下：仍在缓存里；数字是在留下的位置里重新归一化后的权重'),
  evicted: T('淘汰：已从缓存删除，新 Query 读不到'),
  score: T('累计注意力：此前所有 Query 分给这个位置的权重之和'),
  outlier: T('离群通道：每个 token 在这一维都在 10 附近'),
};

function Grid({
  caption,
  columns,
  rows,
  corner,
}: {
  caption: string;
  columns: { label: string; sub?: string }[];
  rows: Row[];
  corner: string;
}) {
  const kinds = [...new Set(rows.flatMap((row) => row.cells.map((cell) => cell.kind)))];
  return (
    <div className="inf-diagram">
      <div className="inf-grid-scroll">
        <table className="inf-grid" aria-label={caption}>
          <thead>
            <tr>
              <th scope="col">{corner}</th>
              {columns.map((column, i) => (
                <th key={i} scope="col">
                  <span className="inf-token">{column.label}</span>
                  {column.sub && <small>{column.sub}</small>}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.label} className={row.changed ? 'inf-row-changed' : undefined}>
                <th scope="row">
                  {row.label}
                  {row.note && <small>{row.note}</small>}
                </th>
                {row.cells.map((cell, i) => (
                  <td key={i} className={`inf-cell inf-${cell.kind}`}>
                    {cell.text}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <ul className="inf-legend">
        {kinds
          .filter((kind) => LEGEND[kind])
          .map((kind) => (
            <li key={kind}>
              <i className={`inf-cell inf-${kind}`} aria-hidden="true" />
              {LEGEND[kind]}
            </li>
          ))}
      </ul>
    </div>
  );
}

const name = (id: number) => VOCAB[id];
const slotName = (slot: Slot) => (slot === null ? 'PAD' : name(slot));
const pct = (p: number) => `${(p * 100).toFixed(0)}%`;
const layerLabel = (layer: number) => T('第 {#0} 层', layer + 1);

export function CacheDiagram({
  step,
  generation,
  decodeSteps,
  training,
  invalidation,
  padding,
  evict,
  quant,
}: {
  step: number;
  generation: Generation;
  decodeSteps: number;
  training: { inputs: number[]; targets: number[]; changedRows: boolean[]; applied: boolean };
  invalidation: {
    mode: 'edit' | 'slide';
    ids: number[];
    flags: (boolean | null)[][];
    revealed: boolean;
  };
  padding: BatchRowResult[];
  evict: InferenceState['evict'];
  quant: InferenceState['quant'];
}) {
  const cached = generation.tokens.slice(0, PROMPT.length + decodeSteps);
  const positions = cached.map((id, p) => ({ label: name(id), sub: `pos ${p}` }));
  const layers = Array.from({ length: NUM_LAYERS }, (_, layer) => layer);

  let title = '';
  let content: ReactNode = null;

  if (step === 0) {
    title = T('训练：4 行在一次前向里同时算出');
    content = (
      <Grid
        caption={T('训练时的因果 Mask：行是输出位置，列是输入')}
        corner={T('输出行 ↓ 输入 →')}
        columns={[
          ...training.inputs.map((id, j) => ({ label: name(id), sub: `x${j}` })),
          { label: T('目标'), sub: 'y_t' },
        ]}
        rows={training.inputs.map((_, t) => ({
          label: T('第 {#0} 行', t),
          note: training.applied ? (training.changedRows[t] ? T('已变') : T('不变')) : undefined,
          changed: training.applied && training.changedRows[t],
          cells: [
            ...training.inputs.map((_, j): Cell =>
              j <= t ? { text: T('可见'), kind: 'visible' } : { text: T('屏蔽'), kind: 'masked' },
            ),
            { text: name(training.targets[t]), kind: 'target' },
          ],
        }))}
      />
    );
  } else if (step === 1) {
    title = T('无缓存：每一步都把整段重新算一遍');
    const passes = [PROMPT.length, ...generation.steps.map((_, s) => PROMPT.length + s + 1)];
    content = (
      <Grid
        caption={T('无缓存时每一步重算的行')}
        corner={T('步骤 ↓ 位置 →')}
        columns={positions}
        rows={passes.map((n, s) => ({
          label: s === 0 ? T('第一次前向') : T('第 {#0} 步', s),
          note: T('长度 {#0}', n),
          cells: positions.map((_, p): Cell => {
            if (p >= n) return { text: '', kind: 'empty' };
            if (s === 0) return { text: T('新'), kind: 'fresh' };
            return p === n - 1
              ? { text: T('新'), kind: 'fresh' }
              : { text: T('重算'), kind: 'repeat' };
          }),
        }))}
      />
    );
  } else if (step === 2) {
    title = T('Prefill：提示的 K、V 写入每一层的缓存');
    content = (
      <Grid
        caption={T('Prefill 之后的 KV 缓存')}
        corner={T('层 ↓ 位置 →')}
        // Only the prompt is known here; later tokens do not exist yet, so they are not named.
        columns={[...positions.slice(0, PROMPT.length), { label: '…', sub: T('之后') }]}
        rows={layers.map((layer) => ({
          label: layerLabel(layer),
          cells: [
            ...PROMPT.map((): Cell => ({ text: 'K, V', kind: 'write' })),
            { text: '', kind: 'empty' },
          ],
        }))}
      />
    );
  } else if (step === 3) {
    title = T('第 {#0} 次 Decode：读旧条目，只追加一个新位置', decodeSteps);
    const newest = cached.length - 1;
    content = (
      <Grid
        caption={T('第 {#0} 次 Decode 时的 KV 缓存', decodeSteps)}
        corner={T('层 ↓ 位置 →')}
        columns={positions}
        rows={layers.map((layer) => ({
          label: layerLabel(layer),
          cells: positions.map((_, p): Cell =>
            p === newest ? { text: T('新增'), kind: 'new' } : { text: T('读取'), kind: 'read' },
          ),
        }))}
      />
    );
  } else if (step === 4) {
    title = T('每个位置的 K、V 一共被算了几次（每层相同）');
    // Without a cache, position p is projected in the first pass (if it is in the prompt) and
    // again in every later pass whose sequence reaches it.
    const passes = [PROMPT.length, ...generation.steps.map((_, s) => PROMPT.length + s + 1)];
    content = (
      <Grid
        caption={T('无缓存与有缓存时每个位置被投影的次数')}
        corner={T('方式 ↓ 位置 →')}
        columns={positions}
        rows={[
          {
            label: T('无缓存'),
            cells: positions.map((_, p) => ({
              text: `×${passes.filter((n) => n > p).length}`,
              kind: 'count',
            })),
          },
          {
            label: T('有缓存'),
            cells: positions.map(() => ({ text: '×1', kind: 'count' })),
          },
        ]}
      />
    );
  } else if (step === 5) {
    const { mode, ids, flags, revealed } = invalidation;
    title =
      mode === 'edit'
        ? T('改一个提示 token 之后，哪些缓存条目还能用？')
        : T('窗口右移一格之后，哪些旧条目还能用？');
    content = (
      <Grid
        caption={mode === 'edit' ? T('改动前缀后的缓存有效性') : T('滑动窗口后的缓存有效性')}
        corner={T('层 ↓ 位置 →')}
        columns={ids.map((id, p) => ({ label: name(id), sub: `pos ${p}` }))}
        rows={layers.map((layer) => ({
          label: layerLabel(layer),
          cells: flags[layer].map((flag): Cell => {
            if (flag === null) return { text: T('丢弃'), kind: 'dropped' };
            if (!revealed) return { text: '?', kind: 'unknown' };
            return flag ? { text: T('失效'), kind: 'stale' } : { text: T('可用'), kind: 'keep' };
          }),
        }))}
      />
    );
  } else if (step === 6) {
    title = T('同一批的两条序列：PAD 只为凑齐长度');
    const b = padding[1];
    const slots = b.batch.slots;
    const weights = b.batch.layers[0].weights;
    content = (
      <div className="inf-pad-tables">
        <Grid
          caption={T('批里的两条序列：格内是 token 与位置编号')}
          corner={T('序列 ↓ 格 →')}
          columns={slots.map((_, i) => ({ label: T('格 {#0}', i) }))}
          rows={padding.map((row, r) => ({
            label: r === 0 ? T('序列 A') : T('序列 B'),
            note: T('从格 {#0} 读下一个词', row.lastReal),
            cells: row.batch.slots.map((slot, i): Cell => ({
              text: `${slotName(slot)}·${row.batch.positions[i]}`,
              kind: slot === null ? 'pad' : 'real',
            })),
          }))}
        />
        <Grid
          caption={T('序列 B 的第 1 层：每个 Query 格能读哪些 Key 格，以及分到的权重')}
          corner="Q ↓ K →"
          columns={slots.map((slot, j) => ({ label: slotName(slot), sub: T('格 {#0}', j) }))}
          rows={slots.map((slot, i) => ({
            label: T('格 {#0}', i),
            note:
              slot === null
                ? b.batch.emptyRows.includes(i)
                  ? T('PAD 行 · 无可读的 Key')
                  : T('PAD 行 · 没人使用')
                : name(slot),
            cells: slots.map((key, j): Cell => {
              if (b.batch.readable[i][j])
                return { text: pct(weights[i][j]), kind: key === null ? 'padread' : 'visible' };
              return j > i ? { text: T('未来'), kind: 'masked' } : { text: 'PAD', kind: 'padmask' };
            }),
          }))}
        />
      </div>
    );
  } else if (step === 7) {
    const history = cacheHistory();
    const { full, accumulated, reports } = evictionReports(history, evict.budget);
    const chosen = reports.find((r) => r.policy === evict.policy)!;
    // Softmax over the kept entries only: their weights grow to fill what the evicted ones held.
    const kept = attendSubset(history.q[HISTORY - 1], history.k, history.v, chosen.kept).weights;
    const renormalized = new Map(chosen.kept.map((j, i) => [j, kept[i]] as const));
    title = T('缓存只留 {#0} 个条目：新 Query 还能读到哪些位置', evict.budget);
    content = (
      <Grid
        caption={T('新 Query（位置 {#0}）读缓存：完整缓存与淘汰后的权重', HISTORY - 1)}
        corner={T('行 ↓ 位置 →')}
        columns={full.weights.map((_, j) => ({ label: String(j) }))}
        rows={[
          {
            label: T('累计注意力'),
            note: T('H2O 用它挑位置'),
            cells: accumulated.map((a): Cell => ({ text: fmt(a, 2), kind: 'score' })),
          },
          {
            label: T('完整缓存'),
            note: T('16 个位置都在'),
            cells: full.weights.map((p): Cell => ({ text: pct(p), kind: 'weight' })),
          },
          {
            label: policyName(evict.policy),
            note: T('保住 {#0} 的注意力', pct(chosen.coverage)),
            cells: full.weights.map((_, j): Cell =>
              renormalized.has(j)
                ? { text: pct(renormalized.get(j)!), kind: 'kept' }
                : { text: T('丢弃'), kind: 'evicted' },
            ),
          },
        ]}
      />
    );
  } else {
    const history = cacheHistory();
    const restored = quantizeMatrix(history.k, quant.bits, quant.keyAxis).restored;
    const channels = Array.from({ length: HEAD_DIM }, (_, d) => d);
    const kind = (d: number): Kind => (d === OUTLIER_CHANNEL ? 'outlier' : 'value');
    const grid = (matrix: number[][]) =>
      channels.map((d) => ({
        label: `d${d}`,
        cells: matrix.map((row): Cell => ({ text: fmt(row[d], 2), kind: kind(d) })),
      }));
    title = T('K 的 16 个 token × 4 个通道：原值与 {#0} bit 还原值', quant.bits);
    const restoredCaption =
      quant.keyAxis === 'token'
        ? T('按 token 分组（每列一组）还原后的 K')
        : T('按通道分组（每行一组）还原后的 K');
    content = (
      <div className="inf-pad-tables">
        <p className="exp-caption">{T('K 原值：行是通道，列是 token')}</p>
        <Grid
          caption={T('K 原值：行是通道，列是 token')}
          corner={T('通道 ↓ token →')}
          columns={history.k.map((_, t) => ({ label: String(t) }))}
          rows={grid(history.k)}
        />
        <p className="exp-caption">{restoredCaption}</p>
        <Grid
          caption={restoredCaption}
          corner={T('通道 ↓ token →')}
          columns={history.k.map((_, t) => ({ label: String(t) }))}
          rows={grid(restored)}
        />
      </div>
    );
  }

  return (
    <div className="inf-diagram-panel">
      <div className="diagram-caption">
        <strong>{title}</strong>
      </div>
      {content}
    </div>
  );
}
