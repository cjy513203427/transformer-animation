import { formatNumber as fmt } from '../../math/attention';
import { TOKEN_NAMES, nodeOf, type Chunk, type Transfer } from '../../math/collective';
import { roundCount } from '../../state/collective';
import { Tag } from '../../components/CircuitParts';
import { FitText } from '../../components/FitText';
import {
  curve,
  lengthOf,
  offsetLine,
  pathOf,
  pointAt,
  polygon,
  textWidth,
  trim,
  type Point,
} from '../../components/isometric';
import { ease, useProgress } from '../../components/useProgress';
import { LOCALE, T } from '../../i18n';
import { SyncTimeline } from './Timeline';
import { topologyName, type SyncProps } from './CollectiveWidgets';
import { BOARD_DEPTH, GPU_HEIGHT, NIC_U, NIC_V, boardsFor, gpuCenters, iso } from './geometry';

/** One requested animation: the transfers of `round` in `step`, or one timed demo. */
export interface Pulse {
  id: number;
  step: number;
  round: number;
}

const DURATION = [0, 1100, 1000, 1000, 2600, 3600];

interface ViewEdge {
  key: string;
  from: number;
  to: number;
  points: Point[];
  label: string;
  /** Distance along `points` where the tag sits. */
  tagAt: number;
  cross: boolean;
  style: 'done' | 'next' | 'ring' | 'slow';
  phase: Transfer['phase'] | 'ring';
  /** Step 4: when this edge's chunk arrives, in u. */
  arrival: number;
}

/** What one step shows: buffers before/after, the edges of this round and their tags. */
function viewOf({ state, result }: SyncProps) {
  const { gpus, topology } = state.config;
  const { step } = state;
  const round = state.input.round;
  const centers = gpuCenters(gpus, topology);
  const node = (gpu: number) => nodeOf(gpu, gpus, topology);
  const top = (gpu: number) => iso(centers[gpu][0], centers[gpu][1], GPU_HEIGHT);
  const route = (from: number, to: number, star: boolean, tagOnLastLeg = false) => {
    if (node(from) !== node(to)) {
      const out = NIC_U[node(from)];
      const into = NIC_U[node(to)];
      const points = trim(
        offsetLine([top(from), iso(out, NIC_V, 4), iso(into, NIC_V, 4), top(to)], 4),
        17,
        19,
      );
      // The tag sits halfway between the sending GPU and its network port; when that leg is
      // shared with other transfers, halfway between the receiving port and its GPU instead.
      const leg = (i: number) =>
        Math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1]);
      const tagAt = tagOnLastLeg ? lengthOf(points) - leg(points.length - 2) / 2 : leg(0) / 2;
      return { points, tagAt, cross: true };
    }
    const points = trim(
      star ? curve(top(from), top(to), 0.16) : offsetLine([top(from), top(to)], 4),
      17,
      19,
    );
    return { points, tagAt: lengthOf(points) / 2, cross: false };
  };

  let transfers: Transfer[] = [];
  let style: ViewEdge['style'] = 'done';
  let buffers: Chunk[][] | null = null;
  let before: Chunk[][] | null = null;
  if (step === 0) buffers = result.ring.buffers[0];
  if (step === 1) {
    buffers = result.central.buffers[round];
    before = round > 0 ? result.central.buffers[round - 1] : null;
    transfers = result.central.transfers[Math.max(0, round - 1)];
    style = round > 0 ? 'done' : 'next';
  }
  if (step === 2 || step === 3) {
    const base = step === 2 ? 0 : gpus - 1;
    buffers = result.ring.buffers[base + round];
    before = round > 0 ? result.ring.buffers[base + round - 1] : null;
    transfers = result.ring.transfers[base + Math.max(0, round - 1)];
    style = round > 0 ? 'done' : 'next';
  }
  // In the central broadcast GPU 0 sends to every GPU of the other machine over one first leg.
  const crossSends = (from: number) =>
    transfers.filter((t) => t.from === from && node(t.to) !== node(from)).length;
  let edges: ViewEdge[] = transfers.map((t) => ({
    key: `${t.phase}:${t.from}:${t.to}`,
    from: t.from,
    to: t.to,
    ...route(t.from, t.to, step === 1, crossSends(t.from) > 1),
    label: t.phase === 'collect' ? `g${t.from}` : t.phase === 'broadcast' ? 'G' : `[${t.chunk}]`,
    style,
    phase: t.phase,
    arrival: 1,
  }));
  if (step === 4)
    edges = result.timing.edges.map((e) => ({
      key: `ring:${e.from}:${e.to}`,
      from: e.from,
      to: e.to,
      ...route(e.from, e.to, false),
      label: `${fmt(e.duration)} u`,
      style: e.wait > 1e-9 ? 'ring' : 'slow',
      phase: 'ring',
      arrival: e.duration,
    }));
  return { centers, edges, buffers, before };
}

/** Brightness of a chunk: how many GPUs' gradients it already contains. */
const shareOf = (chunk: Chunk, gpus: number) =>
  gpus > 1 ? (chunk.sources.length - 1) / (gpus - 1) : 1;
function chunkFill(chunk: Chunk, gpus: number) {
  const share = shareOf(chunk, gpus);
  return `hsl(192 ${55 + share * 25}% ${24 + share * 50}%)`;
}

function Gpu({
  id,
  center,
  chunks,
  gpus,
  waiting,
}: {
  id: number;
  center: Point;
  chunks: Chunk[] | null;
  gpus: number;
  waiting: boolean;
}) {
  const [u, v] = center;
  const at = (du: number, dv: number, z = GPU_HEIGHT) => iso(u + du, v + dv, z);
  const face = (u0: number, u1: number, v0: number, v1: number) =>
    polygon([at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)]);
  // Memory (HBM) strips on both sides of the die hold the gradient buffer: the left strip the
  // first half of the chunks, the right strip the second half. Each strip is drawn in at least
  // two pieces, so no single small shape spans the die and its number.
  const perStrip = chunks && chunks.length > 1 ? chunks.length / 2 : 1;
  const pieces = Math.max(2, perStrip);
  const chunkOf = (strip: number, piece: number) => {
    if (!chunks) return null;
    if (chunks.length === 1) return chunks[0];
    return chunks[strip * perStrip + Math.floor((piece * perStrip) / pieces)];
  };
  const segment = (strip: number, piece: number) => {
    const span = 18 / pieces;
    const [u0, u1] = strip === 0 ? [-14, -9] : [9, 14];
    return face(u0, u1, -9 + piece * span + 0.6, -9 + (piece + 1) * span - 0.6);
  };
  const [dieX, dieY] = at(0, 0);
  return (
    <g className={`sync-gpu ${waiting ? 'sync-gpu-waiting' : ''}`}>
      <polygon
        className="circuit-package-side"
        points={polygon([at(-17, 13), at(17, 13), at(17, 13, 0), at(-17, 13, 0)])}
      />
      <polygon
        className="circuit-package-side circuit-package-side-right"
        points={polygon([at(17, -13), at(17, 13), at(17, 13, 0), at(17, -13, 0)])}
      />
      <polygon className="circuit-package-top" points={face(-17, 17, -13, 13)} />
      <polygon className="circuit-die" points={face(-6, 6, -8, 8)} />
      {[0, 1].map((strip) =>
        Array.from({ length: pieces }, (_, piece) => {
          const chunk = chunkOf(strip, piece);
          return (
            <polygon
              key={`${strip}:${piece}`}
              className={`circuit-hbm ${chunk && chunk.sources.length === gpus ? 'sync-hbm-full' : ''}`}
              points={segment(strip, piece)}
              style={chunk ? { fill: chunkFill(chunk, gpus) } : undefined}
            />
          );
        }),
      )}
      <text className="sync-gpu-id" x={dieX} y={dieY + 3.4} textAnchor="middle">
        {id}
      </text>
    </g>
  );
}

function ClusterView(props: SyncProps & { progress: number }) {
  const { state, result, progress } = props;
  const { gpus, topology, slowdown } = state.config;
  const { step } = state;
  const { centers, edges, buffers, before } = viewOf(props);
  const animating = progress < 1;
  const shown = animating && before ? before : buffers;
  const roundTime = result.timing.round;
  const time = progress * roundTime;
  const arrived = (edge: ViewEdge) => step !== 4 || time >= edge.arrival - 1e-9;
  const waiting = new Set(
    step === 4
      ? edges
          .filter((e) => e.style === 'ring' && (!animating || (arrived(e) && progress < 1)))
          .map((e) => e.to)
      : [],
  );
  const twoNodes = topology !== 'single';
  const cable: Point[] = [iso(NIC_U[0], NIC_V, 3), iso(NIC_U[1], NIC_V, 3)];
  const cableMid = pointAt(cable, lengthOf(cable) / 2);
  const shardSize = 8 / gpus;
  return (
    <>
      <defs>
        {['intra', 'cross', 'slow', 'next'].map((kind) => (
          <marker
            key={kind}
            id={`sync-arrow-${kind}`}
            className={`sync-arrow-${kind}`}
            viewBox="0 0 8 8"
            refX="7"
            refY="4"
            markerWidth="7"
            markerHeight="7"
            orient="auto-start-reverse"
          >
            <path d="M0 0.6 L7.4 4 L0 7.4 Z" />
          </marker>
        ))}
      </defs>
      {boardsFor(topology).map(([u0, u1]) => {
        const grid: string[] = [];
        for (let u = u0 + 20; u < u1 - 4; u += 20)
          grid.push(pathOf([iso(u, 4), iso(u, BOARD_DEPTH - 4)]));
        for (let v = 20; v < BOARD_DEPTH - 4; v += 20)
          grid.push(pathOf([iso(u0 + 4, v), iso(u1 - 4, v)]));
        return (
          <g key={u0} className="circuit-board">
            <polygon
              className="circuit-board-side"
              points={polygon([
                iso(u0, BOARD_DEPTH),
                iso(u1, BOARD_DEPTH),
                iso(u1, BOARD_DEPTH, -7),
                iso(u0, BOARD_DEPTH, -7),
              ])}
            />
            <polygon
              className="circuit-board-side circuit-board-side-right"
              points={polygon([
                iso(u1, 0),
                iso(u1, BOARD_DEPTH),
                iso(u1, BOARD_DEPTH, -7),
                iso(u1, 0, -7),
              ])}
            />
            <polygon
              className="circuit-board-top"
              points={polygon([iso(u0, 0), iso(u1, 0), iso(u1, BOARD_DEPTH), iso(u0, BOARD_DEPTH)])}
            />
            <path className="circuit-board-grid" d={grid.join(' ')} />
          </g>
        );
      })}
      {twoNodes ? (
        <>
          <text
            className="circuit-board-label"
            x={iso(0, 0)[0]}
            y={iso(0, 0)[1] - 10}
            textAnchor="middle"
          >
            {T('机器 A')}
          </text>
          <text
            className="circuit-board-label"
            x={iso(NIC_U[1], 0)[0]}
            y={iso(NIC_U[1], 0)[1] - 10}
            textAnchor="middle"
          >
            {T('机器 B')}
          </text>
          {[0, 1].map((side) => {
            const u = side === 0 ? NIC_U[0] - 12 : NIC_U[1];
            const box = (z: number) => [
              iso(u, NIC_V - 8, z),
              iso(u + 12, NIC_V - 8, z),
              iso(u + 12, NIC_V + 8, z),
              iso(u, NIC_V + 8, z),
            ];
            return <polygon key={side} className="circuit-nic" points={polygon(box(5))} />;
          })}
          <path className="circuit-cable" d={pathOf(cable)} />
          <path className="circuit-cable-core" d={pathOf(cable)} />
          <path
            className="circuit-leader"
            d={pathOf([cableMid, [cableMid[0] + 36, 100], [298, 100]])}
          />
          <FitText className="circuit-callout" x={302} y={96} width={170} grow="up">
            {T('跨机网络 · 慢 {#0} 倍', slowdown)}
          </FitText>
        </>
      ) : (
        <text
          className="circuit-board-label"
          x={iso(0, 0)[0]}
          y={iso(0, 0)[1] - 10}
          textAnchor="middle"
        >
          {T('单机 · {#0} 张卡', gpus)}
        </text>
      )}
      {centers.map((center, gpu) => (
        <Gpu
          key={gpu}
          id={gpu}
          center={center}
          chunks={shown ? shown[gpu] : null}
          gpus={gpus}
          waiting={waiting.has(gpu)}
        />
      ))}
      {step === 0 &&
        centers.map((center, gpu) => {
          const [x, y] = iso(center[0], center[1], GPU_HEIGHT);
          const tokens = state.input.tokens
            .slice(gpu * shardSize, (gpu + 1) * shardSize)
            .map((t) => TOKEN_NAMES[t])
            .join(' ');
          return <Tag key={gpu} at={[x, y - 24]} label={tokens} className="sync-tag-tokens" />;
        })}
      {edges.map((edge) => {
        const kind =
          edge.style === 'next'
            ? 'next'
            : edge.style === 'slow'
              ? 'slow'
              : edge.cross
                ? 'cross'
                : 'intra';
        return (
          <path
            key={edge.key}
            className={`sync-edge sync-edge-${kind} sync-phase-${edge.phase}`}
            d={pathOf(edge.points)}
            markerEnd={`url(#sync-arrow-${kind})`}
          />
        );
      })}
      {edges.map((edge) => {
        if (animating && edge.style === 'done') return null;
        const tagClass =
          edge.style === 'next'
            ? 'sync-tag-next'
            : edge.style === 'slow'
              ? 'sync-tag-slow'
              : `sync-tag-${edge.phase}`;
        return (
          <Tag
            key={edge.key}
            at={pointAt(edge.points, edge.tagAt)}
            label={edge.label}
            className={tagClass}
          />
        );
      })}
      {animating &&
        edges
          .filter((edge) => edge.style !== 'next')
          .map((edge) => {
            const share = step === 4 ? Math.min(1, time / edge.arrival) : ease(progress);
            const [x, y] = pointAt(edge.points, share * lengthOf(edge.points));
            const label = step === 4 ? '' : edge.label;
            const width = Math.max(14, textWidth(label, 9) + 8);
            return (
              <g key={edge.key} className={`circuit-packet sync-packet-${edge.phase}`}>
                <rect x={x - width / 2} y={y - 6.5} width={width} height={13} rx={3} />
                {label && (
                  <text x={x} y={y + 3.2} textAnchor="middle">
                    {label}
                  </text>
                )}
              </g>
            );
          })}
    </>
  );
}

/** Words for the current sub-step; also the accessible description of the drawing. */
/** Sentences run together in Chinese and need a space in English and German. */
const sentences = (...parts: string[]) => parts.filter(Boolean).join(LOCALE === 'zh' ? '' : ' ');

function statusText({ state, result }: SyncProps) {
  const { gpus } = state.config;
  const round = state.input.round;
  const last = roundCount(state.step, gpus);
  switch (state.step) {
    case 0:
      return T(
        '{#0} 张卡、每卡 {#1} 个 token：参数相同，数据不同，所以本地梯度各不相同。',
        gpus,
        8 / gpus,
      );
    case 1:
      return round === 0
        ? T('起点：每张卡只有自己的梯度。下一阶段，其余卡把整份梯度发给 GPU 0。')
        : round === 1
          ? T('汇集完成：GPU 0 收到 {#0} 份梯度，加出总和 G。下一阶段，把 G 发回各卡。', gpus - 1)
          : T('广播完成：每张卡都拿到了总和 G。');
    case 2:
      return round === 0
        ? T('开始前：每张卡只有自己的梯度。第 1 轮，环上位置 k 发出第 k 块。')
        : sentences(
            T(
              'Reduce-Scatter 第 {#0} / {#1} 轮：每张卡把一块发给环上的下一张卡，对方加到自己的同号块上。',
              round,
              last,
            ),
            round === last ? T('每张卡已各持有一块完整总和。') : '',
          );
    case 3:
      return round === 0
        ? T('开始前：每张卡各有一块完整总和，其余块还是部分和。')
        : sentences(
            T('All-Gather 第 {#0} / {#1} 轮：完整的块沿环往下传，接收方直接覆盖。', round, last),
            round === last ? T('每张卡都有了完整的总和 G。') : '',
          );
    case 4: {
      const t = result.timing;
      const waits = t.edges.filter((e) => e.wait > 1e-9);
      return sentences(
        T(
          '一轮 = 最慢的边 {#0} u；一次 AllReduce = {#1} 轮 × {#0} u = {#2} u。',
          fmt(t.round),
          t.rounds,
          fmt(t.total),
        ),
        waits.length
          ? T(
              '每轮有 {#0} 张卡先收完，最多空等 {#1} u。',
              waits.length,
              fmt(Math.max(...waits.map((e) => e.wait))),
            )
          : T('各条边同时到达，没有卡在等。'),
      );
    }
    default: {
      const { off, on } = result.timeline;
      return T(
        '一步训练：不重叠 {#0} u，重叠 {#1} u；当前{#2}，利用率 {#3}%。',
        fmt(off.stepTime),
        fmt(on.stepTime),
        state.config.overlap ? T('已打开重叠') : T('未打开重叠'),
        fmt((state.config.overlap ? on : off).utilization * 100, 1),
      );
    }
  }
}

const HEADINGS = [
  () => T('数据并行：同一份参数，不同的数据'),
  () => T('集中式：汇到 GPU 0，再发回'),
  () => T('环形 AllReduce · Reduce-Scatter'),
  () => T('环形 AllReduce · All-Gather'),
  () => T('拓扑：一轮等最慢的边'),
  () => T('一步训练的时间线'),
];

export function ClusterDiagram(
  props: SyncProps & {
    pulse: Pulse | null;
    reducedMotion: boolean;
    onRound: (delta: number) => void;
    onRestart: () => void;
    onDemo: () => void;
  },
) {
  const { state, result, pulse, reducedMotion, onRound, onRestart, onDemo } = props;
  const { step } = state;
  const round = state.input.round;
  const rounds = roundCount(step, state.config.gpus);
  const active =
    !reducedMotion && pulse !== null && pulse.step === step && pulse.round === round
      ? pulse.id
      : null;
  const progress = useProgress(active, DURATION[step] / Math.max(0.5, state.view.speed));
  const status = statusText(props);
  const buffers =
    step === 1
      ? result.central.buffers[round]
      : step === 2
        ? result.ring.buffers[round]
        : step === 3
          ? result.ring.buffers[state.config.gpus - 1 + round]
          : null;
  return (
    <div className="sync-diagram">
      <div className="circuit-screen">
        <div className="circuit-heading">
          <strong>{HEADINGS[step]()}</strong>
          <span>{T('{#0} 卡 · {#1}', state.config.gpus, topologyName(state.config.topology))}</span>
        </div>
        {step === 5 ? (
          <SyncTimeline
            state={state}
            result={result}
            progress={active === null ? null : progress}
          />
        ) : (
          <svg className="circuit-svg" viewBox="0 0 480 310" role="img" aria-label={status}>
            <title>{HEADINGS[step]()}</title>
            <ClusterView
              state={state}
              result={result}
              onChange={props.onChange}
              progress={progress}
            />
          </svg>
        )}
        <p className="circuit-status" role="status">
          {status}
        </p>
        {buffers && (
          <div className="exp-table-wrap sync-buffer-wrap">
            <p className="sync-buffer-note">
              {step === 1
                ? T('数字 = 这份梯度已含几张卡的梯度（{#0} 为完整总和）', state.config.gpus)
                : T('数字 = 这一块已含几张卡的梯度（{#0} 为完整总和）', state.config.gpus)}
            </p>
            <table className="sync-buffers" aria-label={T('各卡缓冲区：每块已含几张卡的梯度')}>
              <thead>
                <tr>
                  <th scope="col">GPU</th>
                  {buffers[0].map((_, c) => (
                    <th key={c} scope="col">
                      {buffers[0].length === 1 ? T('整份') : `[${c}]`}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {buffers.map((chunks, gpu) => (
                  <tr key={gpu}>
                    <th scope="row">{gpu}</th>
                    {chunks.map((chunk, c) => (
                      <td
                        key={c}
                        className={`${chunk.sources.length === state.config.gpus ? 'sync-full' : ''} ${
                          shareOf(chunk, state.config.gpus) > 0.5 ? 'sync-bright' : ''
                        }`}
                        style={{ background: chunkFill(chunk, state.config.gpus) }}
                      >
                        {chunk.sources.length}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <ul className="circuit-legend" aria-label={T('图例')}>
          {step === 5 ? (
            <>
              <li>
                <i className="circuit-swatch sync-swatch-compute" />
                {T('计算：前向 F、反向 B')}
              </li>
              <li>
                <i className="circuit-swatch sync-swatch-sync" />
                {T('通信：每层一次 AllReduce')}
              </li>
              <li>
                <i className="circuit-swatch sync-swatch-idle" />
                {T('斜线：卡在空等')}
              </li>
            </>
          ) : (
            <>
              <li>
                <i className="circuit-line sync-line-intra" />
                {T('机内链路')}
              </li>
              <li>
                <i className="circuit-line sync-line-cross" />
                {T('跨机：经网卡和网络')}
              </li>
              {step === 4 ? (
                <>
                  <li>
                    <i className="circuit-line sync-line-slow" />
                    {T('本轮最慢的边')}
                  </li>
                  <li>
                    <i className="circuit-swatch sync-swatch-wait" />
                    {T('虚线框：先收完、在空等的卡')}
                  </li>
                </>
              ) : (
                <>
                  <li>
                    <i className="circuit-swatch sync-swatch-hbm" />
                    {T('显存条越亮，这一块已含的梯度越多')}
                  </li>
                  {step > 0 && <li>{T('[c] 第 c 块 · g1 第 1 张卡的梯度 · G 总和')}</li>}
                </>
              )}
            </>
          )}
        </ul>
      </div>
      {step > 0 && (
        <div className="circuit-controls">
          {rounds > 0 ? (
            <>
              <button
                className="button secondary"
                disabled={round === 0}
                onClick={() => onRound(-1)}
              >
                {step === 1 ? T('◀ 上一阶段') : T('◀ 上一轮')}
              </button>
              <span className="circuit-counter" aria-live="polite">
                {step === 1
                  ? T('阶段 {#0} / {#1}', round, rounds)
                  : T('第 {#0} / {#1} 轮', round, rounds)}
              </span>
              <button
                className="button secondary"
                disabled={round === rounds}
                onClick={() => onRound(1)}
              >
                {step === 1 ? T('下一阶段 ▶') : T('下一轮 ▶')}
              </button>
              <button className="lesson-text-button" disabled={round === 0} onClick={onRestart}>
                {T('⟲ 本步从头')}
              </button>
            </>
          ) : (
            <button className="button secondary" onClick={onDemo} disabled={reducedMotion}>
              {step === 4 ? T('▶ 演示一轮传输') : T('▶ 播放一步训练')}
            </button>
          )}
          {reducedMotion && rounds === 0 && (
            <span className="circuit-counter">{T('已减少动态效果：直接显示结果。')}</span>
          )}
        </div>
      )}
    </div>
  );
}
