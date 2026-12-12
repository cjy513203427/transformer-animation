import { formatNumber as fmt } from '../../math/attention';
import {
  D_MODEL,
  ELEMENT_BYTES,
  EXPERTS,
  PARALLEL_STAGES,
  TOKENS,
  expertDeviceOf,
  homeDeviceOf,
  parallelSchedule,
  type MoEResult,
  type ParallelMessage,
  type ParallelStageName,
} from '../../math/moe';
import type { MoEState } from '../../state/moe';
import { Slab, Tag, type Box } from '../../components/CircuitParts';
import { FitText } from '../../components/FitText';
import {
  isoProjector,
  lengthOf,
  offsetLine,
  pathOf,
  pointAt,
  polygon,
  textWidth,
  type Point,
} from '../../components/isometric';
import { ease, span, useProgress } from '../../components/useProgress';
import { LOCALE, T } from '../../i18n';

/** One requested animation: what moves or computes in `stage`. */
export interface ParallelPulse {
  id: number;
  stage: number;
}

type P3 = [u: number, v: number, z: number];

const iso = isoProjector(97, 20, 1.24);
/** One stage's animation at 1× speed, in ms. */
const DURATION = 2200;
const DEPTH = 82;
const SPLIT_WIDTH = 150;
const GAP = 44;
const FULL_WIDTH = 2 * SPLIT_WIDTH + GAP;
/**
 * Back row: one slot per token, its input x beside its output y, so a result visibly comes home to
 * the token it belongs to. Front row: the experts. Traces run in the aisle between the rows.
 */
const ROW_T = 19;
const ROW_E = 57;
const AISLE = 37;
/** x sits left of the slot's centre and y right of it. */
const PAIR = 15;
/** The link port sits in the aisle, just inside each package's edge that faces the other device. */
const PORT_U = [SPLIT_WIDTH - 5, SPLIT_WIDTH + GAP + 5];
const TILE: [number, number] = [13, 9];
const BLOCK: [number, number] = [18, 12];
const TILE_Z = 1.4;
const BLOCK_Z = 7;
const TRACE_Z = 0.6;
/** The compute and combine stages switch their state halfway through the animation. */
const HALFWAY = 0.5;

const range = (n: number) => Array.from({ length: n }, (_, i) => i);
const vec = (values: number[]) => '[' + values.map((v) => fmt(v)).join(', ') + ']';
/** Sentences run together in Chinese and need a space in English and German. */
const sentences = (...parts: string[]) => parts.filter(Boolean).join(LOCALE === 'zh' ? '' : ' ');

interface Slot {
  u: number;
  device: number;
}
interface Layout {
  split: boolean;
  packages: Box[];
  token: Slot[];
  expert: Slot[];
  /** The shared expert's copy on each device, when it is switched on. */
  shared: Slot[];
}

/** Where every part sits, from the same placement rule the computation uses. */
function layoutOf(state: MoEState): Layout {
  const { topology, sharedExpert } = state.config;
  const split = topology === 'split';
  const packages: Box[] = split
    ? [
        [0, SPLIT_WIDTH, 0, DEPTH],
        [SPLIT_WIDTH + GAP, FULL_WIDTH, 0, DEPTH],
      ]
    : [[0, FULL_WIDTH, 0, DEPTH]];
  const layout: Layout = { split, packages, token: [], expert: [], shared: [] };
  packages.forEach(([u0, u1], device) => {
    // Leave room for the port on the side that faces the other device.
    const a = u0 + (split && device === 1 ? 16 : 8);
    const b = u1 - (split && device === 0 ? 16 : 8);
    const column = (i: number, n: number) => a + ((b - a) * (i + 0.5)) / n;
    const tokens = range(TOKENS).filter((t) => homeDeviceOf(t, topology) === device);
    tokens.forEach((t, i) => (layout.token[t] = { u: column(i, tokens.length), device }));
    const row: (number | 'S')[] = range(EXPERTS).filter(
      (e) => expertDeviceOf(e, topology) === device,
    );
    // The shared expert never uses the link, so it sits on the side away from the port.
    if (sharedExpert) {
      if (split && device === 0) row.unshift('S');
      else row.push('S');
    }
    row.forEach((item, i) => {
      const slot = { u: column(i, row.length), device };
      if (item === 'S') layout.shared[device] = slot;
      else layout.expert[item] = slot;
    });
  });
  return layout;
}

/**
 * The trace a message follows along the aisle, like a circuit board: x tile → expert block for
 * dispatch, expert block → y tile for return; a remote message passes both ports and the link.
 */
function routeOf(layout: Layout, m: ParallelMessage, phase: 'dispatch' | 'return'): Point[] {
  const slot = layout.token[m.token].u;
  const z = TRACE_Z;
  const tile: P3 = [phase === 'dispatch' ? slot - PAIR : slot + PAIR, ROW_T + TILE[1], z];
  const block: P3 = [layout.expert[m.expert].u, ROW_E - BLOCK[1], z];
  const [start, end] = phase === 'dispatch' ? [tile, block] : [block, tile];
  const points: P3[] = [start, [start[0], AISLE, z]];
  if (m.remote) points.push([PORT_U[m.from], AISLE, z], [PORT_U[m.to], AISLE, z]);
  points.push([end[0], AISLE, z], end);
  const projected = points
    .filter((p, i) => i === 0 || p[0] !== points[i - 1][0] || p[1] !== points[i - 1][1])
    .map(([u, v, h]) => iso(u, v, h));
  // Opposite directions share the link: each keeps to its own side.
  return offsetLine(projected, 2.2);
}

/** Packets leave a little apart so they can be told apart; a real exchange sends them together. */
const windowOf = (i: number) => ({ from: 0.07 * i, to: 0.07 * i + 0.42 });

function stageName(name: ParallelStageName) {
  switch (name) {
    case 'route':
      return T('路由结果');
    case 'dispatch':
      return T('分发 Dispatch');
    case 'compute':
      return T('专家计算');
    case 'return':
      return T('返回 Return');
    default:
      return T('合并 Combine');
  }
}

/** What the stage does, in words; also the accessible description of the drawing. */
function statusText(state: MoEState, result: MoEResult, name: ParallelStageName) {
  const split = state.config.topology === 'split';
  const executed = result.packets.length;
  const remote = result.traffic.remoteAssignments;
  const local = executed - remote;
  switch (name) {
    case 'route':
      return sentences(
        split
          ? T(
              'Router 在 token 所在的设备上选好专家：t0、t2 在设备 0，t1、t3 在设备 1；E0、E1 在设备 0，E2、E3 在设备 1。',
            )
          : T('单设备：4 个 token 和 4 个专家都在设备 0。'),
        split
          ? T('要执行的 {#0} 个分支里，{#1} 个要跨设备。', executed, remote)
          : T('要执行的 {#0} 个分支全在本地。', executed),
        result.droppedPackets.length
          ? T('另有 {#0} 个分支超出容量被丢弃，不会发送。', result.droppedPackets.length)
          : '',
      );
    case 'dispatch':
      return sentences(
        T('Dispatch：每个分支把 x_t（{#0} 个数）交给专家所在的设备，专家权重留在原地。', D_MODEL),
        split
          ? T(
              '{#0} 份跨设备，每份 {#1} B，共 {#2} B；{#3} 份在本地交接，不经链路。',
              remote,
              D_MODEL * ELEMENT_BYTES,
              result.traffic.dispatchBytes,
              local,
            )
          : T('{#0} 份都在设备 0 内交接，链路 0 B。', local),
      );
    case 'compute': {
      const batches = range(EXPERTS).map((e) => ({
        e,
        tokens: result.packets.filter((p) => p.expert === e).map((p) => p.token),
      }));
      const working = batches.filter((b) => b.tokens.length);
      const idle = batches.filter((b) => !b.tokens.length);
      return sentences(
        working.length
          ? T(
              '各专家只计算收到的行：{#0}。',
              working
                .map((b) => `E${b.e} ← ${b.tokens.map((t) => `t${t}`).join(' ')}`)
                .join(T('；')),
            )
          : T('没有要执行的分支。'),
        idle.length ? T('{#0} 空闲。', idle.map((b) => `E${b.e}`).join(T('、'))) : '',
        split ? T('两台设备同时计算，链路上没有数据。') : '',
        !state.config.sharedExpert
          ? ''
          : split
            ? T('本例在每台设备上各放一份共享专家的权重，它直接处理本地 token，不经链路。')
            : T('共享专家直接处理全部 {#0} 个 token。', TOKENS),
      );
    }
    case 'return':
      return sentences(
        T('Return：专家输出 E(x_t) 带着 token 编号回到原设备。'),
        split
          ? T('{#0} 份跨设备，共 {#1} B。', remote, result.traffic.returnBytes)
          : T('全部在设备 0 内交回，链路 0 B。'),
        T('本例在原设备上乘门值，门值不随数据发送。'),
      );
    default:
      return sentences(
        state.config.sharedExpert
          ? T(
              'Combine：原设备按 token 编号把 g·E(x) 相加，再加上共享专家的输出；y 的行顺序仍是 t0、t1、t2、t3。',
            )
          : T('Combine：原设备按 token 编号把 g·E(x) 相加；y 的行顺序仍是 t0、t1、t2、t3。'),
        T(
          '链路合计：Dispatch {#0} B + Return {#1} B = {#2} B。',
          result.traffic.dispatchBytes,
          result.traffic.returnBytes,
          result.traffic.totalBytes,
        ),
      );
  }
}

/** The observed token's numbers at this stage, so each picture can be checked by hand. */
function traceText(
  state: MoEState,
  result: MoEResult,
  output: number[][],
  name: ParallelStageName,
) {
  const t = state.input.token;
  const { topology } = state.config;
  const run = result.packets.filter((p) => p.token === t);
  const shared = result.sharedOutputs;
  let body: string;
  switch (name) {
    case 'route':
      body = result.selected[t]
        .map((e) =>
          result.droppedMatrix[t][e]
            ? T('E{#0}（超出容量，丢弃）', e)
            : T(
                'E{#0}（g = {#1}，设备 {#2}）',
                e,
                fmt(result.gates[t][e]),
                expertDeviceOf(e, topology),
              ),
        )
        .join(T('、'));
      break;
    case 'dispatch':
      body = run.length
        ? T(
            'x{#0} = {#1} 发往 {#2}',
            t,
            vec(result.x[t]),
            run
              .map((p) =>
                p.remote
                  ? T('E{#0}（跨设备，{#1} B）', p.expert, D_MODEL * ELEMENT_BYTES)
                  : T('E{#0}（本地）', p.expert),
              )
              .join(T('、')),
          )
        : T('没有要执行的分支，不发送数据');
      break;
    case 'compute':
      body =
        [
          ...run.map((p) => `E${p.expert}(x${t}) = ${vec(p.output)}`),
          ...(shared ? [`S(x${t}) = ${vec(shared[t])}`] : []),
        ].join(T('；')) || T('没有要执行的分支');
      break;
    case 'return':
      body = run.length
        ? T(
            '{#0} 回到设备 {#1}',
            run.map((p) => `E${p.expert}(x${t})`).join(T('、')),
            homeDeviceOf(t, topology),
          )
        : T('没有要送回的输出');
      break;
    default: {
      const terms = [
        ...run.map((p) => `${fmt(p.gate)}·E${p.expert}(x${t})`),
        ...(shared ? [`S(x${t})`] : []),
      ];
      body = terms.length
        ? `y${t} = ${terms.join(' + ')} = ${vec(output[t])}`
        : T('y{#0} = {#1}：所有分支都被丢弃，这一层 MoE 对 t{#0} 的输出为 0', t, vec(output[t]));
    }
  }
  return T('追踪 t{#0}：{#1}。', t, body);
}

function Tile({
  u,
  v,
  className,
  label,
}: {
  u: number;
  v: number;
  className: string;
  label: string;
}) {
  const [x, y] = iso(u, v, TILE_Z);
  return (
    <g className={className}>
      <Slab
        iso={iso}
        box={[u - TILE[0], u + TILE[0], v - TILE[1], v + TILE[1]]}
        z0={0}
        z1={TILE_Z}
        top="moe-chip-tile-top"
        side="moe-chip-tile-side"
      />
      <text className="moe-chip-name" x={x} y={y + 3.5} textAnchor="middle">
        {label}
      </text>
    </g>
  );
}

function Block({ u, className, label }: { u: number; className: string; label: string }) {
  const [x, y] = iso(u, ROW_E, BLOCK_Z);
  return (
    <g className={className}>
      <Slab
        iso={iso}
        box={[u - BLOCK[0], u + BLOCK[0], ROW_E - BLOCK[1], ROW_E + BLOCK[1]]}
        z0={0}
        z1={BLOCK_Z}
        top="circuit-die"
        side="moe-chip-block-side"
      />
      <text className="moe-chip-name moe-chip-name-dark" x={x} y={y + 3.5} textAnchor="middle">
        {label}
      </text>
    </g>
  );
}

/** Screen point just above a part's back corner: the tags on token slots go there. */
const above = (u: number, v: number, half: [number, number], z: number): Point => {
  const [x] = iso(u, v, z);
  const [, y] = iso(u - half[0], v - half[1], z);
  return [x, y - 9];
};
/** Screen point just below a part's front corner: the tags on experts go there. */
const below = (u: number, v: number, half: [number, number]): Point => {
  const [x] = iso(u, v, 0);
  const [, y] = iso(u + half[0], v + half[1], 0);
  return [x, y + 11];
};

export function ExpertParallel({
  state,
  result,
  pulse,
  reducedMotion,
  onStage,
}: {
  state: MoEState;
  result: MoEResult;
  pulse: ParallelPulse | null;
  reducedMotion: boolean;
  onStage: (delta: number) => void;
}) {
  const stage = state.input.stage;
  const name = PARALLEL_STAGES[stage];
  const last = PARALLEL_STAGES.length - 1;
  const layout = layoutOf(state);
  const { split } = layout;
  const schedule = parallelSchedule(result);
  const dispatch = schedule.stages[1].messages;
  const back = schedule.stages[3].messages;
  const active =
    !reducedMotion && pulse !== null && pulse.stage === stage && stage > 0 ? pulse.id : null;
  const progress = useProgress(active, DURATION / Math.max(0.5, state.view.speed));
  const animating = progress < 1;
  const moving = name === 'dispatch' ? dispatch : name === 'return' ? back : [];
  const arrived = (i: number) => !animating || progress >= windowOf(i).to;
  // Messages that have reached the far end so far: all of an earlier phase, none of a later one.
  const sofar = (phase: number, list: ParallelMessage[]) =>
    stage < phase ? [] : stage > phase ? list : list.filter((_, i) => arrived(i));
  const inbox = sofar(1, dispatch);
  const returned = sofar(3, back);
  const halfway = !animating || progress >= HALFWAY;
  const computed = stage > 2 || (stage === 2 && halfway);
  const combined = stage === 4 && halfway;
  const busy = stage === 2 && animating && progress > 0.1 && progress < 0.85;
  const traced = state.input.token;
  const status = statusText(state, result, name);
  const routes =
    name === 'route' || name === 'dispatch'
      ? dispatch.map((m) => ({ m, phase: 'dispatch' as const }))
      : name === 'return'
        ? back.map((m) => ({ m, phase: 'return' as const }))
        : [];
  const bytesOf = (list: ParallelMessage[]) => list.reduce((sum, m) => sum + m.bytes, 0);
  const cell = (list: ParallelMessage[]) => T('{#0} 份 · {#1} B', list.length, bytesOf(list));
  const cable: Point[] = [iso(SPLIT_WIDTH, AISLE, 2), iso(SPLIT_WIDTH + GAP, AISLE, 2)];
  const cableMid = pointAt(cable, lengthOf(cable) / 2);
  const tokenTag = (t: number) =>
    '→ ' +
    result.selected[t].map((e) => (result.droppedMatrix[t][e] ? `×E${e}` : `E${e}`)).join(' ');
  return (
    <div className="moe-chip">
      <div className="circuit-screen">
        <div className="circuit-heading">
          <strong>
            {split ? T('专家并行：两台设备直接交换激活') : T('单设备：所有分支都在本地')}
          </strong>
          <span>{T('{#0} 个 token · Top-{#1} · 每个数按 4 B 计', TOKENS, state.config.topK)}</span>
        </div>
        <svg className="circuit-svg" viewBox="0 0 480 300" role="img" aria-label={status}>
          <title>
            {split
              ? T('两台设备上的 MoE 层：token、专家与设备间链路')
              : T('一台设备上的 MoE 层：token 与专家')}
          </title>
          {layout.packages.map((box, device) => {
            const [u0, u1, v0, v1] = box;
            const grid: string[] = [];
            for (let u = u0 + 16; u < u1 - 4; u += 16)
              grid.push(pathOf([iso(u, v0 + 3), iso(u, v1 - 3)]));
            for (let v = v0 + 16; v < v1 - 4; v += 16)
              grid.push(pathOf([iso(u0 + 3, v), iso(u1 - 3, v)]));
            // Device 0 is named beside its left edge, device 1 above its far end: the tags over
            // the token slots, near each package's back corner, stay clear.
            const [lx, ly] = device === 0 ? iso(0, 30) : iso(u1 - 12, 0);
            return (
              <g key={device}>
                <Slab
                  iso={iso}
                  box={box}
                  z0={-6}
                  z1={0}
                  top="circuit-package-top"
                  side="circuit-package-side"
                />
                <path className="circuit-board-grid" d={grid.join(' ')} />
                <text
                  className="circuit-board-label"
                  x={device === 0 ? lx - 8 : lx + 10}
                  y={device === 0 ? ly - 2 : ly - 22}
                  textAnchor="end"
                >
                  {T('设备 {#0}', device)}
                </text>
              </g>
            );
          })}
          {split && (
            <>
              {PORT_U.map((u, device) => (
                <polygon
                  key={device}
                  className="circuit-nic"
                  points={polygon([
                    iso(u - 5, AISLE - 7, 3),
                    iso(u + 5, AISLE - 7, 3),
                    iso(u + 5, AISLE + 7, 3),
                    iso(u - 5, AISLE + 7, 3),
                  ])}
                />
              ))}
              <path className="circuit-cable" d={pathOf(cable)} />
              <path className="circuit-cable-core" d={pathOf(cable)} />
            </>
          )}
          {routes.map(({ m, phase }) => (
            <path
              key={`${phase}:${m.token}:${m.expert}`}
              className={[
                'moe-chip-route',
                name === 'route'
                  ? 'moe-chip-route-planned'
                  : phase === 'dispatch'
                    ? 'moe-chip-route-x'
                    : 'moe-chip-route-out',
                m.remote ? '' : 'moe-chip-route-local',
                m.token === traced ? 'moe-chip-route-traced' : '',
              ]
                .filter(Boolean)
                .join(' ')}
              d={pathOf(routeOf(layout, m, phase))}
            />
          ))}
          {range(TOKENS).map((t) => (
            <Tile
              key={`x${t}`}
              u={layout.token[t].u - PAIR}
              v={ROW_T}
              label={`x${t}`}
              className={`moe-chip-tile moe-chip-tile-x ${t === traced ? 'moe-chip-traced' : ''}`}
            />
          ))}
          {range(EXPERTS).map((e) => {
            const load = inbox.filter((m) => m.expert === e).length;
            const classes = [
              'moe-chip-expert',
              stage >= 1 && result.load[e] === 0 ? 'moe-chip-idle' : '',
              busy && load ? 'moe-chip-busy' : '',
            ];
            return (
              <Block
                key={`e${e}`}
                u={layout.expert[e].u}
                label={`E${e}`}
                className={classes.filter(Boolean).join(' ')}
              />
            );
          })}
          {layout.shared.map((slot, device) => (
            <Block
              key={`s${device}`}
              u={slot.u}
              label="S"
              className={`moe-chip-expert moe-chip-shared ${busy ? 'moe-chip-busy' : ''}`}
            />
          ))}
          {range(TOKENS).map((t) => {
            const got = returned.some((m) => m.token === t);
            const fill = combined ? 'moe-chip-tile-full' : got ? 'moe-chip-tile-partial' : '';
            return (
              <Tile
                key={`y${t}`}
                u={layout.token[t].u + PAIR}
                v={ROW_T}
                label={`y${t}`}
                className={`moe-chip-tile moe-chip-tile-y ${fill} ${t === traced ? 'moe-chip-traced' : ''}`}
              />
            );
          })}
          {name === 'route' &&
            range(TOKENS).map((t) => (
              <Tag
                key={`route${t}`}
                at={above(layout.token[t].u - PAIR, ROW_T, TILE, TILE_Z)}
                label={tokenTag(t)}
                className="moe-tag-route"
              />
            ))}
          {(name === 'dispatch' || name === 'compute') &&
            range(EXPERTS).map((e) => {
              const tokens = inbox.filter((m) => m.expert === e).map((m) => `x${m.token}`);
              if (!tokens.length && result.load[e] > 0) return null;
              const label = !tokens.length
                ? T('空闲')
                : computed
                  ? `E${e}(${tokens.join(' ')})`
                  : tokens.join(' ');
              return (
                <Tag
                  key={`inbox${e}`}
                  at={below(layout.expert[e].u, ROW_E, BLOCK)}
                  label={label}
                  className={
                    !tokens.length ? 'moe-tag-idle' : computed ? 'moe-tag-out' : 'moe-tag-x'
                  }
                />
              );
            })}
          {name === 'compute' &&
            layout.shared.map((slot, device) => {
              const tokens = range(TOKENS)
                .filter((t) => homeDeviceOf(t, state.config.topology) === device)
                .map((t) => `x${t}`);
              return (
                <Tag
                  key={`shared${device}`}
                  at={below(slot.u, ROW_E, BLOCK)}
                  label={computed ? `S(${tokens.join(' ')})` : tokens.join(' ')}
                  className={computed ? 'moe-tag-out' : 'moe-tag-x'}
                />
              );
            })}
          {split ? (
            <>
              <path
                className="circuit-leader"
                d={pathOf([cableMid, iso(SPLIT_WIDTH + GAP / 2, DEPTH + 14, 0), [150, 222]])}
              />
              <FitText
                className="circuit-callout moe-chip-callout-title"
                x={12}
                y={222}
                width={136}
                maxLines={1}
              >
                {T('设备间直连链路')}
              </FitText>
              <FitText className="circuit-callout" x={12} y={238} width={150} grow="down">
                {T('两台设备直接交换数据，没有中央节点')}
              </FitText>
            </>
          ) : (
            <FitText className="circuit-callout" x={12} y={222} width={210} grow="down">
              {T('只有一台设备：交接都在设备内，链路 0 B')}
            </FitText>
          )}
          {animating &&
            moving.map((m, i) => {
              const { from, to } = windowOf(i);
              if (progress <= from || progress >= to) return null;
              const points = routeOf(layout, m, name === 'dispatch' ? 'dispatch' : 'return');
              const [x, y] = pointAt(points, ease(span(progress, from, to)) * lengthOf(points));
              const label = name === 'dispatch' ? `x${m.token}` : `E${m.expert}(x${m.token})`;
              const width = Math.max(16, textWidth(label, 9.5) + 9);
              const kind = name === 'dispatch' ? 'moe-packet-x' : 'moe-packet-out';
              return (
                <g
                  key={i}
                  className={`circuit-packet ${kind} ${m.token === traced ? 'moe-packet-traced' : ''}`}
                >
                  <rect x={x - width / 2} y={y - 7} width={width} height={14} rx={3} />
                  <text x={x} y={y + 3.3} textAnchor="middle">
                    {label}
                  </text>
                </g>
              );
            })}
        </svg>
        <p className="circuit-status" role="status">
          {status}
        </p>
        <table className="moe-chip-readout" aria-label={T('专家并行图计数')}>
          <thead>
            <tr>
              <th scope="col">{T('路径')}</th>
              <th scope="col">{T('Dispatch：x')}</th>
              <th scope="col">{T('Return：E(x)')}</th>
            </tr>
          </thead>
          <tbody>
            {split &&
              [0, 1].map((from) => (
                <tr key={from}>
                  <th scope="row">{T('设备 {#0} → 设备 {#1}', from, 1 - from)}</th>
                  <td>{cell(inbox.filter((m) => m.remote && m.from === from))}</td>
                  <td>{cell(returned.filter((m) => m.remote && m.from === from))}</td>
                </tr>
              ))}
            <tr>
              <th scope="row">{T('本地交接，不经链路')}</th>
              <td>{cell(inbox.filter((m) => !m.remote))}</td>
              <td>{cell(returned.filter((m) => !m.remote))}</td>
            </tr>
            <tr>
              <th scope="row">{T('链路合计')}</th>
              <td>{bytesOf(inbox)} B</td>
              <td>{bytesOf(returned)} B</td>
            </tr>
          </tbody>
        </table>
        <p className="moe-chip-trace">{traceText(state, result, schedule.output, name)}</p>
        <ul className="circuit-legend" aria-label={T('图例')}>
          <li>
            <i className="circuit-swatch moe-swatch-x" />
            {T('x：token 的输入向量')}
          </li>
          <li>
            <i className="circuit-swatch moe-swatch-expert" />
            {T('金色块：专家，权重常驻本设备')}
          </li>
          {state.config.sharedExpert && (
            <li>
              <i className="circuit-swatch moe-swatch-expert moe-swatch-shared" />
              {split
                ? T('虚线框 S：共享专家，每台设备各一份，处理本地 token')
                : T('虚线框 S：共享专家，处理每个 token')}
            </li>
          )}
          <li>
            <i className="circuit-swatch moe-swatch-out" />
            {T('E(x)：专家输出，送回原设备')}
          </li>
          <li>
            <i className="circuit-swatch moe-swatch-y" />
            {T('y：按 token 合并后的输出')}
          </li>
          {split && (
            <li>
              <i className="circuit-line moe-line-remote" />
              {T('实线：跨设备，计入字节')}
            </li>
          )}
          <li>
            <i className="circuit-line moe-line-local" />
            {T('点线：本地交接，0 B')}
          </li>
          {result.droppedPackets.length > 0 && <li>{T('×E：超出容量被丢弃的分支，不发送')}</li>}
        </ul>
      </div>
      <div className="circuit-controls">
        <button className="button secondary" disabled={stage === 0} onClick={() => onStage(-1)}>
          {T('◀ 上一阶段')}
        </button>
        <span className="circuit-counter" aria-live="polite">
          {T('阶段 {#0} / {#1}', stage, last)} · {stageName(name)}
        </span>
        <button className="button secondary" disabled={stage === last} onClick={() => onStage(1)}>
          {T('下一阶段 ▶')}
        </button>
        <button
          className="lesson-text-button"
          disabled={stage === 0}
          onClick={() => onStage(-stage)}
        >
          {T('⟲ 本步从头')}
        </button>
      </div>
      <p className="exp-caption">
        {sentences(
          T('连线和数据包表示一层 MoE 的逻辑数据流；包的先后错开只为看清，不表示发送顺序或耗时。'),
          T('每个分支单独计数，同一 token 发往同一设备的两份输入不去重。'),
          T(
            '只有两台设备时，All-to-All 就是这条链路上的双向交换；设备更多时，每台设备都可能向其余每台发送数据，同样没有中央节点。',
          ),
        )}
      </p>
    </div>
  );
}
