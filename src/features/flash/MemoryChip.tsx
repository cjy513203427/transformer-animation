import { formatNumber as fmt } from '../../math/attention';
import {
  FLASH_D_KEY,
  FLASH_D_VALUE,
  FLASH_TOKENS,
  memorySchedule,
  type MemoryLane,
  type MemoryMove,
  type MemoryStage,
  type MemoryTensor,
} from '../../math/flash';
import { Segment } from '../../components/Controls';
import { Slab, type Box } from '../../components/CircuitParts';
import { FitText } from '../../components/FitText';
import {
  face,
  isoProjector,
  lengthOf,
  pathOf,
  pointAt,
  textWidth,
  type Point,
} from '../../components/isometric';
import { ease, span, useProgress } from '../../components/useProgress';
import { LOCALE, T } from '../../i18n';
import { vec, type FlashProps } from './FlashWidgets';

/** One requested animation: the moves of `stage` in `lane`. */
export interface ChipPulse {
  id: number;
  lane: MemoryLane;
  stage: number;
}

const iso = isoProjector(160, 22, 1.39);
const PACKAGE: Box = [0, 252, 0, 120];
/** Two HBM stacks: inputs and output at the back, the intermediate matrices in front. */
const STACKS: Box[] = [
  [6, 112, 8, 54],
  [6, 112, 66, 112],
];
const DIE: Box = [148, 246, 14, 106];
const STACK_Z = 12;
const DIE_Z = 8;
const CELL = 10;
/** One stage's animation at 1× speed, in ms. */
const DURATION = 2200;

/** Each tensor's grid on top of its HBM stack (corner and shape) and the link (v) it travels. */
const SLOTS: Record<
  MemoryTensor,
  { u: number; v: number; rows: number; cols: number; lane: number; stack: number }
> = {
  Q: { u: 10, v: 11, rows: FLASH_TOKENS, cols: FLASH_D_KEY, lane: 20, stack: 0 },
  K: { u: 36, v: 11, rows: FLASH_TOKENS, cols: FLASH_D_KEY, lane: 28, stack: 0 },
  V: { u: 62, v: 11, rows: FLASH_TOKENS, cols: FLASH_D_VALUE, lane: 36, stack: 0 },
  O: { u: 88, v: 11, rows: FLASH_TOKENS, cols: FLASH_D_VALUE, lane: 44, stack: 0 },
  S: { u: 12, v: 69, rows: FLASH_TOKENS, cols: FLASH_TOKENS, lane: 80, stack: 1 },
  P: { u: 64, v: 69, rows: FLASH_TOKENS, cols: FLASH_TOKENS, lane: 96, stack: 1 },
};
const TENSORS: MemoryTensor[] = ['Q', 'K', 'V', 'O', 'S', 'P'];
/** Inputs, output and intermediates keep one colour each, in cells, links and packets. */
const kindOf = (tensor: MemoryTensor) =>
  tensor === 'O' ? 'out' : tensor === 'S' || tensor === 'P' ? 'mid' : 'in';
/** On-chip SRAM banks drawn on the die (decorative: they light while the chip holds data). */
const BANKS = Array.from({ length: 8 }, (_, i) => [
  160 + (i % 4) * 19,
  22 + Math.floor(i / 4) * 17,
]);

/** When each move travels, as fractions of the stage animation: reads first, then writes. */
function windows(moves: MemoryMove[]) {
  let reads = 0;
  let writes = 0;
  return moves.map((move) => {
    const from = move.direction === 'read' ? 0.08 * reads++ : 0.58 + 0.08 * writes++;
    return { from, to: from + 0.34 };
  });
}
/** The chip computes between the reads and the writes. */
const COMPUTE_AT = 0.5;

/** Rows of a tensor that HBM holds after a stage. */
function heldRows(tensor: MemoryTensor, stage: MemoryStage) {
  if (tensor === 'O') return stage.outputRows;
  if (tensor === 'S' || tensor === 'P')
    return stage.stored.includes(tensor) ? Array.from({ length: FLASH_TOKENS }, (_, i) => i) : [];
  return Array.from({ length: FLASH_TOKENS }, (_, i) => i);
}

function route(move: MemoryMove): Point[] {
  const slot = SLOTS[move.tensor];
  const points: Point[] = [
    iso(slot.u + (slot.cols * CELL) / 2, slot.v + (slot.rows * CELL) / 2, STACK_Z + 1),
    iso(STACKS[0][1] + 2, slot.lane, STACK_Z + 1),
    iso(DIE[0] + 8, slot.lane, DIE_Z + 1),
    iso(DIE[0] + 26, slot.lane, DIE_Z + 1),
  ];
  return move.direction === 'read' ? points : points.reverse();
}

const keysText = (rows: number[]) =>
  rows.length === 1 ? `t${rows[0]}` : `t${rows[0]}–t${rows[rows.length - 1]}`;
function packetLabel(move: MemoryMove, lane: MemoryLane) {
  if (lane === 'naive') return move.tensor;
  const name = move.tensor === 'Q' ? 'q' : move.tensor === 'O' ? 'o' : move.tensor;
  return `${name} ${keysText(move.rows)}`;
}

/** Sentences run together in Chinese and need a space in English and German. */
const sentences = (...parts: string[]) => parts.filter(Boolean).join(LOCALE === 'zh' ? '' : ' ');

function stageName(lane: MemoryLane, stage: number, last: number) {
  if (stage === 0) return T('开始前');
  if (lane === 'naive') return T('第 {#0} 遍', stage);
  return stage === last ? T('写回 O') : T('块 {#0}', stage);
}

/** What the stage did, in words; also the accessible description of the drawing. */
function statusText(lane: MemoryLane, stages: MemoryStage[], stage: number, query: number) {
  const square = FLASH_TOKENS * FLASH_TOKENS;
  const current = stages[stage];
  if (lane === 'naive') {
    if (stage === 0)
      return T('朴素调度：Q、K、V 在 HBM 里。接下来分三遍计算，每遍算完都把结果写回 HBM。');
    if (stage === 1)
      return T(
        '第 1 遍：读入 Q、K，在片上算出整张 S = QKᵀ/√dₖ（含 Mask），把 {#0} 个元素写回 HBM。',
        square,
      );
    if (stage === 2)
      return T(
        '第 2 遍：从 HBM 读回 S（{#0} 个元素），逐行做 Softmax，再把 P（{#0} 个元素）写回。',
        square,
      );
    return T(
      '第 3 遍：读回 P（{#0} 个元素）和 V，算出 O = PV 写回。S、P 一共往返 {#1} 个元素，按每元素 4 B 计为 {#2} B。',
      square,
      current.intermediateTransfers,
      current.intermediateTransfers * 4,
    );
  }
  const tiles = stages.length - 2;
  if (stage === 0)
    return T('逐行分块只跟踪 Query t{#0}：开始时 m = −∞，l = 0，a = 0；S、P 不写回 HBM。', query);
  if (stage === stages.length - 1)
    return T(
      '读完 {#0} 块后，把 a / l = {#1} 写回 HBM，成为 O 的第 t{#2} 行。S、P 往返 0 个元素；其余 Query 行重复同样的循环。',
      tiles,
      vec(current.block!.output),
      query,
    );
  const b = current.block!;
  return sentences(
    stage === 1 ? T('先读入 q = Q[t{#0}]。', query) : '',
    T(
      '第 {#0} / {#1} 块：读入 K、V 的 {#2} 行（{#3}），在片上算出这块的分数。',
      stage,
      tiles,
      b.keys.length,
      keysText(b.keys),
    ),
    b.validCount === 0
      ? T('这块全被因果 Mask 屏蔽，m、l、a 保持不变。')
      : b.rescaled
        ? T(
            '最大值从 {#0} 升到 {#1}，旧的 l、a 先乘 α = {#2}。',
            fmt(b.previousM),
            fmt(b.m),
            fmt(b.alpha, 4),
          )
        : '',
    T('现在 m = {#0}，l = {#1}。', fmt(b.m), fmt(b.l, 4)),
  );
}

function Grid({
  tensor,
  held,
  active,
  masked,
}: {
  tensor: MemoryTensor;
  held: number[];
  active: number[];
  masked: (row: number, col: number) => boolean;
}) {
  const slot = SLOTS[tensor];
  const kind = kindOf(tensor);
  // The name is printed on the stack's front face, right under its grid.
  const [labelX, labelY] = iso(slot.u + (slot.cols * CELL) / 2, STACKS[slot.stack][3], STACK_Z / 2);
  return (
    <g className={`flash-chip-grid flash-chip-grid-${kind}`}>
      {Array.from({ length: slot.rows }, (_, row) =>
        Array.from({ length: slot.cols }, (_, col) => {
          const u = slot.u + col * CELL;
          const v = slot.v + row * CELL;
          const classes = [
            'flash-chip-cell',
            `flash-chip-cell-${kind}`,
            held.includes(row) ? '' : 'flash-chip-cell-empty',
            kind === 'mid' && masked(row, col) ? 'flash-chip-cell-masked' : '',
            active.includes(row) ? 'flash-chip-cell-active' : '',
          ];
          return (
            <polygon
              key={`${row}:${col}`}
              className={classes.filter(Boolean).join(' ')}
              points={face(iso, u + 0.8, u + CELL - 0.8, v + 0.8, v + CELL - 0.8, STACK_Z)}
            />
          );
        }),
      )}
      <text className="flash-chip-name" x={labelX} y={labelY + 4} textAnchor="middle">
        {tensor}
      </text>
    </g>
  );
}

export function MemoryChip({
  state,
  result,
  onChange,
  pulse,
  reducedMotion,
  onStage,
}: FlashProps & {
  pulse: ChipPulse | null;
  reducedMotion: boolean;
  onStage: (delta: number) => void;
}) {
  const { lane, stage, query } = state.input;
  const stages = memorySchedule(lane, result.rows, query, FLASH_D_KEY, FLASH_D_VALUE);
  const last = stages.length - 1;
  const current = stages[stage];
  const previous = stages[Math.max(0, stage - 1)];
  const active =
    !reducedMotion && pulse !== null && pulse.lane === lane && pulse.stage === stage && stage > 0
      ? pulse.id
      : null;
  const progress = useProgress(active, DURATION / Math.max(0.5, state.view.speed));
  const animating = progress < 1;
  const timing = windows(current.moves);
  const arrived = (i: number) => !animating || progress >= timing[i].to;
  // A written slot fills in when its packet arrives; until then HBM holds what it held before.
  const held = (tensor: MemoryTensor) => {
    const write = current.moves.findIndex((m) => m.tensor === tensor && m.direction === 'write');
    return heldRows(tensor, write >= 0 && !arrived(write) ? previous : current);
  };
  const activeRows = (tensor: MemoryTensor) =>
    current.moves.filter((m) => m.tensor === tensor).flatMap((m) => m.rows);
  const counted = animating
    ? previous.intermediateTransfers +
      current.moves.reduce(
        (sum, m, i) => (kindOf(m.tensor) === 'mid' && arrived(i) ? sum + m.elements : sum),
        0,
      )
    : current.intermediateTransfers;
  const computed = !animating || progress >= COMPUTE_AT;
  // The on-chip state shown on the die: before this stage's compute, the previous tile's.
  const tile = computed ? current.block : previous.block;
  const busy = animating && progress > 0.3 && progress < 0.78;
  const holds =
    lane === 'naive'
      ? busy
      : stage === 0
        ? false
        : stage === last
          ? animating && progress < timing[0].from + 0.05
          : stage > 1 || !animating || progress >= 0.3;
  const dieText =
    lane === 'naive'
      ? ['', 'S = QKᵀ/√d', 'P = softmax(S)', 'O = PV'][stage]
      : stage === last && computed
        ? `O[t${query}] = a / l`
        : tile
          ? `m ${fmt(tile.m)} · l ${fmt(tile.l, 3)}`
          : 'm −∞ · l 0';
  const status = statusText(lane, stages, stage, query);
  const masked = (row: number, col: number) => result.reference.masked[row][col] === -Infinity;
  const [dieX, dieY] = iso(197, 80, DIE_Z);
  const hbmCallout = iso(6, 34, STACK_Z);
  const sramCallout = iso(226, 22, DIE_Z);
  /** The front of the S/P stack, between the two grids: where the tiled lane's note points. */
  const absentTarget = iso(58, STACKS[1][3], STACK_Z / 2);
  return (
    <div className="flash-chip">
      <Segment
        label={T('调度')}
        options={['naive', 'tiled'] as const}
        value={lane}
        onSelect={(next) => onChange({ ...state, input: { ...state.input, lane: next, stage: 0 } })}
        render={(option) =>
          option === 'naive' ? T('朴素：S、P 写回 HBM') : T('逐行分块：只在片上累积')
        }
      />
      <div className="circuit-screen">
        <div className="circuit-heading">
          <strong>
            {lane === 'naive' ? T('朴素调度：S、P 往返 HBM') : T('逐行分块 · Query t{#0}', query)}
          </strong>
          <span>
            {T('T = {#0} · B = {#1} · 假设每元素 4 B', FLASH_TOKENS, result.ledger.blockSize)}
          </span>
        </div>
        <svg className="circuit-svg" viewBox="0 0 480 296" role="img" aria-label={status}>
          <title>{T('GPU 封装示意：HBM 显存与片上 SRAM 之间的数据搬运')}</title>
          <Slab
            iso={iso}
            box={PACKAGE}
            z0={-6}
            z1={0}
            top="circuit-package-top"
            side="circuit-package-side"
          />
          {STACKS.map((box, i) => (
            <g key={i}>
              <Slab
                iso={iso}
                box={box}
                z0={0}
                z1={STACK_Z}
                top="circuit-hbm"
                side="flash-chip-hbm-side"
              />
              {[3, 6, 9].map((z) => (
                <path
                  key={z}
                  className="flash-chip-hbm-layer"
                  d={pathOf([
                    iso(box[0], box[3], z),
                    iso(box[1], box[3], z),
                    iso(box[1], box[2], z),
                  ])}
                />
              ))}
            </g>
          ))}
          <g className={busy ? 'flash-chip-busy' : ''}>
            <Slab
              iso={iso}
              box={DIE}
              z0={0}
              z1={DIE_Z}
              top="circuit-die"
              side="flash-chip-die-side"
            />
            {BANKS.map(([u, v]) => (
              <polygon
                key={`${u}:${v}`}
                className={`flash-chip-bank ${holds ? 'flash-chip-bank-on' : ''}`}
                points={face(iso, u, u + 15, v, v + 13, DIE_Z)}
              />
            ))}
            {dieText && (
              <text className="flash-chip-die-text" x={dieX} y={dieY} textAnchor="middle">
                {dieText}
              </text>
            )}
          </g>
          {TENSORS.map((tensor) => {
            const v = SLOTS[tensor].lane;
            const used = current.moves.some((m) => m.tensor === tensor);
            return (
              <path
                key={tensor}
                className={`flash-chip-link flash-chip-link-${kindOf(tensor)} ${used ? 'flash-chip-link-used' : ''}`}
                d={pathOf([iso(STACKS[0][1], v, STACK_Z), iso(DIE[0], v, DIE_Z)])}
              />
            );
          })}
          {TENSORS.map((tensor) => (
            <Grid
              key={tensor}
              tensor={tensor}
              held={held(tensor)}
              active={stage > 0 ? activeRows(tensor) : []}
              masked={masked}
            />
          ))}
          {/* A callout in the empty corner below the stacks, clear of the dashed S/P cells. */}
          {lane === 'tiled' && (
            <>
              <path
                className="circuit-leader"
                d={pathOf([[12, 206], [absentTarget[0], 206], absentTarget])}
              />
              <FitText
                className="circuit-callout flash-chip-absent"
                x={12}
                y={222}
                width={170}
                maxLines={1}
              >
                {T('S、P 不写回')}
              </FitText>
            </>
          )}
          {/* Callouts in the two empty corners: the book's bookshelf (HBM) and desk (SRAM). */}
          <path className="circuit-leader" d={pathOf([[12, 46], [98, 46], hbmCallout])} />
          <FitText
            className="circuit-callout flash-chip-callout-title"
            x={12}
            y={14}
            width={140}
            maxLines={1}
          >
            {T('HBM 显存')}
          </FitText>
          <FitText className="circuit-callout" x={12} y={28} width={86} grow="down">
            {T('容量大、带宽较低')}
          </FitText>
          <path
            className="circuit-leader"
            d={pathOf([
              [468, 46],
              [sramCallout[0], 46],
              [sramCallout[0], sramCallout[1] - 6],
            ])}
          />
          <FitText
            className="circuit-callout flash-chip-callout-title"
            x={468}
            y={14}
            width={150}
            maxLines={1}
            textAnchor="end"
          >
            {T('片上 SRAM')}
          </FitText>
          <FitText
            className="circuit-callout"
            x={468}
            y={28}
            width={140}
            textAnchor="end"
            grow="down"
          >
            {T('容量小、带宽高')}
          </FitText>
          {animating &&
            current.moves.map((move, i) => {
              const { from, to } = timing[i];
              if (progress <= from || progress >= to) return null;
              const points = route(move);
              const [x, y] = pointAt(points, ease(span(progress, from, to)) * lengthOf(points));
              const label = packetLabel(move, lane);
              const width = Math.max(16, textWidth(label, 9.5) + 9);
              return (
                <g key={i} className={`circuit-packet flash-packet-${kindOf(move.tensor)}`}>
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
        <table className="flash-chip-readout" aria-label={T('芯片图计数')}>
          <tbody>
            <tr>
              <th scope="row">{T('S、P 往返累计')}</th>
              <td>{T('{#0} 个元素 · {#1} B', counted, counted * result.ledger.bytesPerElement)}</td>
            </tr>
            <tr>
              <th scope="row">{T('HBM 里的 S、P')}</th>
              <td>
                {lane === 'tiled'
                  ? T('不写回')
                  : (['S', 'P'] as const).filter((t) => held(t).length).join(T('、')) || '—'}
              </td>
            </tr>
            <tr>
              <th scope="row">{T('片上状态')}</th>
              <td>
                {lane === 'naive'
                  ? T('每遍算完即写回，不跨遍保留')
                  : tile
                    ? `m = ${fmt(tile.m)} · l = ${fmt(tile.l, 4)} · a = ${vec(tile.a)}`
                    : 'm = −∞ · l = 0 · a = [0, 0]'}
              </td>
            </tr>
          </tbody>
        </table>
        <ul className="circuit-legend" aria-label={T('图例')}>
          <li>
            <i className="circuit-swatch flash-swatch-in" />
            {T('Q、K、V：输入，两条路径都要读')}
          </li>
          <li>
            <i className="circuit-swatch flash-swatch-out" />
            {T('O：输出，两条路径都要写')}
          </li>
          <li>
            <i className="circuit-swatch flash-swatch-mid" />
            {T('S、P：中间矩阵，账本只数这部分')}
          </li>
          <li>
            <i className="circuit-swatch flash-swatch-empty" />
            {T('虚线格：不在 HBM 里')}
          </li>
        </ul>
      </div>
      <div className="circuit-controls">
        <button className="button secondary" disabled={stage === 0} onClick={() => onStage(-1)}>
          {T('◀ 上一阶段')}
        </button>
        <span className="circuit-counter" aria-live="polite">
          {T('阶段 {#0} / {#1}', stage, last)} · {stageName(lane, stage, last)}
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
          T(
            '连线和数据包表示数据搬运，不表示耗时。逐行分块是本页的教学调度；原论文的 kernel 按片上容量一次装入多行 Query 与多行 K/V，块形状、复用与并行调度更复杂。',
          ),
          T(
            '原论文 §2.1 以 A100 为例：HBM 40–80 GB、带宽 1.5–2.0 TB/s；108 个 SM 各有 192 KB 片上 SRAM，带宽估计约 19 TB/s。图中大小不按比例。',
          ),
        )}
      </p>
    </div>
  );
}
