import { formatNumber as fmt } from '../../math/attention';
import type { Segment, SyncResult, Timeline } from '../../math/collective';
import type { SyncState } from '../../state/collective';
import { FitText } from '../../components/FitText';
import { T } from '../../i18n';
import { textWidth } from '../../components/isometric';

const LEFT = 84;
const RIGHT = 470;
const ROW = 22;

/** Ticks at 1, 2 or 5 × 10^k, about six of them. */
function ticks(max: number) {
  const raw = max / 6;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw) ?? raw;
  return Array.from({ length: Math.floor(max / step + 1e-9) + 1 }, (_, i) => i * step);
}

function Lane({
  timeline,
  y,
  title,
  scale,
  now,
  current,
}: {
  timeline: Timeline;
  y: number;
  title: string;
  scale: number;
  now: number | null;
  current: boolean;
}) {
  const x = (t: number) => LEFT + t * scale;
  const state = (s: Segment) =>
    now === null || s.end <= now ? 'done' : s.start < now ? 'now' : 'later';
  const label = (s: Segment) =>
    s.kind === 'forward' ? `F${s.layer}` : s.kind === 'backward' ? `B${s.layer}` : `AR${s.layer}`;
  const bar = (s: Segment, row: number) => {
    const width = (s.end - s.start) * scale;
    const text = label(s);
    return (
      <g
        key={`${s.kind}:${s.layer}`}
        className={`sync-bar sync-bar-${s.kind} sync-bar-${state(s)}`}
      >
        <rect
          x={x(s.start)}
          y={y + 18 + row * (ROW + 6)}
          width={Math.max(0.6, width)}
          height={ROW}
        />
        {width >= textWidth(text, 9.5) + 6 && (
          <text x={x(s.start) + width / 2} y={y + 18 + row * (ROW + 6) + 14.5} textAnchor="middle">
            {text}
          </text>
        )}
      </g>
    );
  };
  const idle = timeline.idle[0];
  const idleText = T('空等');
  const pct = fmt(timeline.utilization * 100, 1);
  return (
    <g className={`sync-lane ${current ? 'sync-lane-current' : ''}`}>
      <text className="sync-lane-title" x={8} y={y + 10}>
        {title}
      </text>
      <text className="sync-lane-result" x={RIGHT} y={y + 10} textAnchor="end">
        {`T = ${fmt(timeline.stepTime)} u · U = ${pct}%`}
      </text>
      <FitText className="sync-row-label" x={8} y={y + 33} width={LEFT - 14} maxLines={1}>
        {T('计算')}
      </FitText>
      <FitText className="sync-row-label" x={8} y={y + 61} width={LEFT - 14} maxLines={1}>
        {T('通信')}
      </FitText>
      <rect className="sync-track" x={LEFT} y={y + 18} width={RIGHT - LEFT} height={ROW} />
      <rect className="sync-track" x={LEFT} y={y + 46} width={RIGHT - LEFT} height={ROW} />
      {timeline.compute.map((s) => bar(s, 0))}
      {idle && (
        <g className={`sync-bar sync-bar-idle sync-bar-${state(idle)}`}>
          <rect
            x={x(idle.start)}
            y={y + 18}
            width={(idle.end - idle.start) * scale}
            height={ROW}
            fill="url(#sync-hatch)"
          />
          {(idle.end - idle.start) * scale >= textWidth(idleText, 9.5) + 8 && (
            <text x={x((idle.start + idle.end) / 2)} y={y + 32.5} textAnchor="middle">
              {idleText}
            </text>
          )}
        </g>
      )}
      {timeline.sync.map((s) => bar(s, 1))}
    </g>
  );
}

/** Both schedules on one time axis; the playhead sweeps once when asked (never on its own). */
export function SyncTimeline({
  state,
  result,
  progress,
}: {
  state: SyncState;
  result: SyncResult;
  progress: number | null;
}) {
  const { off, on } = result.timeline;
  const end = Math.max(off.stepTime, on.stepTime);
  const scale = (RIGHT - LEFT) / end;
  const now = progress === null ? null : progress * end;
  const axis = 224;
  return (
    <svg
      className="circuit-svg sync-timeline"
      viewBox="0 0 480 246"
      role="img"
      aria-label={T(
        '时间线：不重叠一步 {#0} u，利用率 {#1}%；重叠一步 {#2} u，利用率 {#3}%。',
        fmt(off.stepTime),
        fmt(off.utilization * 100, 1),
        fmt(on.stepTime),
        fmt(on.utilization * 100, 1),
      )}
    >
      <title>{T('一步训练的时间线')}</title>
      <defs>
        <pattern
          id="sync-hatch"
          width="6"
          height="6"
          patternUnits="userSpaceOnUse"
          patternTransform="rotate(45)"
        >
          <rect width="6" height="6" className="sync-hatch-bg" />
          <line x1="0" y1="0" x2="0" y2="6" className="sync-hatch-line" />
        </pattern>
      </defs>
      <Lane
        timeline={off}
        y={8}
        title={T('不重叠')}
        scale={scale}
        now={now}
        current={!state.config.overlap}
      />
      <Lane
        timeline={on}
        y={110}
        title={T('重叠')}
        scale={scale}
        now={now}
        current={state.config.overlap}
      />
      <path className="sync-axis" d={`M${LEFT} ${axis} H${RIGHT}`} />
      {ticks(end).map((t) => (
        <g key={t}>
          <path className="sync-axis" d={`M${LEFT + t * scale} ${axis} v4`} />
          <text className="sync-tick" x={LEFT + t * scale} y={axis + 15} textAnchor="middle">
            {fmt(t, 2)}
          </text>
        </g>
      ))}
      <text className="sync-tick" x={8} y={axis + 15}>
        {T('时间 (u)')}
      </text>
      {now !== null && <path className="sync-playhead" d={`M${LEFT + now * scale} 22 V${axis}`} />}
    </svg>
  );
}
