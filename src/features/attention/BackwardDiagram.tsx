import { FitText } from '../../components/FitText';
import { T } from '../../i18n';
import '../../styles/backward.css';

type NodeId = 'X' | 'Q' | 'K' | 'V' | 'S' | 'P' | 'O' | 'L';
const W = 66;
const H = 44;
// Bottom-up like the usual Transformer figures: X enters at the bottom, the loss sits on top.
const NODES: Record<NodeId, { x: number; y: number; shape: string }> = {
  L: { x: 250, y: 40, shape: '' },
  O: { x: 250, y: 124, shape: '[3, 2]' },
  P: { x: 140, y: 204, shape: '[3, 3]' },
  S: { x: 140, y: 288, shape: '[3, 3]' },
  Q: { x: 70, y: 376, shape: '[3, 2]' },
  K: { x: 210, y: 376, shape: '[3, 2]' },
  V: { x: 330, y: 376, shape: '[3, 2]' },
  X: { x: 210, y: 470, shape: '[3, 2]' },
};
/**
 * Forward edges; `step` is the backward step in which the gradient crosses the edge, `at` places
 * its label beside the line.
 */
const EDGES: {
  from: NodeId;
  to: NodeId;
  step: number;
  forward: string;
  gradient: string;
  at: [number, number, 'start' | 'end'];
}[] = [
  { from: 'X', to: 'Q', step: 4, forward: 'W_Q', gradient: 'dW_Q', at: [130, 438, 'end'] },
  { from: 'X', to: 'K', step: 4, forward: 'W_K', gradient: 'dW_K', at: [218, 428, 'start'] },
  { from: 'X', to: 'V', step: 4, forward: 'W_V', gradient: 'dW_V', at: [284, 440, 'start'] },
  { from: 'Q', to: 'S', step: 3, forward: '', gradient: 'dQ', at: [96, 336, 'end'] },
  { from: 'K', to: 'S', step: 3, forward: '', gradient: 'dK', at: [186, 336, 'start'] },
  { from: 'S', to: 'P', step: 2, forward: 'softmax', gradient: 'dS', at: [148, 250, 'start'] },
  { from: 'P', to: 'O', step: 1, forward: '', gradient: 'dP', at: [186, 156, 'end'] },
  { from: 'V', to: 'O', step: 1, forward: '', gradient: 'dV', at: [300, 254, 'start'] },
  { from: 'O', to: 'L', step: 0, forward: '', gradient: 'dO', at: [258, 86, 'start'] },
];

/** Where a line between two boxes leaves `a` towards `b`. */
function border(a: { x: number; y: number }, b: { x: number; y: number }) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const t = Math.min(W / 2 / Math.abs(dx || 1e-9), H / 2 / Math.abs(dy || 1e-9));
  return { x: a.x + dx * t, y: a.y + dy * t };
}

/**
 * The forward graph of one attention head, drawn left to right. Gradients travel the edges
 * backwards, one group per lesson step: the current edges are thick and labelled, edges already
 * crossed stay red, edges still ahead are grey forward arrows.
 */
export function BackwardDiagram({ step, caption }: { step: number; caption: string }) {
  const reached = new Set<NodeId>(['L']);
  for (const edge of EDGES) if (edge.step <= step) reached.add(edge.from);
  return (
    <svg
      className="backward-diagram"
      viewBox="0 0 400 560"
      role="img"
      aria-label={T(
        '反向传播示意图：梯度从损失 L 出发，沿前向的反方向依次流回 O、P 与 V、S、Q 与 K，最后到 X 和三个 W。',
      )}
    >
      <defs>
        <marker
          id="bw-forward"
          viewBox="0 0 10 10"
          refX="9"
          refY="5"
          markerWidth="7"
          markerHeight="7"
          orient="auto-start-reverse"
        >
          <path d="M0 0 L10 5 L0 10 z" className="bw-arrow-forward" />
        </marker>
        <marker
          id="bw-backward"
          viewBox="0 0 10 10"
          refX="9"
          refY="5"
          markerWidth="7"
          markerHeight="7"
          orient="auto-start-reverse"
        >
          <path d="M0 0 L10 5 L0 10 z" className="bw-arrow-backward" />
        </marker>
      </defs>

      {EDGES.map((edge) => {
        const a = border(NODES[edge.from], NODES[edge.to]);
        const b = border(NODES[edge.to], NODES[edge.from]);
        const state = edge.step < step ? 'done' : edge.step === step ? 'active' : 'pending';
        const backward = state !== 'pending';
        const label = backward ? edge.gradient : edge.forward;
        return (
          <g key={`${edge.from}${edge.to}`} className={`bw-edge bw-${state}`}>
            <line
              x1={a.x}
              y1={a.y}
              x2={b.x}
              y2={b.y}
              markerEnd={backward ? undefined : 'url(#bw-forward)'}
              markerStart={backward ? 'url(#bw-backward)' : undefined}
            />
            {label && (
              <text className="bw-edge-label" x={edge.at[0]} y={edge.at[1]} textAnchor={edge.at[2]}>
                {label}
              </text>
            )}
          </g>
        );
      })}

      {(Object.keys(NODES) as NodeId[]).map((id) => {
        const node = NODES[id];
        const current =
          (id === 'L' && step === 0) || EDGES.some((e) => e.from === id && e.step === step);
        return (
          <g
            key={id}
            className={`bw-node ${reached.has(id) ? 'bw-reached' : ''} ${current ? 'bw-current' : ''}`}
          >
            <rect x={node.x - W / 2} y={node.y - H / 2} width={W} height={H} rx={6} />
            <text
              className="bw-node-name"
              x={node.x}
              y={node.y + (node.shape ? -2 : 5)}
              textAnchor="middle"
            >
              {id}
            </text>
            {node.shape && (
              <text className="bw-node-shape" x={node.x} y={node.y + 13} textAnchor="middle">
                {node.shape}
              </text>
            )}
          </g>
        );
      })}

      <g className="bw-legend">
        <line x1={20} y1={520} x2={50} y2={520} className="bw-legend-forward" />
        <text x={56} y={524}>
          {T('前向')}
        </text>
        <line x1={120} y1={520} x2={150} y2={520} className="bw-legend-backward" />
        <text x={156} y={524}>
          {T('梯度（当前步加粗）')}
        </text>
      </g>
      <FitText className="bw-caption" x={200} y={548} textAnchor="middle" width={380} maxLines={1}>
        {caption}
      </FitText>
    </svg>
  );
}
