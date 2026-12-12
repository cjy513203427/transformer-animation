import { face, polygon, textWidth, type Iso, type Point } from './isometric';

/** Footprint of an axis-aligned box on the board: u0…u1 by v0…v1, in board units. */
export type Box = [u0: number, u1: number, v0: number, v1: number];

/** A box seen from the front-right: front face, right face, then the top on top. */
export function Slab({
  iso,
  box,
  z0,
  z1,
  top,
  side,
}: {
  iso: Iso;
  box: Box;
  z0: number;
  z1: number;
  top: string;
  side: string;
}) {
  const [u0, u1, v0, v1] = box;
  return (
    <>
      <polygon
        className={side}
        points={polygon([iso(u0, v1, z1), iso(u1, v1, z1), iso(u1, v1, z0), iso(u0, v1, z0)])}
      />
      <polygon
        className={`${side} ${side}-right`}
        points={polygon([iso(u1, v0, z1), iso(u1, v1, z1), iso(u1, v1, z0), iso(u1, v0, z0)])}
      />
      <polygon className={top} points={face(iso, u0, u1, v0, v1, z1)} />
    </>
  );
}

/** A short label in a rounded box, on a link or above a part (`.circuit-tag` in circuit.css). */
export function Tag({ at, label, className }: { at: Point; label: string; className: string }) {
  const width = textWidth(label, 9.5) + 9;
  return (
    <g className={`circuit-tag ${className}`}>
      <rect x={at[0] - width / 2} y={at[1] - 7} width={width} height={14} rx={3} />
      <text x={at[0]} y={at[1] + 3.3} textAnchor="middle">
        {label}
      </text>
    </g>
  );
}
