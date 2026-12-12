/**
 * Isometric drawing helpers shared by the hardware diagrams (GPU boards, packages, links).
 * Pure geometry: every function returns SVG user-unit points or path strings.
 */

/** Screen point in SVG user units. */
export type Point = [number, number];

/**
 * Isometric projection: u runs down-right, v down-left, z straight up. `x0, y0` is where the
 * origin lands on screen; `scale` converts board units to SVG units.
 */
export const isoProjector =
  (x0: number, y0: number, scale: number) =>
  (u: number, v: number, z = 0): Point => [
    x0 + (u - v) * 0.866 * scale,
    y0 + ((u + v) * 0.5 - z) * scale,
  ];
export type Iso = ReturnType<typeof isoProjector>;

export const polygon = (points: Point[]) =>
  points.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
export const pathOf = (points: Point[]) =>
  'M' + points.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join(' L');

/** The top face of an axis-aligned box: u0…u1 by v0…v1 at height z. */
export const face = (iso: Iso, u0: number, u1: number, v0: number, v1: number, z: number) =>
  polygon([iso(u0, v0, z), iso(u1, v0, z), iso(u1, v1, z), iso(u0, v1, z)]);

/** Moves every vertex sideways (to the right of travel) so opposite directions do not overlap. */
export function offsetLine(points: Point[], distance: number): Point[] {
  const normals = points.slice(1).map((p, i): Point => {
    const dx = p[0] - points[i][0];
    const dy = p[1] - points[i][1];
    const length = Math.hypot(dx, dy) || 1;
    return [-dy / length, dx / length];
  });
  return points.map((p, i): Point => {
    const a = normals[Math.max(0, i - 1)];
    const b = normals[Math.min(normals.length - 1, i)];
    return [p[0] + ((a[0] + b[0]) / 2) * distance, p[1] + ((a[1] + b[1]) / 2) * distance];
  });
}

/** A quadratic curve sampled as a polyline, bulging to the right of travel. */
export function curve(a: Point, b: Point, bulge: number): Point[] {
  const control: Point = [
    (a[0] + b[0]) / 2 - (b[1] - a[1]) * bulge,
    (a[1] + b[1]) / 2 + (b[0] - a[0]) * bulge,
  ];
  return Array.from({ length: 13 }, (_, i): Point => {
    const t = i / 12;
    const p = (k: 0 | 1) => (1 - t) ** 2 * a[k] + 2 * (1 - t) * t * control[k] + t * t * b[k];
    return [p(0), p(1)];
  });
}

const segmentLengths = (points: Point[]) =>
  points.slice(1).map((p, i) => Math.hypot(p[0] - points[i][0], p[1] - points[i][1]));

/** The point `distance` units along the polyline (clamped to its ends). */
export function pointAt(points: Point[], distance: number): Point {
  const lengths = segmentLengths(points);
  let left = Math.max(0, distance);
  for (let i = 0; i < lengths.length; i++) {
    if (left <= lengths[i] || i === lengths.length - 1) {
      const f = lengths[i] ? Math.min(1, left / lengths[i]) : 0;
      return [
        points[i][0] + (points[i + 1][0] - points[i][0]) * f,
        points[i][1] + (points[i + 1][1] - points[i][1]) * f,
      ];
    }
    left -= lengths[i];
  }
  return points[points.length - 1];
}
export const lengthOf = (points: Point[]) => segmentLengths(points).reduce((s, l) => s + l, 0);

/** Shortens a polyline at both ends, so lines start and stop at the edge of the boxes they join. */
export function trim(points: Point[], start: number, end: number): Point[] {
  const total = lengthOf(points);
  if (total <= start + end + 4) return points;
  const lengths = segmentLengths(points);
  const inner: Point[] = [pointAt(points, start)];
  let walked = 0;
  for (let i = 0; i < lengths.length - 1; i++) {
    walked += lengths[i];
    if (walked > start && walked < total - end) inner.push(points[i + 1]);
  }
  inner.push(pointAt(points, total - end));
  return inner;
}

/** Rough width of a label: CJK characters are square, Latin ones about 0.6 em. */
export const textWidth = (text: string, size: number) =>
  [...text].reduce((w, ch) => w + (/[　-鿿＀-￯]/.test(ch) ? size : size * 0.62), 0);
