import type { Topology } from '../../math/collective';
import { isoProjector, type Point } from '../../components/isometric';

/** The cluster's isometric projection: board units to SVG units at scale 1.12. */
export const iso = isoProjector(128, 34, 1.12);

export const BOARD_DEPTH = 120;
export const GPU_HEIGHT = 9;
/** Network ports: right edge of node A, left edge of node B. */
export const NIC_U = [140, 210] as const;
export const NIC_V = 60;

export const boardsFor = (topology: Topology): [number, number][] =>
  topology === 'single'
    ? [[0, 350]]
    : [
        [0, 140],
        [210, 350],
      ];

/**
 * Where each GPU sits (board coordinates). GPUs are numbered the way the ring visits them in the
 * contiguous order, so neighbours stand next to each other; node B mirrors node A, which keeps
 * the two GPUs that cross the network next to the network port.
 */
export function gpuCenters(gpus: number, topology: Topology): Point[] {
  if (topology === 'single') {
    const single: Record<number, Point[]> = {
      2: [
        [120, 60],
        [230, 60],
      ],
      4: [
        [120, 32],
        [230, 32],
        [230, 88],
        [120, 88],
      ],
      8: [
        [50, 32],
        [133, 32],
        [217, 32],
        [300, 32],
        [300, 88],
        [217, 88],
        [133, 88],
        [50, 88],
      ],
    };
    return single[gpus];
  }
  const nodeA: Record<number, Point[]> = {
    2: [[90, 60]],
    4: [
      [95, 32],
      [95, 88],
    ],
    8: [
      [100, 32],
      [42, 32],
      [42, 88],
      [100, 88],
    ],
  };
  const a = nodeA[gpus];
  return [...a, ...a.map(([u, v]): Point => [350 - u, BOARD_DEPTH - v])];
}
