import { useEffect, useState } from 'react';

/**
 * Animation progress 0 → 1 for one requested animation, identified by `id`. Without a request
 * (`id === null`) the end state is shown, so reduced motion and static reading need no frames.
 */
export function useProgress(id: number | null, duration: number) {
  const [progress, setProgress] = useState(1);
  useEffect(() => {
    if (id === null) return;
    let frame = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const p = Math.min(1, (now - start) / duration);
      setProgress(p);
      if (p < 1) frame = requestAnimationFrame(tick);
    };
    setProgress(0);
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [id, duration]);
  return id === null ? 1 : progress;
}

/** Ease-in-out for packets travelling along a link. */
export const ease = (t: number) => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);

/** Progress of a sub-interval [from, to] of the whole animation, clamped to 0…1. */
export const span = (progress: number, from: number, to: number) =>
  Math.max(0, Math.min(1, (progress - from) / (to - from)));
