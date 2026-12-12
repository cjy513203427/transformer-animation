import { softmax } from './attention';

/**
 * Data-parallel gradient synchronisation on the smallest language model that has a gradient: one
 * vector of P = 8 logits over the tokens a–h, trained with cross-entropy (a unigram model that
 * ignores context). Every GPU holds the same logits and a different shard of the global batch.
 *
 * Times are a teaching ledger in units u: the time one GPU needs to send one whole gradient (P
 * numbers) over an intra-node link. Two nodes share one inter-node link that is `slowdown` times
 * slower; transfers that cross it in the same direction at the same time share its bandwidth.
 * Messages have no start-up latency. None of this is a measurement of real hardware.
 */
export const VOCAB = 8;
export const BATCH = 8;
/** Layers of the timing model in the last step; each layer's gradient is one whole gradient. */
export const LAYERS = 4;
export const LEARNING_RATE = 0.5;
export const TOKEN_NAMES = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'] as const;
export const GPU_COUNTS = [2, 4, 8] as const;
export type GpuCount = (typeof GPU_COUNTS)[number];
export const TOPOLOGIES = ['single', 'contiguous', 'interleaved'] as const;
export type Topology = (typeof TOPOLOGIES)[number];
export const SLOWDOWNS = [1, 2, 4, 8] as const;
export type Slowdown = (typeof SLOWDOWNS)[number];
export const LOGITS = ['uniform', 'trained'] as const;
export type LogitsPreset = (typeof LOGITS)[number];

export interface SyncConfig {
  gpus: GpuCount;
  topology: Topology;
  slowdown: Slowdown;
  /** Forward time of one layer in u; the backward pass of a layer takes twice as long. */
  compute: number;
  overlap: boolean;
}
export interface SyncInput {
  tokens: number[];
  logits: LogitsPreset;
  /** Sub-step inside the current step: phase of the central sum, or ring round. */
  round: number;
}

const mod = (a: number, n: number) => ((a % n) + n) % n;
export const sumVectors = (vectors: number[][]) =>
  vectors.reduce((total, v) => total.map((x, i) => x + v[i]));
export const maxAbsDifference = (a: number[], b: number[]) =>
  Math.max(0, ...a.map((x, i) => Math.abs(x - b[i])));

/** Seeded logits on a 0.25 grid in [−2, 2], so the probabilities are not short binary fractions. */
export function trainedLogits(seed: number): number[] {
  let n = seed >>> 0;
  return Array.from({ length: VOCAB }, () => {
    n = (Math.imul(n, 1664525) + 1013904223) >>> 0;
    return ((n % 17) - 8) / 4;
  });
}
export const logitsFor = (preset: LogitsPreset, seed: number) =>
  preset === 'uniform' ? Array<number>(VOCAB).fill(0) : trainedLogits(seed);

/** Tokens of one GPU: the global batch is split in order into equal shards. */
export function shard(tokens: number[], gpu: number, gpus: number) {
  const size = tokens.length / gpus;
  return tokens.slice(gpu * size, (gpu + 1) * size);
}
export function tokenCounts(tokens: number[]) {
  const counts = Array<number>(VOCAB).fill(0);
  for (const token of tokens) counts[token] += 1;
  return counts;
}
/** Mean cross-entropy over `tokens` of the unigram model softmax(w), and its gradient p − c/m. */
export function lossAndGradient(w: number[], tokens: number[]) {
  const p = softmax(w);
  const counts = tokenCounts(tokens);
  const loss = -tokens.reduce((s, t) => s + Math.log(p[t]), 0) / tokens.length;
  return { loss, gradient: p.map((pv, v) => pv - counts[v] / tokens.length) };
}

/** GPUs 0 … N/2 − 1 sit in node A, the rest in node B (single topology: everything in A). */
export const nodeOf = (gpu: number, gpus: number, topology: Topology) =>
  topology === 'single' || gpu < gpus / 2 ? 0 : 1;

/** Order of the GPUs around the ring. The interleaved ring alternates between the two nodes. */
export function ringOrder(gpus: number, topology: Topology): number[] {
  const ids = Array.from({ length: gpus }, (_, i) => i);
  if (topology !== 'interleaved') return ids;
  const half = gpus / 2;
  return ids.map((k) => (k % 2 === 0 ? k / 2 : half + (k - 1) / 2));
}

export interface Chunk {
  values: number[];
  /** GPUs whose gradients are already summed into this chunk, in the order they were added. */
  sources: number[];
}
export interface Transfer {
  from: number;
  to: number;
  chunk: number;
  values: number[];
  sources: number[];
  /** Ring: the receiver adds (reduce) or overwrites (gather). Central: sum at the root, broadcast. */
  phase: 'reduce' | 'gather' | 'collect' | 'broadcast';
}
export interface Trace {
  /** buffers[s][gpu][chunk]: every GPU's buffer after s sub-steps. */
  buffers: Chunk[][][];
  /** transfers[s − 1]: what moves during sub-step s. */
  transfers: Transfer[][];
}
const copyBuffers = (state: Chunk[][]) =>
  state.map((chunks) =>
    chunks.map((c) => ({ values: c.values.slice(), sources: c.sources.slice() })),
  );

/**
 * Ring AllReduce = Reduce-Scatter (N − 1 rounds) + All-Gather (N − 1 rounds). In reduce round r
 * the GPU at ring position k sends chunk (k − r) mod N to position k + 1, which adds it to its own
 * copy; after N − 1 rounds position k holds the full sum of chunk (k + 1) mod N. In gather round r
 * it sends chunk (k + 1 − r) mod N, which the receiver copies. All sends of a round happen at once.
 */
export function ringAllReduce(
  gradients: number[][],
  order: number[],
): Trace & { chunkSize: number } {
  const n = gradients.length;
  const size = gradients[0].length / n;
  if (!Number.isInteger(size)) throw new Error('梯度长度必须能被卡数整除。');
  let state: Chunk[][] = gradients.map((g, gpu) =>
    Array.from({ length: n }, (_, c) => ({
      values: g.slice(c * size, (c + 1) * size),
      sources: [gpu],
    })),
  );
  const buffers = [copyBuffers(state)];
  const transfers: Transfer[][] = [];
  for (let s = 0; s < 2 * (n - 1); s++) {
    const gather = s >= n - 1;
    const r = gather ? s - (n - 1) : s;
    const round: Transfer[] = order.map((from, k) => {
      const chunk = mod(gather ? k + 1 - r : k - r, n);
      return {
        from,
        to: order[(k + 1) % n],
        chunk,
        values: state[from][chunk].values.slice(),
        sources: state[from][chunk].sources.slice(),
        phase: gather ? 'gather' : 'reduce',
      };
    });
    const next = copyBuffers(state);
    for (const t of round) {
      const own = state[t.to][t.chunk];
      next[t.to][t.chunk] = gather
        ? { values: t.values.slice(), sources: t.sources.slice() }
        : {
            values: t.values.map((v, i) => v + own.values[i]),
            sources: [...t.sources, ...own.sources],
          };
    }
    state = next;
    buffers.push(copyBuffers(state));
    transfers.push(round);
  }
  return { buffers, transfers, chunkSize: size };
}

/**
 * The obvious alternative (NCCL documents Reduce followed by Broadcast as an AllReduce): every GPU
 * sends its whole gradient to the root, which adds them in GPU order and sends the sum back.
 */
export function centralAllReduce(gradients: number[][], root = 0): Trace {
  const whole = (values: number[], sources: number[]): Chunk[] => [{ values, sources }];
  const others = gradients.map((_, gpu) => gpu).filter((gpu) => gpu !== root);
  const start = gradients.map((g, gpu) => whole(g.slice(), [gpu]));
  const collect: Transfer[] = others.map((from) => ({
    from,
    to: root,
    chunk: 0,
    values: gradients[from].slice(),
    sources: [from],
    phase: 'collect',
  }));
  // The root adds the arrivals in queue order, which is GPU order: the same sum as sumVectors.
  const sources = [root, ...others];
  const total = sumVectors(sources.map((gpu) => gradients[gpu]));
  const afterCollect = start.map((b, gpu) => (gpu === root ? whole(total.slice(), sources) : b));
  const broadcast: Transfer[] = others.map((to) => ({
    from: root,
    to,
    chunk: 0,
    values: total.slice(),
    sources,
    phase: 'broadcast',
  }));
  const afterBroadcast = gradients.map(() => whole(total.slice(), sources));
  return { buffers: [start, afterCollect, afterBroadcast], transfers: [collect, broadcast] };
}

/** Numbers each GPU sends and receives over a whole trace. */
export function traffic(trace: Trace, gpus: number) {
  const sent = Array<number>(gpus).fill(0);
  const received = Array<number>(gpus).fill(0);
  for (const round of trace.transfers)
    for (const t of round) {
      sent[t.from] += t.values.length;
      received[t.to] += t.values.length;
    }
  return { sent, received, busiest: Math.max(...sent, ...received) };
}

export interface RingEdge {
  from: number;
  to: number;
  /** True when the edge crosses between the two nodes. */
  cross: boolean;
  /** Time in u for this edge's chunk to arrive within one round, after sharing the link. */
  duration: number;
  /** Time in u the receiver waits for the slowest edge before the next round can start. */
  wait: number;
  /** Transfers that share this edge's physical link in the same direction (1 = alone). */
  sharing: number;
}
/**
 * One ring round: every GPU sends P/N numbers at once. An intra-node edge takes 1/N u; edges that
 * cross the nodes in the same direction share the inter-node link, so each of the k of them takes
 * k · slowdown / N u. The next round needs this round's chunks, so a round lasts as long as its
 * slowest edge, and an AllReduce takes 2(N − 1) rounds.
 */
export function ringTiming(gpus: number, topology: Topology, slowdown: number) {
  const order = ringOrder(gpus, topology);
  const raw = order.map((from, k) => {
    const to = order[(k + 1) % gpus];
    const a = nodeOf(from, gpus, topology);
    const b = nodeOf(to, gpus, topology);
    return { from, to, cross: a !== b, direction: a < b ? 1 : -1 };
  });
  const sharing = (direction: number) =>
    raw.filter((e) => e.cross && e.direction === direction).length;
  const chunk = 1 / gpus;
  const durations = raw.map((e) => (e.cross ? sharing(e.direction) * chunk * slowdown : chunk));
  const round = Math.max(...durations);
  const edges: RingEdge[] = raw.map((e, i) => ({
    from: e.from,
    to: e.to,
    cross: e.cross,
    duration: durations[i],
    wait: round - durations[i],
    sharing: e.cross ? sharing(e.direction) : 1,
  }));
  return {
    order,
    edges,
    round,
    rounds: 2 * (gpus - 1),
    total: 2 * (gpus - 1) * round,
    /** Busy share of the links, averaged over the ring edges. */
    linkUse: durations.reduce((s, d) => s + d, 0) / (gpus * round),
  };
}
export type RingTiming = ReturnType<typeof ringTiming>;

export interface Segment {
  start: number;
  end: number;
  /** Layer index 0 … L − 1; −1 for the idle wait. */
  layer: number;
  kind: 'forward' | 'backward' | 'sync' | 'idle';
}
/**
 * One training step of L layers on every GPU: forward 0 … L − 1, backward L − 1 … 0 at twice the
 * forward time, then each layer's gradient is all-reduced (one whole gradient per layer). Without
 * overlap every AllReduce waits for the end of the backward pass; with overlap (DDP-style buckets,
 * one per layer) a layer's AllReduce starts once its gradient is ready and the link is free. The
 * optimizer runs after the last AllReduce; its time is ignored.
 */
export function stepTimeline(
  layers: number,
  forward: number,
  syncPerLayer: number,
  overlap: boolean,
) {
  const compute: Segment[] = [];
  let t = 0;
  for (let layer = 0; layer < layers; layer++) {
    compute.push({ start: t, end: t + forward, layer, kind: 'forward' });
    t += forward;
  }
  const ready: number[] = [];
  for (let layer = layers - 1; layer >= 0; layer--) {
    compute.push({ start: t, end: t + 2 * forward, layer, kind: 'backward' });
    t += 2 * forward;
    ready[layer] = t;
  }
  const computeTime = t;
  const sync: Segment[] = [];
  let free = 0;
  for (let layer = layers - 1; layer >= 0; layer--) {
    const start = Math.max(free, overlap ? ready[layer] : computeTime);
    sync.push({ start, end: start + syncPerLayer, layer, kind: 'sync' });
    free = start + syncPerLayer;
  }
  const stepTime = Math.max(computeTime, free);
  const idle: Segment[] =
    stepTime > computeTime ? [{ start: computeTime, end: stepTime, layer: -1, kind: 'idle' }] : [];
  const syncTime = layers * syncPerLayer;
  const exposed = stepTime - computeTime;
  return {
    compute,
    sync,
    idle,
    computeTime,
    syncTime,
    stepTime,
    exposed,
    hidden: syncTime - exposed,
    utilization: computeTime / stepTime,
  };
}
export type Timeline = ReturnType<typeof stepTimeline>;

export function computeSync(
  config: SyncConfig,
  input: Pick<SyncInput, 'tokens' | 'logits'>,
  seed: number,
) {
  const { gpus, topology } = config;
  const w = logitsFor(input.logits, seed);
  const p = softmax(w);
  const shards = Array.from({ length: gpus }, (_, gpu) => shard(input.tokens, gpu, gpus));
  const local = shards.map((tokens) => lossAndGradient(w, tokens));
  const gradients = local.map((l) => l.gradient);
  const full = lossAndGradient(w, input.tokens);
  const reference = sumVectors(gradients);
  const mean = gradients[0].map((_, v) => gradients.reduce((s, g) => s + g[v], 0) / gpus);
  const order = ringOrder(gpus, topology);
  const ring = ringAllReduce(gradients, order);
  const central = centralAllReduce(gradients);
  const ringSums = ring.buffers.at(-1)!.map((chunks) => chunks.flatMap((c) => c.values));
  const centralSum = central.buffers.at(-1)![0][0].values;
  const synced = ringSums.map((sum) => sum.map((v) => v / gpus));
  const unsynced = gradients.map((g) => w.map((wv, v) => wv - LEARNING_RATE * g[v]));
  const updated = synced.map((g) => w.map((wv, v) => wv - LEARNING_RATE * g[v]));
  const timings = Object.fromEntries(
    (['single', 'contiguous', 'interleaved'] as const).map((t) => [
      t,
      ringTiming(gpus, t, config.slowdown),
    ]),
  ) as Record<Topology, RingTiming>;
  const timing = timings[topology];
  const timeline = {
    off: stepTimeline(LAYERS, config.compute, timing.total, false),
    on: stepTimeline(LAYERS, config.compute, timing.total, true),
  };
  return {
    w,
    p,
    shards,
    local,
    gradients,
    full,
    reference,
    mean,
    order,
    ring,
    central,
    ringSums,
    centralSum,
    synced,
    unsynced,
    updated,
    ringTraffic: traffic(ring, gpus),
    centralTraffic: traffic(central, gpus),
    timings,
    timing,
    timeline,
    checks: {
      /** Mean of the shard gradients against the full-batch gradient. */
      meanVsFull: maxAbsDifference(mean, full.gradient),
      /** Ring sum on every GPU against the plain left-to-right sum. */
      ringVsReference: Math.max(...ringSums.map((s) => maxAbsDifference(s, reference))),
      /** Largest difference between any two GPUs after the ring (each chunk is summed once). */
      ringReplicas: Math.max(...ringSums.map((s) => maxAbsDifference(s, ringSums[0]))),
      centralVsReference: maxAbsDifference(centralSum, reference),
      /** Spread of the logits after updating with unsynchronised gradients. */
      divergence: Math.max(...unsynced.map((u) => maxAbsDifference(u, unsynced[0]))),
      updatedReplicas: Math.max(...updated.map((u) => maxAbsDifference(u, updated[0]))),
    },
  };
}
export type SyncResult = ReturnType<typeof computeSync>;
