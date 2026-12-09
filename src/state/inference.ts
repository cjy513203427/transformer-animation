import { MAX_DECODE_STEPS, VOCAB, type PaddingOptions } from '../math/inference';
import {
  AXES,
  BITS,
  BUDGETS,
  POLICIES,
  type Axis,
  type Bits,
  type Budget,
  type Policy,
} from '../math/cacheBudget';
import { T } from '../i18n';

/**
 * 训练并行 → 无缓存基线 → Prefill → Decode 一步 → 缓存对照重算 → 缓存何时失效 → Padding 与批量
 * → 缓存淘汰 → 缓存量化
 */
export const INFERENCE_STEP_COUNT = 9;
/** The prompt used by every generation scene: a b c. */
export const PROMPT = [0, 1, 2];
/** The training sample: inputs a b c d, targets b c d e. */
export const TRAIN_SEQUENCE = [0, 1, 2, 3, 4];
/** The padding scene batches the prompt a b c with a shorter prompt e e. */
export const BATCH_PROMPTS = [PROMPT, [4, 4]];

export interface InferenceState {
  version: 3;
  step: number;
  view: { explanations: boolean; speed: number };
  /** Training counterfactual: replace input x[pos] with `token`, targets unchanged. */
  train: { pos: number; token: number; applied: boolean };
  /** Number of Decode steps shown (each step feeds one token and appends one cache entry). */
  decode: { steps: number };
  /** Cache scene: replace prompt token `pos`, or slide the window by one token. */
  cache: { mode: 'edit' | 'slide'; pos: number; token: number };
  /** Padding scene: which side gets PAD, whether PAD keys are masked, how positions are counted. */
  pad: PaddingOptions;
  /** Eviction scene: which entries a cache of `budget` entries keeps. */
  evict: { policy: Policy; budget: Budget };
  /** Quantization scene: bits per cached number and how K is grouped. */
  quant: { bits: Bits; keyAxis: Axis };
}

/** The book's §16.5 setting: right padding, PAD masked, positions from the real tokens. */
const initialPad = (): PaddingOptions => ({ side: 'right', maskPad: true, positions: 'real' });
const initialEvict = (): InferenceState['evict'] => ({ policy: 'window', budget: 8 });
const initialQuant = (): InferenceState['quant'] => ({ bits: 2, keyAxis: 'token' });

export function initialInferenceState(): InferenceState {
  return {
    version: 3,
    step: 0,
    view: { explanations: true, speed: 1 },
    train: { pos: 2, token: 5, applied: false },
    decode: { steps: 3 },
    cache: { mode: 'edit', pos: 1, token: 5 },
    pad: initialPad(),
    evict: initialEvict(),
    quant: initialQuant(),
  };
}

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}
function int(value: unknown, min: number, max: number): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= min && value <= max;
}

export function validateInferenceState(value: unknown): InferenceState | null {
  if (
    !record(value) ||
    (value.version !== 1 && value.version !== 2 && value.version !== 3) ||
    !record(value.view) ||
    !record(value.train) ||
    !record(value.decode) ||
    !record(value.cache)
  )
    return null;
  const { view, train, decode, cache } = value;
  const lastToken = VOCAB.length - 1;
  if (!int(value.step, 0, INFERENCE_STEP_COUNT - 1)) return null;
  if (typeof view.explanations !== 'boolean' || ![0.5, 1, 2].includes(view.speed as number))
    return null;
  if (
    !int(train.pos, 0, TRAIN_SEQUENCE.length - 2) ||
    !int(train.token, 0, lastToken) ||
    typeof train.applied !== 'boolean'
  )
    return null;
  if (!int(decode.steps, 1, MAX_DECODE_STEPS)) return null;
  if (
    (cache.mode !== 'edit' && cache.mode !== 'slide') ||
    !int(cache.pos, 0, PROMPT.length - 1) ||
    !int(cache.token, 0, lastToken)
  )
    return null;
  // Version 1 links predate the padding scene and start it from the book's setting.
  const pad = value.version === 1 ? initialPad() : value.pad;
  if (
    !record(pad) ||
    (pad.side !== 'left' && pad.side !== 'right') ||
    typeof pad.maskPad !== 'boolean' ||
    (pad.positions !== 'real' && pad.positions !== 'slot')
  )
    return null;
  // Links before version 3 predate the eviction and quantization scenes: start them from defaults.
  const evict = value.version === 3 ? value.evict : initialEvict();
  const quant = value.version === 3 ? value.quant : initialQuant();
  if (
    !record(evict) ||
    !POLICIES.some((p) => p === evict.policy) ||
    !BUDGETS.some((b) => b === evict.budget) ||
    !record(quant) ||
    !BITS.some((b) => b === quant.bits) ||
    !AXES.some((a) => a === quant.keyAxis)
  )
    return null;
  // Rebuild from a whitelist so unrelated fields never travel inside a shared link.
  return {
    version: 3,
    step: value.step,
    view: { explanations: view.explanations, speed: view.speed as number },
    train: { pos: train.pos, token: train.token, applied: train.applied },
    decode: { steps: decode.steps },
    cache: { mode: cache.mode, pos: cache.pos, token: cache.token },
    pad: { side: pad.side, maskPad: pad.maskPad, positions: pad.positions },
    evict: { policy: evict.policy as Policy, budget: evict.budget as Budget },
    quant: { bits: quant.bits as Bits, keyAxis: quant.keyAxis as Axis },
  };
}

export function serializeInferenceState(state: InferenceState): string {
  const clean = validateInferenceState(state);
  if (!clean) throw new Error('训练与缓存实验状态超出允许范围。');
  return '#inf=' + encodeURIComponent(JSON.stringify(clean));
}

export function restoreInferenceState(hash: string): {
  state: InferenceState;
  warning: string | null;
} {
  if (!hash) return { state: initialInferenceState(), warning: null };
  try {
    if (hash.length > 2000 || !hash.startsWith('#inf=')) throw new Error('Invalid link');
    const state = validateInferenceState(JSON.parse(decodeURIComponent(hash.slice(5))));
    if (state) return { state, warning: null };
  } catch {
    /* Invalid links fall back to the complete default example. */
  }
  return {
    state: initialInferenceState(),
    warning: T('分享链接无效或版本不受支持，已恢复默认示例。'),
  };
}

export function moveInferenceStep(state: InferenceState, delta: number): InferenceState {
  return {
    ...state,
    step: Math.max(0, Math.min(INFERENCE_STEP_COUNT - 1, state.step + delta)),
  };
}
