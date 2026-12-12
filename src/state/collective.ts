import {
  BATCH,
  GPU_COUNTS,
  LOGITS,
  SLOWDOWNS,
  TOPOLOGIES,
  VOCAB,
  type SyncConfig,
  type SyncInput,
} from '../math/collective';
import { T } from '../i18n';

/** Local gradients → central sum → reduce-scatter → all-gather → topology → overlap. */
export const SYNC_STEP_COUNT = 6;
/** a b | a c | d d | e a: four GPUs see different tokens; token a appears on three of them. */
export const DEFAULT_TOKENS = [0, 1, 0, 2, 3, 3, 4, 0];
export const SYNC_PRESETS = {
  different: { tokens: DEFAULT_TOKENS, logits: 'uniform' },
  /** With 2 or 4 GPUs every shard is a b (a b): the local gradients agree before any sync. */
  same: { tokens: [0, 1, 0, 1, 0, 1, 0, 1], logits: 'uniform' },
  trained: { tokens: DEFAULT_TOKENS, logits: 'trained' },
} as const satisfies Record<string, Pick<SyncInput, 'tokens' | 'logits'>>;
export type SyncPreset = keyof typeof SYNC_PRESETS;

export interface SyncState {
  version: 1;
  step: number;
  seed: number;
  config: SyncConfig;
  input: SyncInput;
  view: { explanations: boolean; speed: number };
}

export function initialSyncState(): SyncState {
  return {
    version: 1,
    step: 0,
    seed: 42,
    config: { gpus: 4, topology: 'contiguous', slowdown: 4, compute: 1, overlap: false },
    input: { tokens: DEFAULT_TOKENS.slice(), logits: 'uniform', round: 0 },
    view: { explanations: true, speed: 1 },
  };
}

/** Sub-steps of a step: the central sum has two phases; each ring phase has N − 1 rounds. */
export function roundCount(step: number, gpus: number) {
  if (step === 1) return 2;
  if (step === 2 || step === 3) return gpus - 1;
  return 0;
}

export function presetOf(input: Pick<SyncInput, 'tokens' | 'logits'>): SyncPreset | null {
  for (const [name, preset] of Object.entries(SYNC_PRESETS))
    if (preset.logits === input.logits && preset.tokens.every((t, i) => input.tokens[i] === t))
      return name as SyncPreset;
  return null;
}

/**
 * Moving to another step starts its rounds from the beginning; stepping back by one lands on the
 * finished state of the previous step, so “← 上一步” shows what “下一步 →” had just left.
 */
export function enterStep(state: SyncState, step: number): SyncState {
  const target = Math.max(0, Math.min(SYNC_STEP_COUNT - 1, step));
  const round = target === state.step - 1 ? roundCount(target, state.config.gpus) : 0;
  return { ...state, step: target, input: { ...state.input, round } };
}

const record = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);
const int = (value: unknown, min: number, max: number): value is number =>
  typeof value === 'number' && Number.isInteger(value) && value >= min && value <= max;
const quarter = (value: unknown, min: number, max: number): value is number =>
  typeof value === 'number' &&
  Number.isFinite(value) &&
  value >= min &&
  value <= max &&
  Number.isInteger(value * 4);
const oneOf = <T>(value: unknown, options: readonly T[]): value is T =>
  options.includes(value as T);

export function validateSyncState(value: unknown): SyncState | null {
  if (
    !record(value) ||
    value.version !== 1 ||
    !record(value.config) ||
    !record(value.input) ||
    !record(value.view)
  )
    return null;
  const { config, input, view } = value;
  if (!int(value.step, 0, SYNC_STEP_COUNT - 1) || !int(value.seed, 1, 9999)) return null;
  if (
    !oneOf(config.gpus, GPU_COUNTS) ||
    !oneOf(config.topology, TOPOLOGIES) ||
    !oneOf(config.slowdown, SLOWDOWNS) ||
    !quarter(config.compute, 0.25, 4) ||
    typeof config.overlap !== 'boolean'
  )
    return null;
  if (
    !Array.isArray(input.tokens) ||
    input.tokens.length !== BATCH ||
    !input.tokens.every((t) => int(t, 0, VOCAB - 1)) ||
    !oneOf(input.logits, LOGITS) ||
    !int(input.round, 0, roundCount(value.step, config.gpus))
  )
    return null;
  if (typeof view.explanations !== 'boolean' || ![0.5, 1, 2].includes(view.speed as number))
    return null;
  // Whitelist every nested field: transient predictions cannot enter a link.
  return {
    version: 1,
    step: value.step,
    seed: value.seed,
    config: {
      gpus: config.gpus,
      topology: config.topology,
      slowdown: config.slowdown,
      compute: config.compute,
      overlap: config.overlap,
    },
    input: { tokens: (input.tokens as number[]).slice(), logits: input.logits, round: input.round },
    view: { explanations: view.explanations, speed: view.speed as number },
  };
}

export function serializeSyncState(state: SyncState): string {
  const clean = validateSyncState(state);
  if (!clean) throw new Error('梯度同步实验状态超出允许范围。');
  return '#sync=' + encodeURIComponent(JSON.stringify(clean));
}

export function restoreSyncState(hash: string): { state: SyncState; warning: string | null } {
  if (!hash) return { state: initialSyncState(), warning: null };
  try {
    if (hash.length > 2000 || !hash.startsWith('#sync=')) throw new Error('Invalid link');
    const state = validateSyncState(JSON.parse(decodeURIComponent(hash.slice(6))));
    if (state) return { state, warning: null };
  } catch {
    // Unsupported or malformed links always restore a usable, deterministic example.
  }
  return { state: initialSyncState(), warning: T('分享链接无效或版本不受支持，已恢复默认示例。') };
}
