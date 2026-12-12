import {
  PARALLEL_STAGES,
  TOKENS,
  type ExpertCapacity,
  type MoEConfig,
  type MoEInput,
} from '../math/moe';
import { T } from '../i18n';

/** Router → Top-K → FFN → combine → load → expert parallel ledger. */
export const MOE_STEP_COUNT = 6;
export interface MoEState {
  version: 1;
  step: number;
  seed: number;
  config: Required<MoEConfig>;
  /** `stage`: how far the step-6 expert-parallel diagram has run (0 = routes chosen). */
  input: MoEInput & { stage: number };
  view: { explanations: boolean; speed: number };
}

export function initialMoEState(): MoEState {
  return {
    version: 1,
    step: 0,
    seed: 42,
    config: { topK: 2, topology: 'split', sharedExpert: false, capacity: 0 },
    input: { preset: 'balanced', token: 0, delta: 0, expertScale: 1, stage: 0 },
    view: { explanations: true, speed: 1 },
  };
}

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}
function int(value: unknown, min: number, max: number): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= min && value <= max;
}
function quarter(value: unknown, min: number, max: number): value is number {
  return (
    typeof value === 'number' &&
    Number.isFinite(value) &&
    value >= min &&
    value <= max &&
    Number.isInteger(value * 4)
  );
}

export function validateMoEState(value: unknown): MoEState | null {
  if (
    !record(value) ||
    value.version !== 1 ||
    !record(value.config) ||
    !record(value.input) ||
    !record(value.view)
  )
    return null;
  const { config, input, view } = value;
  if (!int(value.step, 0, MOE_STEP_COUNT - 1) || !int(value.seed, 1, 9999)) return null;
  if (
    (config.topK !== 1 && config.topK !== 2) ||
    (config.topology !== 'single' && config.topology !== 'split')
  )
    return null;
  // Links made before these fields existed restore with their defaults.
  const sharedExpert = config.sharedExpert === undefined ? false : config.sharedExpert;
  const capacity = config.capacity === undefined ? 0 : config.capacity;
  const stage = input.stage === undefined ? 0 : input.stage;
  if (typeof sharedExpert !== 'boolean') return null;
  if (capacity !== 0 && capacity !== 1 && capacity !== 2 && capacity !== 3) return null;
  if (
    (input.preset !== 'balanced' && input.preset !== 'concentrated') ||
    !int(input.token, 0, TOKENS - 1) ||
    !quarter(input.delta, -2, 2) ||
    !quarter(input.expertScale, 0, 2) ||
    !int(stage, 0, PARALLEL_STAGES.length - 1)
  )
    return null;
  if (typeof view.explanations !== 'boolean' || ![0.5, 1, 2].includes(view.speed as number))
    return null;
  // Rebuild all nested objects from a whitelist; private fields cannot enter shared links.
  return {
    version: 1,
    step: value.step,
    seed: value.seed,
    config: {
      topK: config.topK,
      topology: config.topology,
      sharedExpert,
      capacity: capacity as ExpertCapacity,
    },
    input: {
      preset: input.preset,
      token: input.token,
      delta: input.delta,
      expertScale: input.expertScale,
      stage,
    },
    view: { explanations: view.explanations, speed: view.speed as number },
  };
}

export function serializeMoEState(state: MoEState): string {
  const clean = validateMoEState(state);
  if (!clean) throw new Error('MoE 实验状态超出允许范围。');
  return '#moe=' + encodeURIComponent(JSON.stringify(clean));
}

export function restoreMoEState(hash: string): { state: MoEState; warning: string | null } {
  if (!hash) return { state: initialMoEState(), warning: null };
  try {
    if (hash.length > 2000 || !hash.startsWith('#moe=')) throw new Error('Invalid link');
    const state = validateMoEState(JSON.parse(decodeURIComponent(hash.slice(5))));
    if (state) return { state, warning: null };
  } catch {
    // Malformed or unsupported URLs restore a complete, usable example.
  }
  return { state: initialMoEState(), warning: T('分享链接无效或版本不受支持，已恢复默认示例。') };
}

export function moveMoEStep(state: MoEState, delta: number): MoEState {
  return { ...state, step: Math.max(0, Math.min(MOE_STEP_COUNT - 1, state.step + delta)) };
}

/** Auto-play has nothing left once the last step's diagram has run its last stage. */
export function moeAutoplayDone(state: MoEState) {
  return state.step === MOE_STEP_COUNT - 1 && state.input.stage === PARALLEL_STAGES.length - 1;
}

/**
 * One tick of auto-play. Steps 1–5 move on; step 6 runs the expert-parallel diagram stage by
 * stage, from the routes to the combine. Returns null when there is nothing left.
 */
export function autoplayMoE(state: MoEState): MoEState | null {
  if (moeAutoplayDone(state)) return null;
  if (state.step < MOE_STEP_COUNT - 1) {
    const next = moveMoEStep(state, 1);
    return next.step === MOE_STEP_COUNT - 1
      ? { ...next, input: { ...next.input, stage: 0 } }
      : next;
  }
  return { ...state, input: { ...state.input, stage: state.input.stage + 1 } };
}
