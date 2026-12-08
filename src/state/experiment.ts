import type { Matrix } from '../math/attention';
import { HEAD_OPTIONS, type HeadCount } from '../math/multihead';
import {
  CROSS_SOURCE,
  CROSS_TARGET,
  SOURCE_MODES,
  type CrossEdit,
  type SourceMode,
} from '../math/cross';
import { ERROR_ROWS, type ErrorRow } from '../math/backward';
import { ARCHITECTURE_NODES, LESSON_MODES, type ArchitectureNode, type LessonMode } from './lesson';
import { T } from '../i18n';

export const STEP_COUNT = 5;
/** 投影 → 切分多头 → 矩阵变形 → 每头 Attention → Concatenate → Wo */
export const HEAD_STEP_COUNT = 6;
/** 两路输入 → 打分 → 屏蔽与归一化 → 加权求和 → 与自注意力对照 */
export const CROSS_STEP_COUNT = 5;
/** 前向与损失 → 穿过 O = PV → 穿过 Softmax → 穿过打分 → 回到 W 和 X → 核对与更新 */
export const BACKWARD_STEP_COUNT = 6;
export type Preset = 'basic' | 'value' | 'causal' | 'uniform' | 'bidirectional';

/** The multi-head lesson keeps its own timeline, so it never mixes with the single-head steps. */
export interface HeadsState {
  step: number;
  numHeads: HeadCount;
  query: number;
  /** Executed activation intervention K[t0, d3] += keyDelta (the draft slider is not shared). */
  keyDelta: number;
}

/** The cross-attention lesson keeps its own timeline as well. */
export interface CrossState {
  step: number;
  /** Observed decoder (target) position. */
  query: number;
  source: SourceMode;
  /** Executed intervention on one hidden-state row; delta 0 means none. The draft is not shared. */
  edit: CrossEdit;
}

/** The backpropagation lesson keeps its own timeline and settings too. */
export interface BackwardState {
  step: number;
  /** Observed position: its rows of dO, dP, dS, dQ and its column of dK, dV are worked out. */
  query: number;
  causal: boolean;
  /** Executed intervention: -1 means every row of O carries error, otherwise only that row. */
  errorRow: ErrorRow;
  /** Learning rate of the SGD step in the last step. */
  eta: number;
}

export interface ExperimentState {
  version: 5;
  config: { causal: boolean; scaled: boolean };
  input: { x: Matrix; keyDelta: number; valueDelta: number };
  step: number;
  seed: number;
  view: {
    query: number;
    key: number;
    explanations: boolean;
    speed: number;
    lesson: LessonMode;
    architectureNode: ArchitectureNode;
  };
  heads: HeadsState;
  cross: CrossState;
  backward: BackwardState;
}

function initialHeads(): HeadsState {
  return { step: 0, numHeads: 2, query: 2, keyDelta: 0 };
}

export function initialCross(): CrossState {
  return { step: 0, query: 0, source: 'plain', edit: { side: 'source', row: 0, delta: 0 } };
}

export function initialBackward(): BackwardState {
  return { step: 0, query: 1, causal: true, errorRow: -1, eta: 0.5 };
}

export function initialState(): ExperimentState {
  return {
    version: 5,
    config: { causal: true, scaled: true },
    input: {
      x: [
        [1, 0],
        [0, 1],
        [1, 1],
      ],
      keyDelta: 0,
      valueDelta: 0,
    },
    step: 0,
    seed: 42,
    view: {
      query: 1,
      key: 0,
      explanations: true,
      speed: 1,
      lesson: 'overview',
      architectureNode: 'attention',
    },
    heads: initialHeads(),
    cross: initialCross(),
    backward: initialBackward(),
  };
}

export function presetState(preset: Preset): ExperimentState {
  const state = initialState();
  state.view.lesson = 'numbers';
  if (preset === 'value') {
    state.input.valueDelta = 2;
    state.step = 4;
  }
  if (preset === 'causal') {
    state.config.causal = true;
    state.view.query = 1;
    state.step = 2;
  }
  if (preset === 'uniform') {
    state.config.causal = false;
    state.input.x = [
      [0, 0],
      [0, 0],
      [0, 0],
    ];
    state.step = 3;
  }
  if (preset === 'bidirectional') {
    state.config.causal = false;
    state.step = 2;
  }
  return state;
}

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}
function bounded(value: unknown, min: number, max: number, integer = false): value is number {
  return (
    typeof value === 'number' &&
    Number.isFinite(value) &&
    value >= min &&
    value <= max &&
    (!integer || Number.isInteger(value))
  );
}

function validateHeads(value: unknown): HeadsState | null {
  if (!record(value)) return null;
  const { step, numHeads, query, keyDelta } = value;
  if (
    !bounded(step, 0, HEAD_STEP_COUNT - 1, true) ||
    !HEAD_OPTIONS.some((option) => option === numHeads) ||
    !bounded(query, 0, 2, true) ||
    !bounded(keyDelta, -4, 4)
  )
    return null;
  return { step, numHeads: numHeads as HeadCount, query, keyDelta };
}

function validateCross(value: unknown): CrossState | null {
  if (!record(value) || !record(value.edit)) return null;
  const { step, query, source, edit } = value;
  if (
    !bounded(step, 0, CROSS_STEP_COUNT - 1, true) ||
    !bounded(query, 0, CROSS_TARGET.length - 1, true) ||
    !SOURCE_MODES.some((mode) => mode === source)
  )
    return null;
  const rows =
    edit.side === 'target'
      ? CROSS_TARGET.length
      : CROSS_SOURCE.length + (source === 'plain' ? 0 : 1);
  if (
    (edit.side !== 'source' && edit.side !== 'target') ||
    !bounded(edit.row, 0, rows - 1, true) ||
    !bounded(edit.delta, -4, 4)
  )
    return null;
  return {
    step,
    query,
    source: source as SourceMode,
    edit: { side: edit.side, row: edit.row, delta: edit.delta },
  };
}

function validateBackward(value: unknown): BackwardState | null {
  if (!record(value)) return null;
  const { step, query, causal, errorRow, eta } = value;
  if (
    !bounded(step, 0, BACKWARD_STEP_COUNT - 1, true) ||
    !bounded(query, 0, 2, true) ||
    typeof causal !== 'boolean' ||
    !ERROR_ROWS.some((row) => row === errorRow) ||
    !bounded(eta, 0, 2)
  )
    return null;
  return { step, query, causal, errorRow: errorRow as ErrorRow, eta };
}

export function validateState(value: unknown): ExperimentState | null {
  if (
    !record(value) ||
    ![1, 2, 3, 4, 5].includes(value.version as number) ||
    !record(value.config) ||
    !record(value.input) ||
    !record(value.view)
  )
    return null;
  const { config, input, view } = value;
  const lesson = value.version === 1 ? 'numbers' : view.lesson;
  const architectureNode = value.version === 1 ? 'attention' : view.architectureNode;
  if (
    !LESSON_MODES.some((mode) => mode === lesson) ||
    !ARCHITECTURE_NODES.some((node) => node === architectureNode)
  )
    return null;
  // Links created before the multi-head lesson existed start it from its default example.
  const version = value.version as number;
  const heads = version >= 3 ? validateHeads(value.heads) : initialHeads();
  if (!heads) return null;
  // Links created before the cross-attention lesson existed start it from its default example.
  const cross = version >= 4 ? validateCross(value.cross) : initialCross();
  if (!cross) return null;
  if (lesson === 'cross' && version < 4) return null;
  // Links created before the backpropagation lesson existed start it from its default example.
  const backward = version === 5 ? validateBackward(value.backward) : initialBackward();
  if (!backward) return null;
  if (lesson === 'backward' && version < 5) return null;
  if (typeof config.causal !== 'boolean' || typeof config.scaled !== 'boolean') return null;
  if (!bounded(input.keyDelta, -4, 4) || !bounded(input.valueDelta, -4, 4)) return null;
  if (
    !Array.isArray(input.x) ||
    input.x.length !== 3 ||
    !input.x.every(
      (row) => Array.isArray(row) && row.length === 2 && row.every((x) => bounded(x, -4, 4)),
    )
  )
    return null;
  if (!bounded(value.step, 0, STEP_COUNT - 1, true) || !bounded(value.seed, 0, 999999, true))
    return null;
  if (
    !bounded(view.query, 0, 2, true) ||
    !bounded(view.key, 0, 2, true) ||
    typeof view.explanations !== 'boolean' ||
    !bounded(view.speed, 0.5, 2) ||
    ![0.5, 1, 2].includes(view.speed)
  )
    return null;
  // Reconstruct a whitelist: unrelated/private fields are never serialized.
  return {
    version: 5,
    config: { causal: config.causal, scaled: config.scaled },
    input: {
      x: input.x.map((row) => [...row]),
      keyDelta: input.keyDelta,
      valueDelta: input.valueDelta,
    },
    step: value.step,
    seed: value.seed,
    view: {
      query: view.query,
      key: view.key,
      explanations: view.explanations,
      speed: view.speed,
      lesson: lesson as LessonMode,
      architectureNode: architectureNode as ArchitectureNode,
    },
    heads,
    cross,
    backward,
  };
}

export function serializeState(state: ExperimentState): string {
  const clean = validateState(state);
  if (!clean) throw new Error('实验状态超出允许范围。');
  return '#lab=' + encodeURIComponent(JSON.stringify(clean));
}

export function restoreState(hash: string): { state: ExperimentState; warning: string | null } {
  if (!hash) return { state: initialState(), warning: null };
  try {
    if (hash.length > 6000 || !hash.startsWith('#lab=')) throw new Error('Invalid link');
    const state = validateState(JSON.parse(decodeURIComponent(hash.slice(5))));
    if (state) return { state, warning: null };
  } catch {
    /* Invalid links always fall back to a safe, complete example. */
  }
  return { state: initialState(), warning: T('分享链接无效或版本不受支持，已恢复基础示例。') };
}

export function moveStep(state: ExperimentState, delta: number): ExperimentState {
  return { ...state, step: Math.max(0, Math.min(STEP_COUNT - 1, state.step + delta)) };
}

export function moveHeadStep(state: ExperimentState, delta: number): ExperimentState {
  const step = Math.max(0, Math.min(HEAD_STEP_COUNT - 1, state.heads.step + delta));
  return { ...state, heads: { ...state.heads, step } };
}

export function moveCrossStep(state: ExperimentState, delta: number): ExperimentState {
  const step = Math.max(0, Math.min(CROSS_STEP_COUNT - 1, state.cross.step + delta));
  return { ...state, cross: { ...state.cross, step } };
}

export function moveBackwardStep(state: ExperimentState, delta: number): ExperimentState {
  const step = Math.max(0, Math.min(BACKWARD_STEP_COUNT - 1, state.backward.step + delta));
  return { ...state, backward: { ...state.backward, step } };
}
