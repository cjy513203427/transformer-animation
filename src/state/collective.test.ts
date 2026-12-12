import { describe, expect, it } from 'vitest';
import {
  DEFAULT_TOKENS,
  SYNC_PRESETS,
  enterStep,
  initialSyncState,
  presetOf,
  restoreSyncState,
  roundCount,
  serializeSyncState,
  validateSyncState,
} from './collective';

describe('梯度同步可分享状态', () => {
  it('配置、token、logits、轮次、种子与阅读步骤完整往返', () => {
    const state = initialSyncState();
    state.step = 2;
    state.seed = 9999;
    state.config = { gpus: 8, topology: 'interleaved', slowdown: 8, compute: 2.75, overlap: true };
    state.input = { tokens: [7, 6, 5, 4, 3, 2, 1, 0], logits: 'trained', round: 7 };
    state.view = { explanations: false, speed: 0.5 };
    expect(restoreSyncState(serializeSyncState(state))).toEqual({ state, warning: null });
    expect(restoreSyncState('')).toEqual({ state: initialSyncState(), warning: null });
  });

  it.each([
    '#sync=%',
    '#sync=null',
    '#sync=[]',
    '#sync={}',
    '#sync=' + 'x'.repeat(2001),
    '#flash=1',
  ])('坏链接恢复默认示例：%s', (hash) => {
    const result = restoreSyncState(hash);
    expect(result.state).toEqual(initialSyncState());
    expect(result.warning).toContain('分享链接无效');
  });

  it('拒绝版本、类型、非有限数、错误刻度与越界配置', () => {
    const state = initialSyncState();
    const config = state.config;
    const input = state.input;
    const invalid = [
      null,
      [],
      { ...state, version: 2 },
      { ...state, step: 6 },
      { ...state, step: -1 },
      { ...state, seed: 0 },
      { ...state, seed: 10000 },
      { ...state, seed: 2.5 },
      { ...state, config: null },
      { ...state, config: { ...config, gpus: 3 } },
      { ...state, config: { ...config, gpus: '4' } },
      { ...state, config: { ...config, topology: 'ring' } },
      { ...state, config: { ...config, slowdown: 3 } },
      { ...state, config: { ...config, compute: 0 } },
      { ...state, config: { ...config, compute: 4.25 } },
      { ...state, config: { ...config, compute: 0.3 } },
      { ...state, config: { ...config, compute: NaN } },
      { ...state, config: { ...config, compute: Infinity } },
      { ...state, config: { ...config, overlap: 'true' } },
      { ...state, input: null },
      { ...state, input: { ...input, tokens: DEFAULT_TOKENS.slice(1) } },
      { ...state, input: { ...input, tokens: [...DEFAULT_TOKENS, 0] } },
      { ...state, input: { ...input, tokens: [8, 1, 0, 2, 3, 3, 4, 0] } },
      { ...state, input: { ...input, tokens: [-1, 1, 0, 2, 3, 3, 4, 0] } },
      { ...state, input: { ...input, tokens: [0.5, 1, 0, 2, 3, 3, 4, 0] } },
      { ...state, input: { ...input, tokens: 'abacddea' } },
      { ...state, input: { ...input, logits: 'random' } },
      { ...state, input: { ...input, round: -1 } },
      { ...state, input: { ...input, round: 0.5 } },
      { ...state, view: null },
      { ...state, view: { ...state.view, explanations: 1 } },
      { ...state, view: { ...state.view, speed: 3 } },
    ];
    for (const value of invalid) expect(validateSyncState(value)).toBeNull();
    expect(() => serializeSyncState({ ...state, step: 99 })).toThrow();
  });

  it('轮次上限随步骤与卡数变化', () => {
    const state = initialSyncState();
    const at = (step: number, gpus: 2 | 4 | 8, round: number) =>
      validateSyncState({
        ...state,
        step,
        config: { ...state.config, gpus },
        input: { ...state.input, round },
      });
    // Local gradients, topology and overlap have no rounds.
    for (const step of [0, 4, 5]) {
      expect(roundCount(step, 8)).toBe(0);
      expect(at(step, 8, 1)).toBeNull();
    }
    // The central sum always has two phases: collect, then broadcast.
    expect(at(1, 2, 2)).not.toBeNull();
    expect(at(1, 8, 3)).toBeNull();
    // Each ring phase has N − 1 rounds.
    for (const gpus of [2, 4, 8] as const)
      for (const step of [2, 3]) {
        expect(roundCount(step, gpus)).toBe(gpus - 1);
        expect(at(step, gpus, gpus - 1)).not.toBeNull();
        expect(at(step, gpus, gpus)).toBeNull();
      }
  });

  it('分享字段白名单移除笔记和临时预测', () => {
    const base = initialSyncState();
    const clean = validateSyncState({
      ...base,
      notes: 'PRIVATE',
      config: { ...base.config, private: 'PRIVATE' },
      input: { ...base.input, prediction: 'PRIVATE' },
      view: { ...base.view, answer: 'PRIVATE' },
    });
    expect(clean).toEqual(base);
    expect(JSON.stringify(clean)).not.toContain('PRIVATE');
  });

  it('换步从头播放轮次，后退一步回到上一步的结束状态', () => {
    const state = { ...initialSyncState(), step: 2 };
    state.input = { ...state.input, round: 2 };
    expect(enterStep(state, 3).input.round).toBe(0);
    expect(enterStep(state, 1).input.round).toBe(2);
    expect(enterStep({ ...state, step: 4 }, 3).input.round).toBe(3);
    expect(enterStep({ ...state, step: 5 }, 2).input.round).toBe(0);
    expect(enterStep(state, -1).step).toBe(0);
    expect(enterStep(state, 99).step).toBe(5);
    expect(enterStep(state, 99).input.round).toBe(0);
    // Every state enterStep produces is shareable.
    for (let from = 0; from < 6; from++)
      for (let to = -1; to < 7; to++)
        expect(
          validateSyncState(enterStep({ ...initialSyncState(), step: from }, to)),
        ).not.toBeNull();
  });

  it('预设可识别，新默认状态不共享嵌套对象', () => {
    expect(presetOf(initialSyncState().input)).toBe('different');
    for (const [name, preset] of Object.entries(SYNC_PRESETS))
      expect(presetOf({ tokens: preset.tokens.slice(), logits: preset.logits })).toBe(name);
    expect(presetOf({ tokens: [1, 1, 0, 2, 3, 3, 4, 0], logits: 'uniform' })).toBeNull();
    const state = initialSyncState();
    state.input.tokens[0] = 7;
    expect(initialSyncState().input.tokens[0]).toBe(0);
    expect(DEFAULT_TOKENS[0]).toBe(0);
  });
});
