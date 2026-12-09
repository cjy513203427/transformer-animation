import { describe, expect, it } from 'vitest';
import {
  initialInferenceState,
  moveInferenceStep,
  restoreInferenceState,
  serializeInferenceState,
  validateInferenceState,
} from './inference';

describe('训练与缓存实验的分享状态', () => {
  it('往返恢复全部公开参数', () => {
    const state = initialInferenceState();
    state.step = 5;
    state.view = { explanations: false, speed: 0.5 };
    state.train = { pos: 3, token: 0, applied: true };
    state.decode = { steps: 5 };
    state.cache = { mode: 'slide', pos: 2, token: 4 };
    state.pad = { side: 'left', maskPad: false, positions: 'slot' };
    state.evict = { policy: 'h2o', budget: 10 };
    state.quant = { bits: 4, keyAxis: 'channel' };
    expect(restoreInferenceState(serializeInferenceState(state))).toEqual({
      state,
      warning: null,
    });
  });

  it.each(['#inf=%', '#inf=null', '#inf=[]', '#inf={}', '#inf=' + 'x'.repeat(2001), '#pos=1'])(
    '异常链接安全回退：%s',
    (hash) => {
      const result = restoreInferenceState(hash);
      expect(result.state).toEqual(initialInferenceState());
      expect(result.warning).toBeTruthy();
    },
  );

  it('拒绝越界与类型错误', () => {
    const base = initialInferenceState();
    const cases = [
      { ...base, version: 4 },
      { ...base, step: 9 },
      { ...base, view: { ...base.view, speed: 4 } },
      { ...base, train: { ...base.train, pos: 4 } },
      { ...base, train: { ...base.train, token: 6 } },
      { ...base, train: { ...base.train, applied: 'yes' } },
      { ...base, decode: { steps: 0 } },
      { ...base, decode: { steps: 6 } },
      { ...base, decode: { steps: 2.5 } },
      { ...base, cache: { ...base.cache, mode: 'clear' } },
      { ...base, cache: { ...base.cache, pos: 3 } },
      { ...base, cache: { ...base.cache, token: -1 } },
      { ...base, pad: undefined },
      { ...base, pad: { ...base.pad, side: 'middle' } },
      { ...base, pad: { ...base.pad, maskPad: 1 } },
      { ...base, pad: { ...base.pad, positions: 'random' } },
      { ...base, evict: undefined },
      { ...base, evict: { ...base.evict, policy: 'lru' } },
      { ...base, evict: { ...base.evict, budget: 7 } },
      { ...base, quant: { ...base.quant, bits: 3 } },
      { ...base, quant: { ...base.quant, keyAxis: 'head' } },
    ];
    for (const value of cases) expect(validateInferenceState(value)).toBeNull();
  });

  it('第 1 版链接仍可恢复，补齐场景从原书设定开始', () => {
    const { pad: _pad, evict: _evict, quant: _quant, ...rest } = initialInferenceState();
    const v1 = { ...rest, version: 1, step: 5, decode: { steps: 4 } };
    const restored = restoreInferenceState('#inf=' + encodeURIComponent(JSON.stringify(v1)));
    expect(restored.warning).toBeNull();
    expect(restored.state).toEqual({ ...initialInferenceState(), step: 5, decode: { steps: 4 } });
  });

  it('第 2 版链接仍可恢复，淘汰与量化场景从默认设定开始', () => {
    const { evict: _evict, quant: _quant, ...rest } = initialInferenceState();
    const pad = { side: 'left', maskPad: false, positions: 'slot' } as const;
    const v2 = { ...rest, version: 2, step: 6, pad };
    const restored = restoreInferenceState('#inf=' + encodeURIComponent(JSON.stringify(v2)));
    expect(restored.warning).toBeNull();
    expect(restored.state).toEqual({ ...initialInferenceState(), step: 6, pad });
  });

  it('丢弃白名单之外的字段', () => {
    const link = serializeInferenceState({
      ...initialInferenceState(),
      notes: 'PRIVATE',
    } as ReturnType<typeof initialInferenceState>);
    expect(link).not.toContain('PRIVATE');
  });

  it('步骤移动不越界，默认状态互不共享引用', () => {
    expect(moveInferenceStep(initialInferenceState(), -1).step).toBe(0);
    expect(moveInferenceStep(initialInferenceState(), 99).step).toBe(8);
    const first = initialInferenceState();
    first.decode.steps = 5;
    expect(initialInferenceState().decode.steps).toBe(3);
  });
});
