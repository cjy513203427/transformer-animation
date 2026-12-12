import { describe, expect, it } from 'vitest';
import {
  autoplayFlash,
  fitFlashStage,
  flashAutoplayDone,
  initialFlashState,
  moveFlashStep,
  restoreFlashState,
  serializeFlashState,
  validateFlashState,
  type FlashState,
} from './flash';

describe('FlashAttention 可分享状态', () => {
  it('输入、Mask、分块、选中块、种子与阅读步骤完整往返', () => {
    const state = initialFlashState();
    state.step = 5;
    state.seed = 9999;
    state.config = { blockSize: 1, causal: false };
    state.input = { preset: 'mixed', query: 0, keyDelta: -1.75, block: 3, lane: 'tiled', stage: 5 };
    state.view = { explanations: false, speed: 2 };
    expect(restoreFlashState(serializeFlashState(state))).toEqual({ state, warning: null });
    expect(restoreFlashState('')).toEqual({ state: initialFlashState(), warning: null });
  });

  it.each([
    '#flash=%',
    '#flash=null',
    '#flash=[]',
    '#flash={}',
    '#flash=' + 'x'.repeat(2001),
    '#moe=1',
  ])('坏链接恢复默认示例：%s', (hash) => {
    const result = restoreFlashState(hash);
    expect(result.state).toEqual(initialFlashState());
    expect(result.warning).toContain('分享链接无效');
  });

  it('拒绝版本、类型、非有限数、错误刻度与越界配置', () => {
    const state = initialFlashState();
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
      { ...state, config: { ...state.config, blockSize: 0 } },
      { ...state, config: { ...state.config, blockSize: 5 } },
      { ...state, config: { ...state.config, blockSize: 1.5 } },
      { ...state, config: { ...state.config, causal: 'true' } },
      { ...state, input: { ...state.input, preset: 'other' } },
      { ...state, input: { ...state.input, query: 4 } },
      { ...state, input: { ...state.input, query: -1 } },
      { ...state, input: { ...state.input, keyDelta: Infinity } },
      { ...state, input: { ...state.input, keyDelta: NaN } },
      { ...state, input: { ...state.input, keyDelta: 2.25 } },
      { ...state, input: { ...state.input, keyDelta: 0.1 } },
      { ...state, input: { ...state.input, block: 2 } },
      { ...state, input: { ...state.input, block: -1 } },
      { ...state, input: { ...state.input, lane: 'flash' } },
      { ...state, input: { ...state.input, lane: null } },
      { ...state, input: { ...state.input, stage: -1 } },
      { ...state, input: { ...state.input, stage: 4 } },
      { ...state, input: { ...state.input, stage: 1.5 } },
      { ...state, input: { ...state.input, stage: null } },
      { ...state, view: { ...state.view, explanations: 1 } },
      { ...state, view: { ...state.view, speed: 3 } },
    ];
    for (const value of invalid) expect(validateFlashState(value)).toBeNull();
    expect(() => serializeFlashState({ ...state, step: 99 })).toThrow();
  });

  it('块索引随块大小校验，尾块不要求填满', () => {
    const state = initialFlashState();
    expect(
      validateFlashState({
        ...state,
        config: { ...state.config, blockSize: 3 },
        input: { ...state.input, block: 1 },
      }),
    ).not.toBeNull();
    expect(
      validateFlashState({
        ...state,
        config: { ...state.config, blockSize: 4 },
        input: { ...state.input, block: 1 },
      }),
    ).toBeNull();
  });

  it('芯片图阶段随调度与块大小校验；旧链接没有这两项时从头开始', () => {
    const state = initialFlashState();
    const at = (lane: string, stage: number, blockSize: number) =>
      validateFlashState({
        ...state,
        config: { ...state.config, blockSize },
        input: { ...state.input, lane, stage },
      });
    expect(at('naive', 3, 1)).not.toBeNull();
    expect(at('tiled', 5, 1)).not.toBeNull();
    expect(at('tiled', 6, 1)).toBeNull();
    expect(at('tiled', 2, 4)).not.toBeNull();
    expect(at('tiled', 3, 4)).toBeNull();
    const old: Record<string, unknown> = { ...state.input };
    delete old.lane;
    delete old.stage;
    expect(validateFlashState({ ...state, step: 5, input: old })).toEqual({ ...state, step: 5 });
  });

  it('分享字段白名单移除笔记和临时预测', () => {
    const base = initialFlashState();
    const clean = validateFlashState({
      ...base,
      notes: 'PRIVATE',
      config: { ...base.config, private: 'PRIVATE' },
      input: { ...base.input, prediction: 'PRIVATE' },
      view: { ...base.view, answer: 'PRIVATE' },
    });
    expect(clean).toEqual(base);
    expect(JSON.stringify(clean)).not.toContain('PRIVATE');
  });

  it('步进不越界且新默认状态不共享嵌套对象', () => {
    expect(moveFlashStep(initialFlashState(), -1).step).toBe(0);
    expect(moveFlashStep(initialFlashState(), 99).step).toBe(5);
    expect(moveFlashStep({ ...initialFlashState(), step: 4 }, -1).step).toBe(3);
    const state = initialFlashState();
    state.input.keyDelta = 1;
    expect(initialFlashState().input.keyDelta).toBe(0);
  });
});

describe('FlashAttention 自动播放与芯片图阶段', () => {
  it('前五步逐步前进；进入第 6 步先走朴素调度，再走逐行分块，最后停止', () => {
    let state: FlashState | null = { ...initialFlashState(), step: 2 };
    const visited: string[] = [];
    while (state) {
      visited.push(
        state.step === 5 ? `${state.input.lane}:${state.input.stage}` : `step:${state.step}`,
      );
      state = autoplayFlash(state);
    }
    expect(visited).toEqual([
      'step:2',
      'step:3',
      'step:4',
      'naive:0',
      'naive:1',
      'naive:2',
      'naive:3',
      'tiled:0',
      'tiled:1',
      'tiled:2',
      'tiled:3',
    ]);
  });

  it('自动播放进入第 4 步时打开第二块；结束状态可识别', () => {
    const fourth = autoplayFlash({ ...initialFlashState(), step: 2 })!;
    expect(fourth.step).toBe(3);
    expect(fourth.input.block).toBe(1);
    const lone = autoplayFlash({
      ...initialFlashState(),
      step: 2,
      config: { blockSize: 4, causal: true },
    })!;
    expect(lone.input.block).toBe(0);
    const done = initialFlashState();
    done.step = 5;
    done.input = { ...done.input, lane: 'tiled', stage: 3 };
    expect(flashAutoplayDone(done)).toBe(true);
    expect(autoplayFlash(done)).toBeNull();
  });

  it('改块大小后阶段收回到所选调度之内', () => {
    const state = initialFlashState();
    state.config.blockSize = 1;
    state.input = { ...state.input, lane: 'tiled', stage: 5 };
    expect(fitFlashStage({ ...state, config: { ...state.config, blockSize: 4 } }).input.stage).toBe(
      2,
    );
    expect(fitFlashStage(state)).toBe(state);
  });
});
