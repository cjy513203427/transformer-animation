import { describe, expect, it } from 'vitest';
import {
  initialBackward,
  initialCross,
  initialState,
  moveBackwardStep,
  moveCrossStep,
  moveHeadStep,
  moveStep,
  presetState,
  restoreState,
  serializeState,
  validateState,
} from './experiment';

describe('分享状态与步骤', () => {
  it('往返恢复所有公开实验参数', () => {
    const state = presetState('value');
    state.seed = 919;
    state.view = { ...state.view, query: 0, key: 2, explanations: false, speed: 2 };
    state.input.x[0][0] = -1.5;
    expect(restoreState(serializeState(state))).toEqual({ state, warning: null });
  });
  it.each([
    '#lab=%',
    '#lab=null',
    '#lab=[]',
    '#lab={}',
    '#lab=' + 'x'.repeat(6001),
    '#unknown=123',
  ])('异常链接安全回退：%s', (hash) => {
    const result = restoreState(hash);
    expect(result.state).toEqual(initialState());
    expect(result.warning).toBeTruthy();
  });
  it('拒绝版本、维度、类型及范围错误', () => {
    const cases = [
      { ...initialState(), version: 6 },
      { ...initialState(), heads: undefined },
      { ...initialState(), cross: undefined },
      { ...initialState(), backward: undefined },
      { ...initialState(), cross: { ...initialCross(), step: 5 } },
      { ...initialState(), cross: { ...initialCross(), query: 2 } },
      { ...initialState(), cross: { ...initialCross(), source: 'padded' } },
      { ...initialState(), cross: { ...initialCross(), edit: { side: 'both', row: 0, delta: 1 } } },
      {
        ...initialState(),
        cross: { ...initialCross(), edit: { side: 'source', row: 3, delta: 1 } },
      },
      {
        ...initialState(),
        cross: { ...initialCross(), edit: { side: 'target', row: 2, delta: 1 } },
      },
      {
        ...initialState(),
        cross: { ...initialCross(), edit: { side: 'source', row: 0, delta: 5 } },
      },
      { ...initialState(), heads: { ...initialState().heads, numHeads: 3 } },
      { ...initialState(), heads: { ...initialState().heads, step: 6 } },
      { ...initialState(), heads: { ...initialState().heads, query: 3 } },
      { ...initialState(), heads: { ...initialState().heads, keyDelta: 4.5 } },
      { ...initialState(), view: { ...initialState().view, lesson: 'multi' } },
      { ...initialState(), step: 5 },
      { ...initialState(), seed: 0.2 },
      { ...initialState(), config: { causal: 'true', scaled: true } },
      { ...initialState(), input: { x: [[1, 2]], keyDelta: 0, valueDelta: 0 } },
      { ...initialState(), input: { ...initialState().input, valueDelta: 5 } },
      { ...initialState(), view: { ...initialState().view, query: -1 } },
      { ...initialState(), view: { ...initialState().view, speed: 1.5 } },
      { ...initialState(), view: { ...initialState().view, lesson: 'unknown' } },
      { ...initialState(), view: { ...initialState().view, architectureNode: 'unknown' } },
    ];
    for (const value of cases) expect(validateState(value)).toBeNull();
  });
  it('丢弃不在白名单中的笔记等字段', () => {
    const result = serializeState({ ...initialState(), notes: 'PRIVATE' } as ReturnType<
      typeof initialState
    >);
    expect(result).not.toContain('PRIVATE');
  });
  it('回退再前进精确还原状态；边界不越界', () => {
    const state = presetState('value');
    expect(moveStep(moveStep(state, -1), 1)).toEqual(state);
    expect(moveStep(state, 1).step).toBe(4);
    expect(moveStep(initialState(), -1).step).toBe(0);
  });
  it('预设与重置不共享可变输入', () => {
    const first = initialState();
    first.input.x[0][0] = 4;
    expect(initialState().input.x[0][0]).toBe(1);
    expect(presetState('causal').config.causal).toBe(true);
    expect(presetState('value').input.valueDelta).toBe(2);
  });
  it('旧版分享迁移到数值视图，保留原来的输入与条件', () => {
    const old = {
      ...initialState(),
      version: 1,
      config: { causal: false, scaled: true },
      view: { query: 2, key: 1, explanations: true, speed: 1 },
    };
    const restored = restoreState('#lab=' + encodeURIComponent(JSON.stringify(old)));
    expect(restored.warning).toBeNull();
    expect(restored.state.version).toBe(5);
    expect(restored.state.heads).toEqual(initialState().heads);
    expect(restored.state.view.lesson).toBe('numbers');
    expect(restored.state.view.query).toBe(2);
    expect(restored.state.config.causal).toBe(false);
  });
  it('导读层次和选中架构模块可分享恢复', () => {
    const state = initialState();
    state.view.architectureNode = 'ffn-add';
    expect(restoreState(serializeState(state)).state).toEqual(state);
    state.view.lesson = 'guide';
    state.step = 3;
    expect(restoreState(serializeState(state)).state).toEqual(state);
  });
  it('v2 链接迁移到 v3，多头课程从默认示例开始', () => {
    const v2 = { ...initialState(), version: 2, heads: undefined };
    v2.view = { ...v2.view, lesson: 'guide' };
    v2.step = 2;
    const restored = restoreState('#lab=' + encodeURIComponent(JSON.stringify(v2)));
    expect(restored.warning).toBeNull();
    expect(restored.state.view.lesson).toBe('guide');
    expect(restored.state.step).toBe(2);
    expect(restored.state.heads).toEqual(initialState().heads);
  });
  it('多头课程的步骤、头数、观察位置与已执行的干预可分享恢复', () => {
    const state = initialState();
    state.view.lesson = 'heads';
    state.heads = { step: 5, numHeads: 4, query: 0, keyDelta: -2.5 };
    expect(restoreState(serializeState(state))).toEqual({ state, warning: null });
  });
  it('v3 链接迁移到 v4，交叉注意力课程从默认示例开始；v3 不能指向新层次', () => {
    const { cross: _cross, ...rest } = initialState();
    const v3 = { ...rest, version: 3, heads: { step: 4, numHeads: 4, query: 1, keyDelta: 1 } };
    const restored = restoreState('#lab=' + encodeURIComponent(JSON.stringify(v3)));
    expect(restored.warning).toBeNull();
    expect(restored.state.heads).toEqual(v3.heads);
    expect(restored.state.cross).toEqual(initialCross());
    expect(validateState({ ...v3, view: { ...v3.view, lesson: 'cross' } })).toBeNull();
  });
  it('交叉注意力的步骤、观察位置、源句补齐与已执行的干预可分享恢复', () => {
    const state = initialState();
    state.view.lesson = 'cross';
    state.cross = {
      step: 4,
      query: 1,
      source: 'masked',
      edit: { side: 'source', row: 3, delta: -2.5 },
    };
    expect(restoreState(serializeState(state))).toEqual({ state, warning: null });
    const forward = moveCrossStep(state, 10);
    expect(forward.cross.step).toBe(4);
    expect(forward.step).toBe(state.step);
    expect(moveCrossStep(forward, -10).cross.step).toBe(0);
  });
  it('v4 链接迁移到 v5，反向传播课程从默认示例开始；v4 不能指向新层次', () => {
    const { backward: _backward, ...rest } = initialState();
    const v4 = { ...rest, version: 4, cross: { ...initialCross(), step: 3 } };
    const restored = restoreState('#lab=' + encodeURIComponent(JSON.stringify(v4)));
    expect(restored.warning).toBeNull();
    expect(restored.state.version).toBe(5);
    expect(restored.state.cross.step).toBe(3);
    expect(restored.state.backward).toEqual(initialBackward());
    expect(validateState({ ...v4, view: { ...v4.view, lesson: 'backward' } })).toBeNull();
  });
  it('反向传播的步骤、观察位置、Mask、误差行与学习率可分享恢复，越界值被拒绝', () => {
    const state = initialState();
    state.view.lesson = 'backward';
    state.backward = { step: 5, query: 0, causal: false, errorRow: 2, eta: 1.3 };
    expect(restoreState(serializeState(state))).toEqual({ state, warning: null });
    for (const bad of [
      { step: 6 },
      { query: 3 },
      { causal: 'yes' },
      { errorRow: 3 },
      { errorRow: -2 },
      { eta: 2.5 },
      { eta: -0.1 },
    ])
      expect(validateState({ ...state, backward: { ...state.backward, ...bad } })).toBeNull();
    const forward = moveBackwardStep(state, 10);
    expect(forward.backward.step).toBe(5);
    expect(forward.step).toBe(state.step);
    expect(moveBackwardStep(forward, -10).backward.step).toBe(0);
  });
  it('多头步骤独立于单头步骤，且不越界', () => {
    const state = initialState();
    const forward = moveHeadStep(state, 10);
    expect(forward.heads.step).toBe(5);
    expect(forward.step).toBe(state.step);
    expect(moveHeadStep(forward, -10).heads.step).toBe(0);
  });
});
