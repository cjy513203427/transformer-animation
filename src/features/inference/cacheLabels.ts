import type { Axis, Policy } from '../../math/cacheBudget';
import { T } from '../../i18n';

/** Names shared by the eviction widget and its diagram. */
export const policyName = (policy: Policy) =>
  policy === 'window'
    ? T('只留最近（滑动窗口）')
    : policy === 'sink'
      ? T('开头 4 个 + 最近（StreamingLLM）')
      : T('一半最近 + 一半累计注意力高（H2O）');

/** Names shared by the quantization widget and its diagram. */
export const axisName = (axis: Axis) => (axis === 'token' ? T('按 token 分组') : T('按通道分组'));
