import { test, expect } from '@playwright/test';
import { initialState, serializeState } from '../src/state/experiment';

test('反向传播：六步走完，Softmax 行和为 0，差分核对与学习率', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/attention');
  await page.getByRole('button', { name: '反向传播', exact: true }).click();
  const panel = page.getByRole('region', { name: '反向传播：梯度怎样穿过 Attention', exact: true });
  await expect(panel).toBeVisible();
  const progress = panel.locator('.lesson-progress');
  await expect(progress).toHaveText('1 / 6');
  await expect(page.getByRole('img', { name: /^反向传播示意图/ })).toBeVisible();
  await expect(panel).toContainText('L = 0.7027');

  // dV: the observed t1 is not visible to t0 under the causal mask.
  await page.getByRole('button', { name: '下一步：穿过 O = PV →', exact: true }).click();
  await expect(progress).toHaveText('2 / 6');
  const readers = page.getByRole('table', { name: 'dV 这一行从哪些 Query 收到梯度', exact: true });
  await expect(readers.locator('tr', { hasText: 't0 我' })).toContainText('看不到它');

  // Softmax backward: D two ways, a masked key with dS = 0, the row sums to 0.
  await page.getByRole('button', { name: '下一步：穿过 Softmax →', exact: true }).click();
  await expect(progress).toHaveText('3 / 6');
  const softmax = page.getByRole('table', { name: 'Softmax 反向：这一行的逐项计算', exact: true });
  await expect(softmax.locator('tr', { hasText: 't2 学习' })).toContainText('已屏蔽');
  await expect(softmax.locator('tfoot')).toContainText('D = Σ P·dP = 0.8941');
  await expect(softmax.locator('tfoot')).toContainText('dO · O = 0.8941');
  await page
    .getByRole('group', { name: '选择观察位置', exact: true })
    .getByRole('button', { name: /^t0/ })
    .click();
  await expect(panel).toContainText('t0 只能看自己，权重恒为 1');

  // Check and update: every gradient matches central differences; a large step overshoots.
  await panel.getByRole('button', { name: /核对与更新$/ }).click();
  await expect(progress).toHaveText('6 / 6');
  const check = page.getByRole('table', { name: '解析梯度与中心差分对照', exact: true });
  const cells = await check.locator('tbody td').allTextContents();
  expect(cells).toHaveLength(4);
  for (const cell of cells) expect(Number(cell)).toBeLessThan(1e-6);
  const eta = page.getByLabel('学习率 η');
  await eta.fill('1');
  await expect(panel.locator('.lesson-result')).toContainText('损失反而上升');
  await eta.fill('0.5');
  await expect(panel.locator('.lesson-result')).toContainText('L: 0.7027 → 0.2025');
  await expect(panel.locator('.lesson-result')).toContainText('损失下降了');
  await page.getByRole('button', { name: '不加 Mask', exact: true }).click();
  await expect(panel.locator('.lesson-result')).toContainText('L: 2.2533 →');

  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth > window.innerWidth + 1,
  );
  expect(overflow).toBe(false);
  expect(errors).toEqual([]);
});

test('反向传播干预：只让一行有误差，预测哪些 V 收到梯度', async ({ page }) => {
  await page.goto('/attention');
  await page.getByRole('button', { name: '反向传播', exact: true }).click();
  const card = page.getByRole('region', { name: '反向传播干预实验', exact: true });
  const rows = card.getByRole('group', { name: '误差放在哪一行', exact: true });
  const predictions = card.getByRole('group', { name: '预测哪些 V 会收到梯度', exact: true });
  const feedback = card.getByRole('status');

  // Causal mask, error only in t0: t0 reads only itself, so Q and K get nothing.
  await rows.getByRole('button', { name: 't0 我', exact: true }).click();
  await predictions.getByRole('button', { name: '它能看到的那几个 token', exact: true }).click();
  await card.getByRole('button', { name: '验证预测 →', exact: true }).click();
  await expect(feedback).toContainText('预测正确');
  await expect(feedback).toContainText('dV 非零的行：t0；dK 非零的行：无；dQ 非零的行：无');
  await expect(feedback).toContainText('t0 只能看自己');
  await expect(page.locator('.backward-panel .lesson-progress')).toHaveText('2 / 6');
  await expect(page.locator('.backward-rows')).toHaveText('误差：只有 t0 这一行');

  // Without a mask, an error in t1 reaches every V; dQ stays in row t1.
  await page.getByRole('button', { name: '不加 Mask', exact: true }).click();
  await rows.getByRole('button', { name: 't1 喜欢', exact: true }).click();
  await predictions.getByRole('button', { name: '只有它自己', exact: true }).click();
  await card.getByRole('button', { name: '验证预测 →', exact: true }).click();
  await expect(feedback).toContainText('再对照一次');
  await expect(feedback).toContainText('dV 非零的行：t0、t1、t2');
  await expect(feedback).toContainText('dQ 非零的行：t1');

  await card.getByRole('button', { name: '撤销干预（恢复三行都有误差）', exact: true }).click();
  await expect(page.locator('.backward-rows')).toHaveText('误差：三行都有');
  await expect(feedback).toHaveText('选择预测后点击验证。');
});

test('反向传播的分享链接恢复步骤、Mask、误差行与学习率；v4 链接不能指向新层次', async ({
  page,
}) => {
  const state = initialState();
  state.view = { ...state.view, lesson: 'backward' };
  state.backward = { step: 5, query: 0, causal: false, errorRow: 2, eta: 1.3 };
  await page.goto('/attention' + serializeState(state));
  await expect(page.locator('.backward-panel .lesson-progress')).toHaveText('6 / 6');
  await expect(page.getByRole('button', { name: '不加 Mask', exact: true })).toHaveAttribute(
    'aria-pressed',
    'true',
  );
  await expect(page.getByLabel('学习率 η')).toHaveValue('1.3');
  await expect(page.locator('.backward-rows')).toHaveText('误差：只有 t2 这一行');

  const { backward: _backward, ...rest } = state;
  const legacy = { ...rest, version: 4 };
  await page.goto('/attention#lab=' + encodeURIComponent(JSON.stringify(legacy)));
  await expect(page.getByText('分享链接无效或版本不受支持，已恢复基础示例。')).toBeVisible();
});
