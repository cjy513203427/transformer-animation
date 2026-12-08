import { test, expect } from '@playwright/test';
import { initialState, serializeState } from '../src/state/experiment';

test('交叉注意力：两路输入、非方阵 S、PAD 屏蔽与自注意力对照', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/attention');
  await page.getByRole('button', { name: '交叉注意力', exact: true }).click();
  const panel = page.getByRole('region', {
    name: '交叉注意力：Q 来自解码器，K、V 来自编码器',
    exact: true,
  });
  await expect(panel).toBeVisible();
  const progress = panel.locator('.lesson-progress');
  await expect(progress).toHaveText('1 / 5');
  await expect(page.getByRole('group', { name: /^交叉注意力示意图/ })).toBeVisible();

  // Scores: 2 target rows × 3 source columns, not a square matrix.
  await page.getByRole('button', { name: '下一步：打分 →', exact: true }).click();
  await expect(progress).toHaveText('2 / 5');
  await expect(panel).toContainText('S 有 2 行（目标位置）、3 列（源句 token），不是方阵');

  // Masking: no causal mask; a masked PAD column gets weight 0, an unmasked one does not.
  const source = page.getByRole('group', { name: '源句', exact: true });
  await source.getByRole('button', { name: '补 1 个 PAD，屏蔽', exact: true }).click();
  await page.getByRole('button', { name: '下一步：屏蔽与归一化 →', exact: true }).click();
  await expect(progress).toHaveText('3 / 5');
  const visibility = panel.locator('.cross-visibility');
  await expect(visibility).toContainText('× PAD，已屏蔽');
  await expect(visibility.locator('.allowed')).toHaveCount(3);
  await expect(panel).toContainText('结果和不补齐时完全一样');
  await source.getByRole('button', { name: '补 1 个 PAD，不屏蔽', exact: true }).click();
  await expect(visibility).toContainText('! PAD，没屏蔽');
  await expect(panel).toContainText(/它分走了 \d+\.\d% 的权重/);

  // Comparison with bidirectional self-attention on the same W.
  await source.getByRole('button', { name: '3 个 token', exact: true }).click();
  await page.getByRole('button', { name: /与自注意力对照$/ }).click();
  await expect(progress).toHaveText('5 / 5');
  await expect(panel.locator('.mh-check')).toContainText('逐位相同');
  expect(await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth)).toBe(
    false,
  );
  expect(errors).toEqual([]);
});

test('交叉注意力干预：改源句影响每个目标位置，改目标只影响一行', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/attention');
  await page.getByRole('button', { name: '交叉注意力', exact: true }).click();
  const card = page.getByRole('region', { name: '交叉注意力干预实验', exact: true });
  const feedback = card.locator('.prediction-feedback');
  const predictions = card.getByRole('group', { name: '预测哪些输出会变化', exact: true });
  const verify = card.getByRole('button', { name: '验证预测 →', exact: true });

  await card.getByRole('slider').fill('1.5');
  await predictions.getByRole('button', { name: 'O 的每一行都会变', exact: true }).click();
  await verify.click();
  await expect(feedback).toContainText('预测正确');
  await expect(feedback).toContainText('S 里变了的格子在第 Hello 列、第 t0、t1 行');
  await expect(feedback).toContainText('O 变化的行：t0、t1');
  await expect(page.locator('.cross-panel .lesson-progress')).toHaveText('4 / 5');

  await card
    .getByRole('group', { name: '改哪一边', exact: true })
    .getByRole('button', { name: '目标（解码器状态的一行）', exact: true })
    .click();
  await card
    .getByRole('group', { name: '改哪一行', exact: true })
    .getByRole('button', { name: '好', exact: true })
    .click();
  // Editing the draft withdraws the old verdict until it is verified again.
  await expect(feedback).not.toContainText('预测正确');
  await predictions.getByRole('button', { name: 'O 的每一行都会变', exact: true }).click();
  await verify.click();
  await expect(feedback).toContainText('再对照一次');
  await expect(feedback).toContainText('P 变化的行：t1；O 变化的行：t1');

  const undo = card.getByRole('button', { name: '撤销干预（恢复 Δ = 0）', exact: true });
  await undo.click();
  await expect(undo).toHaveCount(0);
  await expect(feedback).toContainText('选择预测后点击验证');
  expect(errors).toEqual([]);
});

test('交叉注意力：分享链接恢复层次、步骤、源句模式与干预', async ({ page }) => {
  const state = initialState();
  state.view = { ...state.view, lesson: 'cross' };
  state.cross = {
    step: 2,
    query: 1,
    source: 'masked',
    edit: { side: 'source', row: 3, delta: 2 },
  };
  await page.goto('/attention' + serializeState(state));
  const panel = page.locator('.cross-panel');
  await expect(panel.locator('.lesson-progress')).toHaveText('3 / 5');
  await expect(
    page
      .getByRole('group', { name: '源句', exact: true })
      .getByRole('button', { name: '补 1 个 PAD，屏蔽', exact: true }),
  ).toHaveAttribute('aria-pressed', 'true');
  await expect(
    page
      .getByRole('group', { name: '选择观察的目标位置', exact: true })
      .getByRole('button', { pressed: true }),
  ).toContainText('t1');
  // The masked PAD row was edited: nothing downstream may change.
  const card = page.getByRole('region', { name: '交叉注意力干预实验', exact: true });
  await expect(card.getByRole('slider')).toHaveValue('2');
  await expect(
    card.getByRole('button', { name: '撤销干预（恢复 Δ = 0）', exact: true }),
  ).toBeVisible();

  // A v3 link cannot point at the cross-attention level.
  const legacy: Record<string, unknown> = { ...state, version: 3 };
  delete legacy.cross;
  await page.goto('/attention#lab=' + encodeURIComponent(JSON.stringify(legacy)));
  await expect(page.getByText('分享链接无效或版本不受支持，已恢复基础示例。')).toBeVisible();
});
