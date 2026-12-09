import { test, expect } from '@playwright/test';
import { goToExperiment } from './helpers/navigation';
import { initialInferenceState, serializeInferenceState } from '../src/state/inference';

test('训练并行：反事实只改输入，之前的行逐位不变', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/inference-cache');
  await expect(
    page.getByRole('heading', { name: '训练、生成与缓存：哪些结果可以复用' }),
  ).toBeVisible();
  const table = page.getByRole('table', { name: '每个位置的预测与 loss', exact: true });
  await expect(table.locator('tbody tr')).toHaveCount(4);
  await expect(table).toContainText('a b c d');

  await page.getByRole('button', { name: '被改的位置及之后', exact: true }).click();
  await page.getByRole('button', { name: '应用改动并核对 →', exact: true }).click();
  const verdict = page.locator('.exp-experiment .exp-verdict');
  await expect(verdict).toContainText('输出分布逐位不变的行：0、1；发生变化的行：2、3');
  await expect(verdict).toContainText('与计算一致');
  await expect(
    page.getByRole('table', { name: '训练时的因果 Mask：行是输出位置，列是输入', exact: true }),
  ).toContainText('已变');

  // Editing the counterfactual withdraws the applied result until it is checked again.
  await page
    .getByRole('group', { name: '改哪个输入', exact: true })
    .getByRole('button', { name: 'x0' })
    .click();
  await expect(verdict).toHaveCount(0);
  await page.getByRole('button', { name: '应用改动并核对 →', exact: true }).click();
  await expect(verdict).toContainText('发生变化的行：0、1、2、3');
  expect(errors).toEqual([]);
});

test('无缓存基线、Prefill、Decode 与缓存对照', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/inference-cache');
  await page.getByRole('button', { name: '下一步：无缓存基线 →', exact: true }).click();
  const baseline = page.getByRole('table', { name: '不用缓存时每一步的工作', exact: true });
  await expect(baseline.locator('tbody tr')).toHaveCount(4);
  await expect(page.locator('.exp-widget > .exp-verdict')).toContainText('最大差为 0');
  await page.getByRole('slider', { name: '生成步数', exact: true }).fill('5');
  await expect(baseline.locator('tbody tr')).toHaveCount(6);

  await page.getByRole('button', { name: '下一步：Prefill →', exact: true }).click();
  await expect(
    page.getByRole('table', { name: '第 2 层写入缓存的 K、V', exact: true }).locator('tbody tr'),
  ).toHaveCount(3);
  await expect(page.locator('.exp-widget > .exp-verdict')).toContainText('第一个新 token 是 c');

  await page.getByRole('button', { name: '下一步：Decode 一步 →', exact: true }).click();
  await page.getByRole('slider', { name: '看第几次 Decode', exact: true }).fill('1');
  const layer = page.getByRole('table', { name: '第 1 层：新 Query 读缓存', exact: true });
  await expect(layer.locator('tbody tr')).toHaveCount(4);
  await expect(layer.locator('tbody tr').last()).toContainText('本步新算');
  await expect(page.locator('.exp-widget > .exp-verdict')).toContainText(
    '新算 1 组 Q/K/V，从缓存读 3 组 K/V，打分 4 次',
  );

  // In-scene playback advances the Decode step and stops at the last one.
  await page.getByRole('button', { name: '播放逐步 Decode', exact: true }).click();
  await expect(page.locator('.exp-range output')).toHaveText('3', { timeout: 6000 });
  await page.getByRole('button', { name: '暂停逐步 Decode', exact: true }).click();
  const paused = await page.locator('.exp-range output').textContent();
  await page.waitForTimeout(1800);
  await expect(page.locator('.exp-range output')).toHaveText(paused ?? '');

  await page.getByRole('button', { name: '下一步：缓存对照重算 →', exact: true }).click();
  await page.getByRole('slider', { name: 'Decode 步数', exact: true }).fill('3');
  const compare = page.getByRole('table', { name: '缓存与重算的工作量对照', exact: true });
  const total = compare.locator('tr.exp-total');
  // 2 layers: recompute 8 + 10 + 12 projections and 20 + 30 + 42 scores; cache 2 + 2 + 2 and 8 + 10 + 12.
  await expect(total).toContainText('30');
  await expect(total).toContainText('92');
  await expect(page.locator('.exp-widget > .exp-verdict')).toContainText(
    '选出的 token 完全相同，logits 最大差为 0',
  );
  expect(errors).toEqual([]);
});

test('缓存失效：预测后核对，滑动窗口与键盘操作', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/inference-cache');
  await page.getByRole('button', { name: /缓存失效$/ }).click();
  const grid = page.getByRole('table', { name: '改动前缀后的缓存有效性', exact: true });
  await expect(grid).toContainText('?');
  await expect(grid).not.toContainText('失效');

  await page.getByRole('button', { name: '被改的位置及之后', exact: true }).click();
  await page.getByRole('button', { name: '重算并核对 →', exact: true }).click();
  const verdict = page.locator('.exp-widget > .exp-verdict');
  await expect(verdict).toContainText('第 1 层失效的位置：1；第 2 层失效的位置：1、2、3、4、5');
  await expect(verdict).toContainText('与计算一致');
  await expect(grid).toContainText('失效');

  // Any edit hides the old answer again.
  await page
    .getByRole('group', { name: '改哪个位置', exact: true })
    .getByRole('button', { name: 'pos 2' })
    .click();
  await expect(grid).toContainText('?');
  await page.getByRole('button', { name: '重算并核对 →', exact: true }).focus();
  await page.keyboard.press('Enter');
  await expect(verdict).toContainText('第 1 层失效的位置：2；第 2 层失效的位置：2、3、4、5');

  await page.getByRole('button', { name: '滑动窗口', exact: true }).click();
  await page.getByRole('button', { name: '重算并核对 →', exact: true }).click();
  const slide = page.getByRole('table', { name: '滑动窗口后的缓存有效性', exact: true });
  await expect(slide).toContainText('丢弃');
  await expect(verdict).toContainText('第 1 层失效的位置：1、2、3、4、5');
  expect(await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth)).toBe(
    false,
  );
  expect(errors).toEqual([]);
});

test('分享链接恢复、坏链接回退与目录导航', async ({ page }) => {
  const state = initialInferenceState();
  state.step = 3;
  state.decode = { steps: 4 };
  state.view = { explanations: false, speed: 2 };
  await page.goto('/inference-cache' + serializeInferenceState(state));
  await expect(page.locator('.inf-panel .lesson-progress')).toHaveText('4 / 9');
  await expect(page.locator('.exp-range output')).toHaveText('4');
  await expect(page.getByText('先自己说一遍')).toBeVisible();
  await expect(page.getByRole('button', { name: '显示说明', exact: true })).toBeVisible();

  await page.goto('/inference-cache#inf=%7Bbroken');
  await expect(page.getByRole('status').first()).toContainText('分享链接无效');
  await expect(page.locator('.inf-panel .lesson-progress')).toHaveText('1 / 9');

  await goToExperiment(page, '位置编码');
  await expect(page).toHaveURL(/\/position$/);
  await goToExperiment(page, '训练、生成与缓存');
  await expect(page).toHaveURL(/\/inference-cache$/);
});

test('Padding 与批量：补齐方向、屏蔽与位置编号，预测后核对并可分享', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/inference-cache');
  await page.getByRole('button', { name: /Padding 与批量$/ }).click();
  await expect(page.locator('.inf-panel .lesson-progress')).toHaveText('7 / 9');
  const check = page.getByRole('button', { name: '批量计算并核对 →', exact: true });
  const verdict = page.locator('.exp-widget > .exp-verdict');

  // Default (Chinese original §16.5): right padding, PAD masked, positions from real tokens.
  await page.getByRole('button', { name: '和单独计算完全一样', exact: true }).click();
  await check.click();
  await expect(verdict).toContainText('序列 B 的真实 token 与单独计算的最大差为 0');
  await expect(verdict).toContainText('与计算一致');
  const reads = page.getByRole('table', { name: '下一个词从哪一格读', exact: true });
  await expect(reads.locator('tr', { hasText: 'logits[:, -1]（格 2）' })).toContainText('PAD');
  await expect(reads.locator('tr', { hasText: 'logits[:, -1]（格 2）' })).toHaveClass(
    /exp-changed/,
  );
  await expect(reads.locator('tr', { hasText: '最后一个真实 token（格 1）' })).not.toHaveClass(
    /exp-changed/,
  );

  // Left padding without the padding mask: the causal mask no longer hides PAD.
  await page
    .getByRole('group', { name: '补齐方向', exact: true })
    .getByRole('button', { name: '左侧（批量生成常用）', exact: true })
    .click();
  await page
    .getByRole('group', { name: '屏蔽 PAD', exact: true })
    .getByRole('button', { name: '不屏蔽', exact: true })
    .click();
  await expect(verdict).toHaveCount(0);
  await page.getByRole('button', { name: '会和单独计算不同', exact: true }).click();
  await check.click();
  await expect(verdict).toContainText('PAD 在左边，因果 Mask 挡不住它');
  await expect(verdict).toContainText('与计算一致');
  const slots = page.getByRole('table', { name: '序列 B：批量与单独计算逐格对照', exact: true });
  await expect(slots.locator('tr.exp-changed')).toHaveCount(2);

  // Masked again but positions by slot index: the real tokens shift by one position.
  await page
    .getByRole('group', { name: '屏蔽 PAD', exact: true })
    .getByRole('button', { name: '屏蔽', exact: true })
    .click();
  await page
    .getByRole('group', { name: '位置编号', exact: true })
    .getByRole('button', { name: '按格子序号', exact: true })
    .click();
  await check.click();
  await expect(verdict).toContainText('位置按格子序号计，真实 token 的位置整体后移了 1 格。');
  await page
    .getByRole('group', { name: '位置编号', exact: true })
    .getByRole('button', { name: '从真实 token 起算', exact: true })
    .click();
  await check.click();
  await expect(verdict).toContainText('最大差为 0');
  await expect(page.getByText(/^格 0 是 PAD，屏蔽后它没有任何能读的 Key/)).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth)).toBe(
    false,
  );

  // The padding settings travel with the share link.
  const state = initialInferenceState();
  state.step = 6;
  state.pad = { side: 'left', maskPad: false, positions: 'slot' };
  await page.goto('/inference-cache' + serializeInferenceState(state));
  await expect(page.locator('.inf-panel .lesson-progress')).toHaveText('7 / 9');
  await expect(
    page
      .getByRole('group', { name: '屏蔽 PAD', exact: true })
      .getByRole('button', { name: '不屏蔽', exact: true }),
  ).toHaveAttribute('aria-pressed', 'true');
  await expect(
    page
      .getByRole('group', { name: '位置编号', exact: true })
      .getByRole('button', { name: '按格子序号', exact: true }),
  ).toHaveAttribute('aria-pressed', 'true');
  expect(errors).toEqual([]);
});

test('缓存淘汰与量化：预测后核对，参数随链接恢复', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/inference-cache');
  await page.getByRole('button', { name: /缓存淘汰$/ }).click();
  await expect(page.locator('.inf-panel .lesson-progress')).toHaveText('8 / 9');
  const table = page.getByRole('table', { name: '三种留法的对照', exact: true });
  await expect(table.locator('tbody tr').first().locator('td').nth(1)).toHaveText('?');
  await page
    .getByRole('group', { name: '预算 8 个时，三种留法里哪种让输出偏离最小？' })
    .getByRole('button', { name: '开头 4 个 + 最近（StreamingLLM）', exact: true })
    .click();
  await page.getByRole('button', { name: '计算三种留法 →', exact: true }).click();
  const verdict = page.locator('.exp-widget > .exp-verdict');
  await expect(verdict).toContainText('与计算一致');
  const coverage = (await table.locator('tbody tr td:nth-of-type(2)').allTextContents()).map(
    (text) => Number(text.replace('%', '')),
  );
  // Only the recent window drops position 0, so it keeps the least attention.
  expect(coverage[0]).toBeLessThan(coverage[1]);
  expect(coverage[0]).toBeLessThan(coverage[2]);
  await page
    .getByRole('group', { name: '缓存预算 B', exact: true })
    .getByRole('button', { name: '10 个', exact: true })
    .click();
  await expect(table.locator('tbody tr').first().locator('td').nth(1)).toHaveText('?');
  await expect(
    page.getByRole('table', { name: '新 Query（位置 15）读缓存：完整缓存与淘汰后的权重' }),
  ).toContainText('丢弃');

  await page.getByRole('button', { name: '下一步：缓存量化 →', exact: true }).click();
  await expect(page.locator('.inf-panel .lesson-progress')).toHaveText('9 / 9');
  await page
    .getByRole('group', { name: '2 bit 时，K 按 token 分组和按通道分组，哪种误差更小？' })
    .getByRole('button', { name: '按通道分组', exact: true })
    .click();
  await page.getByRole('button', { name: '量化并核对 →', exact: true }).click();
  await expect(verdict).toContainText('与计算一致');
  const errorsByAxis = await page
    .getByRole('table', { name: 'K 的两种分组对照', exact: true })
    .locator('tbody tr td:nth-of-type(1)')
    .allTextContents();
  expect(Number(errorsByAxis[1])).toBeLessThan(Number(errorsByAxis[0]));
  expect(await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth)).toBe(
    false,
  );

  const state = initialInferenceState();
  state.step = 8;
  state.quant = { bits: 4, keyAxis: 'channel' };
  state.evict = { policy: 'h2o', budget: 6 };
  await page.goto('/inference-cache' + serializeInferenceState(state));
  await expect(page.locator('.inf-panel .lesson-progress')).toHaveText('9 / 9');
  await expect(
    page
      .getByRole('group', { name: '每个数的位数 b', exact: true })
      .getByRole('button', { name: '4 bit', exact: true }),
  ).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByText('按通道分组（每行一组）还原后的 K').first()).toBeVisible();
  expect(errors).toEqual([]);
});
