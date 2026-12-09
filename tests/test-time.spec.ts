import { expect, test, type Page } from '@playwright/test';

/** Reads one metric tile of the current step; labels are exact. */
const metric = (page: Page, label: string) =>
  page
    .locator('.p1-metrics > div')
    .filter({ has: page.getByText(label, { exact: true }) })
    .locator('strong');
const number = async (page: Page, label: string) => Number(await metric(page, label).innerText());
const step = (page: Page, i: number) => page.locator('.p1-steps button').nth(i).click();

test('测试时计算：六步、预设对照、核对器上限、预测与分享恢复', async ({ page, context }, info) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  await page.goto('/test-time-compute');
  await expect(page.locator('h1')).toContainText('测试时计算');
  await expect(page.locator('.lesson-progress')).toHaveText('1 / 6');
  expect(await number(page, '单次正确率 p')).toBeCloseTo(0.4, 6);
  await expect(metric(page, '最常见的错误答案')).toHaveText('错误答案 A');

  for (let i = 0; i < 6; i++) {
    await step(page, i);
    await expect(page.locator('.lesson-progress')).toHaveText(`${i + 1} / 6`);
    await expect(page.locator('.diagram-panel svg, .diagram-panel figure').first()).toBeVisible();
    await expect(page.locator('.lesson-reading table').first()).toBeVisible();
    await page.getByText('公式与符号说明', { exact: true }).click();
    await expect(page.locator('.katex-error')).toHaveCount(0);
    await page.getByText('公式与符号说明', { exact: true }).click();
    await expect(page.locator('.p1-panel')).not.toContainText('NaN');
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth - innerWidth),
    ).toBeLessThanOrEqual(1);
  }

  // Majority vote at N = 5 for [0.4, 0.25, 0.1, 0.25] (exact multinomial sum).
  await step(page, 2);
  expect(await number(page, '多数投票正确率')).toBeCloseTo(0.5898, 3);
  expect(await number(page, 'pass@N')).toBeCloseTo(0.9222, 3);

  // Same p, wrong answers concentrated on A: voting gets worse as N grows.
  await page.getByRole('button', { name: 'p = 0.4，错误全部集中', exact: true }).click();
  await step(page, 3);
  await expect(metric(page, '正确答案是最常见的答案')).toHaveText('否');
  expect(await number(page, '当前分布 N = 25')).toBeLessThan(0.2);
  expect(await number(page, '错误零散 N = 25')).toBeGreaterThan(0.99);
  await page.getByRole('button', { name: '正确答案最常见', exact: true }).click();
  await step(page, 3);
  await expect(metric(page, '正确答案是最常见的答案')).toHaveText('是');

  // The checker's precision caps best-of-N: 0.36 / 0.42.
  await step(page, 4);
  expect(await number(page, 'N 很大时的上限 pa/q')).toBeCloseTo(0.8571, 3);
  expect(await number(page, '当前核对器')).toBeCloseTo(0.8054, 3);

  // Majority voting never reads the checker: changing its detection rate leaves it unchanged.
  await step(page, 5);
  await expect(page.locator('.lesson-reading table').first()).toContainText('N = 25');
  await page.getByRole('button', { name: '容差内不变', exact: true }).click();
  await page.getByRole('button', { name: '验证预测并执行 →', exact: true }).click();
  await expect(page.locator('.exp-experiment [role="status"]')).toContainText('与计算一致');
  await page.getByRole('button', { name: '复制实验链接', exact: false }).click();
  const url = await page.evaluate(() => navigator.clipboard.readText());
  const shared = JSON.parse(decodeURIComponent(new URL(url).hash.slice(5)));
  expect(shared.topic).toBe('test-time');
  expect(shared.step).toBe(5);
  expect(shared.config.tpr).toBe(0.6);
  await page.goto(url);
  await expect(page.locator('.lesson-progress')).toHaveText('6 / 6');
  await step(page, 4);
  expect(await number(page, '检出率 a')).toBeCloseTo(0.6, 6);

  await page.getByText('适用条件与来源', { exact: true }).click();
  await expect(page.getByText('来源核对日期：2026-12-08', { exact: false })).toBeVisible();
  await page.screenshot({
    path: `test-results/${info.project.name}-test-time.png`,
    fullPage: true,
  });
  expect(errors).toEqual([]);
});
