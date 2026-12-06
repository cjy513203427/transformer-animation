import { expect, test, type Page } from '@playwright/test';

/** Reads one metric tile of the current step; labels are exact. */
const metric = (page: Page, label: string) =>
  page
    .locator('.p1-metrics > div')
    .filter({ has: page.getByText(label, { exact: true }) })
    .locator('strong');
const number = async (page: Page, label: string) => Number(await metric(page, label).innerText());
const noOverflow = (page: Page) =>
  page.evaluate(() => document.documentElement.scrollWidth - innerWidth);

test('Scaling Law 六步、预设、换拟合、预测与分享恢复', async ({ page, context }, info) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  await page.goto('/scaling-law');
  await expect(page.locator('h1')).toContainText('Scaling Law');
  await expect(page.locator('.lesson-progress')).toHaveText('1 / 6');

  // Inputs are log₁₀ magnitudes; the default is Gopher, and editing one rebuilds the step.
  await page.getByText('编辑输入向量', { exact: false }).click();
  const logN = page.getByRole('spinbutton', { name: '输入 x0', exact: true });
  await expect(logN).toHaveValue('11.4472');
  const firstTable = page.locator('.lesson-reading table').first(),
    before = await firstTable.textContent();
  await logN.fill('12');
  await expect(firstTable).not.toHaveText(before ?? '');
  await page.getByRole('button', { name: '恢复默认示例', exact: true }).click();
  await expect(firstTable).toHaveText(before ?? '');

  // Seeded random inputs stay on the 0.25 grid inside the sensible window.
  await page.getByRole('button', { name: '按种子生成输入', exact: true }).click();
  const random = [
    Number(await logN.inputValue()),
    Number(await page.getByRole('spinbutton', { name: '输入 x1', exact: true }).inputValue()),
  ];
  expect(random[0]).toBeGreaterThanOrEqual(9);
  expect(random[0]).toBeLessThanOrEqual(12);
  expect(random[1]).toBeGreaterThanOrEqual(10);
  expect(random[1]).toBeLessThanOrEqual(13);
  for (const v of random) expect((v * 4) % 1).toBe(0);

  await page.getByRole('button', { name: 'Chinchilla：70B、1.4T', exact: true }).click();
  await expect(logN).toHaveValue('10.8451');

  for (let i = 0; i < 6; i++) {
    await page.locator('.p1-steps button').nth(i).click();
    await expect(page.locator('.lesson-progress')).toHaveText(`${i + 1} / 6`);
    await expect(page.locator('.diagram-panel svg')).toBeVisible();
    await expect(page.locator('.lesson-reading table').first()).toBeVisible();
    await page.getByText('公式与符号说明', { exact: true }).click();
    await expect(page.getByLabel('本式符号说明')).toBeVisible();
    await expect(page.locator('.katex-error')).toHaveCount(0);
    await page.getByText('公式与符号说明', { exact: true }).click();
    await expect(page.locator('.p1-panel')).not.toContainText('NaN');
    expect(await noOverflow(page)).toBeLessThanOrEqual(1);

    if (i === 2) {
      // 6 × 70B × 1.4T ≈ 5.88 × 10²³ FLOPs (Chinchilla's own budget).
      await expect(metric(page, 'C')).toHaveText('5.88×10²³');
    }
    if (i === 3) {
      // Changing the fit moves the optimum of the same budget.
      const printed = await metric(page, 'N*').innerText();
      await page.getByRole('combobox', { name: '损失拟合', exact: true }).selectOption('2');
      await expect(metric(page, 'N*')).not.toHaveText(printed);
      expect(await number(page, 'D*/N*')).toBeLessThan(25);
      await page.getByRole('combobox', { name: '损失拟合', exact: true }).selectOption('0');
      await expect(metric(page, 'N*')).toHaveText(printed);
    }
    if (i === 4) {
      // Printed two-decimal exponents recommend far more tokens per parameter than the refit.
      const printed = await number(page, 'D*/N*：论文印出值'),
        unrounded = await number(page, 'D*/N*：未舍入值'),
        refit = await number(page, 'D*/N*：复现重拟合');
      expect(printed).toBeGreaterThan(1.4 * unrounded);
      expect(refit).toBeGreaterThan(15);
      expect(refit).toBeLessThan(25);
      expect(await number(page, '最大与最小 N* 之比')).toBeGreaterThan(2);
    }
    if (i === 5) {
      // Printed fit: a = 0.28 / 0.62, so ×10 compute grows N* by 10^a ≈ 2.829.
      expect(await number(page, 'N* 放大倍数')).toBeCloseTo(10 ** (0.28 / 0.62), 3);
      expect(await number(page, '按 Kaplan 指数 N 放大倍数')).toBeCloseTo(10 ** 0.73, 3);
    }
  }

  await expect(page.getByRole('button', { name: '验证预测并执行 →', exact: true })).toBeDisabled();
  await page.getByRole('button', { name: '会改变', exact: true }).click();
  await page.getByRole('button', { name: '验证预测并执行 →', exact: true }).click();
  await expect(page.locator('.exp-experiment [role="status"]')).toContainText('与计算一致');
  expect(await number(page, '按 Kaplan 指数 N 放大倍数')).toBeCloseTo(1000 ** 0.73, 1);

  await page.getByRole('button', { name: '复制实验链接', exact: false }).click();
  const url = await page.evaluate(() => navigator.clipboard.readText());
  const shared = JSON.parse(decodeURIComponent(new URL(url).hash.slice(5)));
  expect(shared).toMatchObject({ topic: 'scaling', step: 5, config: { fit: 0, growth: 1000 } });
  expect(shared.input).toEqual([10.8451, 12.1461]);
  await page.goto(url);
  await expect(page.locator('.lesson-progress')).toHaveText('6 / 6');
  await expect(logN).toHaveValue('10.8451');
  await page.getByText('数值性质核对', { exact: false }).click();
  await expect(page.locator('.p1-checks')).not.toContainText('超出容差');
  await page.getByRole('button', { name: '隐藏说明', exact: true }).click();
  await page.getByRole('button', { name: '查看参考解释', exact: true }).click();
  await expect(page.locator('.recall-answer')).toBeVisible();
  await page.getByText('适用条件与来源', { exact: true }).click();
  await expect(
    page.getByText('来源核对日期：2026-12-06。解释、图形和教学数值由本项目编写。'),
  ).toBeVisible();
  await page.getByText('进一步理解', { exact: true }).click();
  await expect(page.getByRole('link', { name: /^从模型配置逐项数出参数与 FLOPs/ })).toHaveAttribute(
    'href',
    '/model-budget',
  );

  // An input outside log₁₀ 7–14 is refused and the default example comes back.
  const bad = new URL(url);
  bad.hash = '#lab=' + encodeURIComponent(JSON.stringify({ ...shared, input: [20, 12] }));
  await page.goto('about:blank');
  await page.goto(bad.toString());
  await expect(page.getByRole('status').first()).toContainText('分享链接无效');
  await expect(page.locator('.lesson-progress')).toHaveText('1 / 6');

  await page.screenshot({
    path: `test-results/${info.project.name}-scaling.png`,
    fullPage: true,
    scale: 'css',
  });
  expect(errors).toEqual([]);
});

test('导读时间线：按类别筛选、隐藏摘要复述、链接到实验与原始出处', async ({ page }, info) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto('/');
  const section = page.locator('section[aria-labelledby="intro-history"]');
  await expect(section.getByRole('heading', { name: /它是怎么一步步来的/ })).toBeVisible();
  const items = section.locator('.intro-history-list > li');
  await expect(items).toHaveCount(16);
  await expect(section.locator('.intro-history-count')).toHaveText('显示 16 / 16 条');

  // Dates run in order, and every entry names its source with a new-tab link.
  const dates = await items
    .locator('time')
    .evaluateAll((els) => els.map((el) => el.getAttribute('datetime') ?? ''));
  expect(dates).toEqual([...dates].sort());
  for (const link of await section.locator('.intro-history-links a[target="_blank"]').all())
    await expect(link).toHaveAttribute('href', /^https:\/\//);
  await expect(section.locator('.intro-history-links a[target="_blank"]')).toHaveCount(16);

  const filters = section.getByRole('group', { name: '按类别筛选时间线', exact: true });
  const scale = filters.getByRole('button', { name: '规模与算力', exact: true });
  if (info.project.name === 'mobile') await scale.tap();
  else {
    await scale.focus();
    await page.keyboard.press('Enter');
  }
  await expect(scale).toHaveAttribute('aria-pressed', 'true');
  await expect(filters.getByRole('button', { name: '全部', exact: true })).toHaveAttribute(
    'aria-pressed',
    'false',
  );
  await expect(items).toHaveCount(5);
  await expect(section.locator('.intro-history-count')).toHaveText('显示 5 / 16 条');
  await expect(items.locator('.intro-history-kind')).toHaveText(Array(5).fill('规模与算力'));
  const chinchilla = items.filter({ has: page.getByRole('heading', { name: /^Chinchilla/ }) });
  await expect(chinchilla.getByRole('link', { name: /Scaling Law 与算力分配 →$/ })).toHaveAttribute(
    'href',
    '/scaling-law',
  );

  const recall = section.getByRole('button', { name: '隐藏摘要，自己复述', exact: true });
  await recall.click();
  await expect(section.getByRole('button', { name: '显示摘要', exact: true })).toHaveAttribute(
    'aria-pressed',
    'true',
  );
  await expect(section.locator('.intro-history-recall')).toBeVisible();
  await expect(items.locator('p:not(.intro-history-links)')).toHaveCount(0);
  await expect(items.locator('h3')).toHaveCount(5);
  await section.getByRole('button', { name: '显示摘要', exact: true }).click();
  await expect(items.locator('p:not(.intro-history-links)')).toHaveCount(5);

  // o1 has no experiment on this site, so it links only to its source.
  await filters.getByRole('button', { name: '推理模型', exact: true }).click();
  await expect(items).toHaveCount(2);
  const o1 = items.filter({ has: page.getByRole('heading', { name: /^OpenAI o1/ }) });
  await expect(o1.locator('.intro-history-links a')).toHaveCount(1);
  await expect(o1).toContainText('本站没有对应实验');

  await filters.getByRole('button', { name: '全部', exact: true }).click();
  await expect(items).toHaveCount(16);
  expect(await noOverflow(page)).toBeLessThanOrEqual(1);
  await section.screenshot({ path: `test-results/${info.project.name}-history-timeline.png` });
  expect(errors).toEqual([]);
});
