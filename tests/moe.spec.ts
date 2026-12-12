import { test, expect } from '@playwright/test';
import { goToExperiment } from './helpers/navigation';
import { initialMoEState, serializeMoEState } from '../src/state/moe';

test('路由、Top-K、专家干预与按 token 合并形成完整计算链', async ({ page }, testInfo) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/moe');
  await expect(
    page.getByRole('heading', { name: 'MoE：一个 token 怎样经过多个专家' }),
  ).toBeVisible();
  const router = page.getByRole('table', { name: 'Router 打分与概率' });
  const before = (await router.textContent()) ?? '';
  await page.getByRole('slider', { name: '输入 x0 偏移' }).focus();
  await page.keyboard.press('ArrowRight');
  await expect(router).not.toHaveText(before);
  await page.getByRole('button', { name: '恢复默认示例', exact: true }).click();
  await expect(router).toHaveText(before);

  await page.getByRole('button', { name: '下一步：Top-K 门控 →', exact: true }).click();
  await page.getByRole('button', { name: 'Top-1', exact: true }).click();
  const gates = page.getByRole('table', { name: 'Top-K 与归一化门控' });
  await expect(gates.locator('tbody tr td:last-child')).toHaveText(['1', '0', '0', '0']);
  await page.getByRole('button', { name: 'Top-2', exact: true }).click();
  await page.getByRole('button', { name: '下一步：专家计算 →', exact: true }).click();
  await expect(page.getByText('当前 E0 输出倍率为 1', { exact: false })).toBeVisible();
  await expect(page.getByRole('button', { name: '验证预测并执行 →' })).toBeDisabled();
  await page.getByRole('button', { name: '路由不变', exact: true }).click();
  await page.getByRole('button', { name: '验证预测并执行 →' }).click();
  await expect(page.locator('.exp-experiment [role="status"]')).toContainText('门控最大差 = 0');
  await expect(page.locator('.exp-experiment [role="status"]')).toContainText('与计算一致');
  await expect(page.locator('.exp-experiment [role="status"]')).not.toContainText(
    '输出最大差 = 0。',
  );
  await expect(page.getByText('当前 E0 输出倍率为 2', { exact: false })).toBeVisible();
  await page.getByRole('button', { name: '下一步：加权合并 →', exact: true }).click();
  await expect(
    page.getByRole('table', { name: '按原 token 顺序返回的 Y', exact: true }).locator('tbody tr'),
  ).toHaveCount(4);
  await expect(page.locator('.lesson-reading .exp-verdict.ok')).toContainText('容差 1e-12');
  await page.getByRole('button', { name: '隐藏说明', exact: true }).click();
  await expect(page.getByText('先自己说一遍')).toBeVisible();
  await expect(page.locator('.lesson-explanation')).toHaveCount(0);
  await page.getByText('公式与符号说明', { exact: true }).click();
  await expect(page.locator('.lesson-formula .katex-error')).toHaveCount(0);
  await page.screenshot({
    path: 'test-results/' + testInfo.project.name + '-moe-combine.png',
    fullPage: true,
    scale: 'css',
  });
  expect(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)).toBe(false);
  expect(errors).toEqual([]);
});

test('集中负载、参数账本、跨设备传输及单设备对照', async ({ page }, testInfo) => {
  await page.goto('/moe');
  await page.getByRole('button', { name: /^(5\s*)?负载与参数$/ }).click();
  const load = page.getByRole('list', { name: '四个专家的 token 分配负载' });
  await expect(load.locator('strong')).toHaveText(['2 次', '2 次', '2 次', '2 次']);
  const costs = page.getByRole('table', { name: 'Top-1 与 Top-2 参数和计算对照' });
  await expect(costs.locator('tbody tr').nth(0).locator('td')).toHaveText(['56', '56']);
  await expect(costs.locator('tbody tr').nth(1).locator('td')).toHaveText(['20', '32']);
  await page.getByRole('button', { name: '集中输入', exact: true }).click();
  await expect(load.locator('strong')).toHaveText(['4 次', '4 次', '0 次', '0 次']);
  await page.getByRole('button', { name: 'Top-1', exact: true }).click();
  await expect(load.locator('strong')).toHaveText(['4 次', '0 次', '0 次', '0 次']);
  await page.getByRole('button', { name: 'Top-2', exact: true }).click();
  await page.getByRole('button', { name: '下一步：专家并行 →', exact: true }).click();
  const traffic = page.getByLabel('跨设备通信账本', { exact: true });
  await expect(traffic).toContainText('64 B');
  await page.getByRole('button', { name: '单设备', exact: true }).click();
  await expect(traffic.locator('strong')).toHaveText(['0 份', '0 B', '0 B', '0 B']);
  await expect(page.locator('.lesson-reading .exp-verdict.ok')).toContainText('最大差 0');
  await page.getByRole('button', { name: '双设备专家并行', exact: true }).click();
  await expect(
    page.getByRole('table', { name: '专家分发与返回记录' }).locator('tbody tr'),
  ).toHaveCount(8);
  await page.getByRole('button', { name: 't3', exact: true }).focus();
  await page.keyboard.press('Enter');
  await expect(page.getByRole('button', { name: 't3', exact: true })).toHaveAttribute(
    'aria-pressed',
    'true',
  );
  await page.getByText('适用条件与来源', { exact: true }).click();
  await expect(page.getByText('来源核对日期：2026-11-07。图形与说明为本项目编写。')).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)).toBe(false);
  await page.screenshot({
    path: 'test-results/' + testInfo.project.name + '-moe-parallel.png',
    fullPage: true,
    scale: 'css',
  });
});

test('分享恢复、坏链接、回退、播放暂停与改输入暂停', async ({ page, context }) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  const state = initialMoEState();
  state.step = 2;
  state.input.token = 2;
  state.input.delta = -0.5;
  state.seed = 53;
  state.view = { explanations: false, speed: 2 };
  await page.goto('/moe' + serializeMoEState(state));
  await expect(page.locator('.lesson-progress')).toHaveText('3 / 6');
  await expect(page.getByRole('spinbutton', { name: '权重种子' })).toHaveValue('53');
  await expect(page.getByRole('slider', { name: '输入 x0 偏移' })).toHaveValue('-0.5');
  await expect(page.getByText('先自己说一遍')).toBeVisible();
  await page.getByRole('button', { name: '复制实验链接', exact: true }).click();
  const url = await page.evaluate(() => navigator.clipboard.readText());
  expect(url).toContain('#moe=');
  await page.goto(url);
  await expect(page.locator('.lesson-progress')).toHaveText('3 / 6');
  await page.getByRole('button', { name: '← 上一步', exact: true }).click();
  await expect(page.locator('.lesson-progress')).toHaveText('2 / 6');
  await page.getByRole('button', { name: '从头看', exact: true }).click();
  await page.clock.install();
  await page.getByRole('button', { name: '播放自动逐步', exact: true }).click();
  await page.clock.fastForward(4100);
  await expect(page.locator('.lesson-progress')).toHaveText('2 / 6');
  await page.getByRole('button', { name: '暂停自动逐步', exact: true }).click();
  await page.clock.fastForward(5000);
  await expect(page.locator('.lesson-progress')).toHaveText('2 / 6');
  await page.getByRole('button', { name: '播放自动逐步', exact: true }).click();
  await page.getByRole('button', { name: '集中输入', exact: true }).click();
  await expect(page.getByRole('button', { name: '播放自动逐步', exact: true })).toBeVisible();
  await page.clock.fastForward(5000);
  await expect(page.locator('.lesson-progress')).toHaveText('2 / 6');
  await page.getByRole('button', { name: '恢复默认示例', exact: true }).click();
  await expect(page.locator('.lesson-progress')).toHaveText('1 / 6');
  await page.goto('/moe#moe=%7Bbroken');
  await expect(page.getByRole('status').first()).toContainText('分享链接无效');
  await expect(page.locator('.lesson-progress')).toHaveText('1 / 6');
  await goToExperiment(page, 'KV 架构对照');
  await expect(page).toHaveURL(/\/kv-architectures$/);
  await goToExperiment(page, 'MoE 与专家并行');
  await expect(page).toHaveURL(/\/moe$/);
});

test('预测控件暂停播放，恢复预设与外部链接不会残留旧核对结果', async ({ page }) => {
  const state = initialMoEState();
  state.step = 2;
  state.view.speed = 2;
  await page.goto('/moe' + serializeMoEState(state));
  await page.clock.install();
  await page.getByRole('button', { name: '播放自动逐步', exact: true }).click();
  await page.getByRole('button', { name: '路由不变', exact: true }).click();
  await expect(page.getByRole('button', { name: '播放自动逐步', exact: true })).toBeVisible();
  await page.clock.fastForward(5000);
  await expect(page.locator('.lesson-progress')).toHaveText('3 / 6');
  await page.getByRole('button', { name: '播放自动逐步', exact: true }).click();
  await page.getByRole('slider', { name: 'E0 待执行输出倍率' }).focus();
  await page.keyboard.press('ArrowLeft');
  await expect(page.getByRole('button', { name: '播放自动逐步', exact: true })).toBeVisible();
  await expect(page.getByText('当前 E0 输出倍率为 1', { exact: false })).toBeVisible();
  await page.getByRole('button', { name: '验证预测并执行 →' }).click();
  await expect(page.locator('.exp-experiment [role="status"]')).toContainText('与计算一致');
  await page.getByRole('button', { name: '分散输入', exact: true }).click();
  await expect(page.locator('.exp-experiment [role="status"]')).toHaveCount(0);
  await expect(page.getByRole('button', { name: '验证预测并执行 →' })).toBeDisabled();
  await expect(page.getByRole('slider', { name: 'E0 待执行输出倍率' })).toHaveValue('2');
  await page.getByRole('button', { name: '路由不变', exact: true }).click();
  await page.getByRole('button', { name: '验证预测并执行 →' }).click();
  state.input.expertScale = 0;
  await page.evaluate((hash) => {
    location.hash = hash;
  }, serializeMoEState(state));
  await expect(page.getByText('当前 E0 输出倍率为 0', { exact: false })).toBeVisible();
  await expect(page.locator('.exp-experiment [role="status"]')).toHaveCount(0);
  await expect(page.getByRole('button', { name: '验证预测并执行 →' })).toBeDisabled();
});

test('第 6 步专家并行图逐阶段核对数据流、字节与按 token 合并', async ({ page }, testInfo) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const state = initialMoEState();
  state.step = 5;
  await page.goto('/moe' + serializeMoEState(state));
  await expect(page.locator('.lesson-progress')).toHaveText('6 / 6');
  const chip = page.locator('.moe-chip');
  const counter = chip.locator('.circuit-counter');
  const status = chip.locator('.circuit-status');
  const trace = chip.locator('.moe-chip-trace');
  const rows = page.getByRole('table', { name: '专家并行图计数' }).locator('tbody tr');
  const next = page.getByRole('button', { name: '下一阶段 ▶', exact: true });
  await expect(counter).toHaveText('阶段 0 / 4 · 路由结果');
  await expect(status).toContainText('要执行的 8 个分支里，4 个要跨设备。');
  await expect(trace).toHaveText('追踪 t0：E0（g = 0.688，设备 0）、E1（g = 0.312，设备 0）。');
  await expect(rows.nth(3).locator('td')).toHaveText(['0 B', '0 B']);

  await next.click();
  await expect(counter).toHaveText('阶段 1 / 4 · 分发 Dispatch');
  await expect(status).toContainText('4 份跨设备，每份 8 B，共 32 B；4 份在本地交接，不经链路。');
  await expect(rows.nth(0).locator('td')).toHaveText(['2 份 · 16 B', '0 份 · 0 B']);
  await expect(rows.nth(1).locator('td')).toHaveText(['2 份 · 16 B', '0 份 · 0 B']);
  await expect(rows.nth(2).locator('td')).toHaveText(['4 份 · 0 B', '0 份 · 0 B']);
  await expect(rows.nth(3).locator('td')).toHaveText(['32 B', '0 B']);
  await next.click();
  await expect(counter).toHaveText('阶段 2 / 4 · 专家计算');
  await expect(status).toContainText('两台设备同时计算，链路上没有数据。');
  await next.click();
  await expect(counter).toHaveText('阶段 3 / 4 · 返回 Return');
  await expect(rows.nth(0).locator('td')).toHaveText(['2 份 · 16 B', '2 份 · 16 B']);
  await expect(rows.nth(3).locator('td')).toHaveText(['32 B', '32 B']);
  await next.click();
  await expect(counter).toHaveText('阶段 4 / 4 · 合并 Combine');
  await expect(next).toBeDisabled();
  // The diagram's link total is the same number as the step's traffic ledger.
  await expect(status).toContainText('链路合计：Dispatch 32 B + Return 32 B = 64 B。');
  await expect(page.getByLabel('跨设备通信账本', { exact: true })).toContainText('64 B');
  await expect(trace).toHaveText('追踪 t0：y0 = 0.688·E0(x0) + 0.312·E1(x0) = [0.991, 0.605]。');
  await page.screenshot({
    path: 'test-results/' + testInfo.project.name + '-moe-chip.png',
    fullPage: true,
    scale: 'css',
  });

  await page.getByRole('button', { name: '◀ 上一阶段', exact: true }).click();
  await expect(counter).toHaveText('阶段 3 / 4 · 返回 Return');
  await page.getByRole('button', { name: '⟲ 本步从头', exact: true }).click();
  await expect(counter).toHaveText('阶段 0 / 4 · 路由结果');
  await expect(page.getByRole('button', { name: '◀ 上一阶段', exact: true })).toBeDisabled();

  await page.getByRole('button', { name: '单设备', exact: true }).click();
  await expect(chip.getByText('单设备：所有分支都在本地', { exact: true })).toBeVisible();
  await expect(rows).toHaveCount(2);
  await next.click();
  await expect(rows.nth(0).locator('td')).toHaveText(['8 份 · 0 B', '0 份 · 0 B']);
  await expect(rows.nth(1).locator('td')).toHaveText(['0 B', '0 B']);
  await expect(status).toContainText('8 份都在设备 0 内交接，链路 0 B。');
  expect(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)).toBe(false);
  expect(errors).toEqual([]);
});

test('第 6 步容量丢弃与共享专家：被丢弃的分支不发送，全丢弃时输出为 0', async ({ page }) => {
  const state = initialMoEState();
  state.step = 5;
  state.config = { ...state.config, sharedExpert: true, capacity: 2 };
  state.input.preset = 'concentrated';
  state.input.token = 1;
  await page.goto('/moe' + serializeMoEState(state));
  const chip = page.locator('.moe-chip');
  const status = chip.locator('.circuit-status');
  const rows = page.getByRole('table', { name: '专家并行图计数' }).locator('tbody tr');
  const next = page.getByRole('button', { name: '下一阶段 ▶', exact: true });
  await expect(status).toContainText('另有 4 个分支超出容量被丢弃，不会发送。');
  await expect(chip.locator('.circuit-legend')).toContainText('×E：超出容量被丢弃的分支，不发送');
  await expect(chip.locator('.circuit-legend')).toContainText(
    '虚线框 S：共享专家，每台设备各一份，处理本地 token',
  );
  await next.click();
  await next.click();
  await expect(status).toContainText('E2、E3 空闲。');
  await expect(status).toContainText('本例在每台设备上各放一份共享专家的权重');
  await next.click();
  await next.click();
  await expect(rows.nth(3).locator('td')).toHaveText(['16 B', '16 B']);
  await expect(chip.locator('.moe-chip-trace')).toHaveText(
    /^追踪 t1：y1 = [\d.]+·E0\(x1\) \+ [\d.]+·E1\(x1\) \+ S\(x1\) = \[/,
  );

  state.config = { ...state.config, sharedExpert: false, capacity: 1 };
  state.input.preset = 'balanced';
  state.input.stage = 4;
  await page.goto('/moe' + serializeMoEState(state));
  await expect(chip.locator('.moe-chip-trace')).toHaveText(
    '追踪 t1：y1 = [0, 0]：所有分支都被丢弃，这一层 MoE 对 t1 的输出为 0。',
  );
});

test('第 6 步的阶段写入分享链接；越界阶段的链接报错', async ({ page }) => {
  const state = initialMoEState();
  state.step = 5;
  state.input.stage = 3;
  await page.goto('/moe' + serializeMoEState(state));
  await expect(page.locator('.moe-chip .circuit-counter')).toHaveText('阶段 3 / 4 · 返回 Return');
  // serializeMoEState refuses an out-of-range stage, so edit a valid link by hand.
  const link = JSON.parse(decodeURIComponent(serializeMoEState(state).slice('#moe='.length)));
  link.input.stage = 5;
  await page.goto('/moe#moe=' + encodeURIComponent(JSON.stringify(link)));
  await expect(page.getByRole('status').first()).toContainText('分享链接无效');
  await expect(page.locator('.lesson-progress')).toHaveText('1 / 6');
});

test('自动播放进入第 6 步后逐阶段运行到合并并停下，再按播放从头开始', async ({ page }) => {
  const state = initialMoEState();
  state.step = 4;
  state.view.speed = 2;
  await page.goto('/moe' + serializeMoEState(state));
  await page.clock.install();
  await page.getByRole('button', { name: '播放自动逐步', exact: true }).click();
  await page.clock.fastForward(4100);
  await expect(page.locator('.lesson-progress')).toHaveText('6 / 6');
  const counter = page.locator('.moe-chip .circuit-counter');
  await expect(counter).toHaveText('阶段 0 / 4 · 路由结果');
  for (const [i, name] of ['分发 Dispatch', '专家计算', '返回 Return', '合并 Combine'].entries()) {
    await page.clock.fastForward(1400);
    await expect(counter).toHaveText(`阶段 ${i + 1} / 4 · ${name}`);
  }
  await expect(page.getByRole('button', { name: '播放自动逐步', exact: true })).toBeVisible();
  await page.clock.fastForward(10000);
  await expect(page.locator('.lesson-progress')).toHaveText('6 / 6');
  await expect(counter).toHaveText('阶段 4 / 4 · 合并 Combine');
  await page.getByRole('button', { name: '播放自动逐步', exact: true }).click();
  await expect(page.locator('.lesson-progress')).toHaveText('1 / 6');
  await page.getByRole('button', { name: '暂停自动逐步', exact: true }).click();
});
