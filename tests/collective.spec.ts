import { test, expect, type Page } from '@playwright/test';
import { goToExperiment } from './helpers/navigation';
import { initialSyncState, serializeSyncState } from '../src/state/collective';

const scene = (page: Page, index: number) => page.locator('.sync-steps button').nth(index);
const option = (page: Page, group: string, name: string) =>
  page.getByRole('group', { name: group, exact: true }).getByRole('button', { name, exact: true });
const round = (page: Page) => page.locator('.circuit-controls .circuit-counter');
const status = (page: Page) => page.locator('.circuit-status');
const verdict = (page: Page) => page.locator('.exp-experiment [role="status"]');
const cells = (page: Page, table: string, row: number) =>
  page.getByRole('table', { name: table, exact: true }).locator('tbody tr').nth(row).locator('td');

test('平均梯度等于整批梯度，集中式与环形逐轮核对且可回退', async ({ page }, testInfo) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/gradient-sync');
  await expect(page.getByRole('heading', { level: 1 })).toContainText('多卡训练');

  // Equal shards: the mean of the local gradients is the full-batch gradient (computed, not typed).
  const gradients = page.getByRole('table', { name: '各卡的本地梯度', exact: true });
  await expect(gradients.locator('tbody tr')).toHaveCount(8);
  const mean = await cells(page, '各卡的本地梯度', 6).allTextContents();
  const full = await cells(page, '各卡的本地梯度', 7).allTextContents();
  expect(mean.slice(0, 8)).toEqual(full.slice(0, 8));
  expect(mean.slice(0, 8)).toEqual(['-0.25', '0', '0', '-0.125', '0', '0.125', '0.125', '0.125']);
  await expect(page.locator('.lesson-reading .exp-verdict.ok').first()).toContainText('最大差 0');
  await page.getByRole('button', { name: '所有卡', exact: true }).click();
  await page.getByRole('button', { name: '验证预测并执行 →', exact: true }).click();
  await expect(verdict(page)).toContainText('4 张卡的平均梯度变了');
  await expect(verdict(page)).toContainText('只有 1 张卡的本地梯度变了');
  await expect(verdict(page)).toContainText('与计算一致');
  await expect(page.getByRole('combobox', { name: '第 1 个 token（GPU 0）' })).toHaveValue('1');

  await page.getByRole('button', { name: '下一步：汇到一张卡 →', exact: true }).click();
  await expect(cells(page, '集中式 AllReduce 的收发量', 0)).toHaveText(['24', '24']);
  await expect(cells(page, '集中式 AllReduce 的收发量', 1)).toHaveText(['8', '8']);
  await expect(cells(page, '两种 AllReduce 的每卡发送量', 2)).toHaveText(['14', '56', '8']);
  const buffers = page.getByRole('table', { name: '各卡缓冲区：每块已含几张卡的梯度' });
  await expect(buffers.locator('tbody td')).toHaveText(['1', '1', '1', '1']);
  await page.getByRole('button', { name: '下一阶段 ▶', exact: true }).click();
  await expect(round(page)).toHaveText('阶段 1 / 2');
  await expect(buffers.locator('tbody td')).toHaveText(['4', '1', '1', '1']);
  await expect(status(page)).toContainText('GPU 0 收到 3 份梯度');
  await page.getByRole('button', { name: '下一阶段 ▶', exact: true }).click();
  await expect(buffers.locator('tbody td')).toHaveText(['4', '4', '4', '4']);
  await expect(status(page)).toContainText('广播完成');

  // Reduce-Scatter: in round 1 position k sends chunk k; after N − 1 rounds it owns chunk k + 1.
  await page.getByRole('button', { name: '下一步：环形相加 →', exact: true }).click();
  await expect(round(page)).toHaveText('第 0 / 3 轮');
  const transfers = page.getByRole('table', { name: '本轮环形传输', exact: true });
  await expect(transfers.locator('tbody td:nth-of-type(1)')).toHaveText([
    '[0]',
    '[1]',
    '[2]',
    '[3]',
  ]);
  for (let i = 0; i < 3; i++)
    await page.getByRole('button', { name: '下一轮 ▶', exact: true }).click();
  await expect(round(page)).toHaveText('第 3 / 3 轮');
  await expect(buffers.locator('tbody tr').first().locator('td')).toHaveText(['1', '4', '3', '2']);
  const done = page.locator('.lesson-reading .exp-verdict.ok');
  await expect(done).toContainText('GPU 0 有完整的 [1]');
  await expect(done).toContainText('GPU 3 有完整的 [0]');
  await page.getByRole('button', { name: '◀ 上一轮', exact: true }).click();
  await expect(round(page)).toHaveText('第 2 / 3 轮');
  await expect(done).toHaveCount(0);
  await page.getByRole('button', { name: '下一轮 ▶', exact: true }).click();

  await page.getByRole('button', { name: '下一步：环形分发 →', exact: true }).click();
  await expect(round(page)).toHaveText('第 0 / 3 轮');
  await expect(buffers.locator('tbody tr').first().locator('td')).toHaveText(['1', '4', '3', '2']);
  for (let i = 0; i < 3; i++)
    await page.getByRole('button', { name: '下一轮 ▶', exact: true }).click();
  await expect(buffers.locator('tbody td')).toHaveText(Array(16).fill('4'));
  await expect(done).toContainText('每张卡的总和逐位相同（最大差 0）');
  await expect(status(page)).toContainText('每张卡都有了完整的总和 G');
  await page.getByRole('button', { name: '⟲ 本步从头', exact: true }).click();
  await expect(round(page)).toHaveText('第 0 / 3 轮');
  await expect(page.locator('.sync-panel')).not.toContainText('NaN');
  await page.screenshot({
    path: `test-results/${testInfo.project.name}-sync-ring.png`,
    fullPage: true,
    scale: 'css',
  });
  expect(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)).toBe(false);
  expect(errors).toEqual([]);
});

test('换拓扑只改变耗时，重叠只藏住一部分通信', async ({ page }, testInfo) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/gradient-sync');
  await scene(page, 4).click();
  // Contiguous ring, N = 4, s = 4: two inter-node edges take 1 u; the intra-node ones wait 0.75 u.
  const edges = page.getByRole('table', { name: '一轮中每条边的耗时', exact: true });
  await expect(edges.locator('tbody tr')).toHaveCount(4);
  await expect(cells(page, '一轮中每条边的耗时', 0)).toHaveText(['机内', '—', '0.25', '0.75']);
  await expect(cells(page, '一轮中每条边的耗时', 1)).toHaveText(['跨机', '1', '1', '0']);
  await expect(status(page)).toContainText('一次 AllReduce = 6 轮 × 1 u = 6 u');
  await expect(page.getByRole('button', { name: '验证预测并切换 →' })).toBeDisabled();
  await page.getByRole('button', { name: '结果不变，更慢', exact: true }).click();
  await page.getByRole('button', { name: '验证预测并切换 →', exact: true }).click();
  await expect(verdict(page)).toContainText(
    '两机 · 顺序环 → 两机 · 交错环：一次 AllReduce 6 u → 12 u',
  );
  await expect(verdict(page)).toContainText('与计算一致');
  await expect(option(page, '拓扑', '两机 · 交错环')).toHaveAttribute('aria-pressed', 'true');
  await expect(edges.locator('tbody td:nth-of-type(1)')).toHaveText([
    '跨机',
    '跨机',
    '跨机',
    '跨机',
  ]);
  await expect(cells(page, '一轮中每条边的耗时', 0)).toHaveText(['跨机', '2', '2', '0']);
  await option(page, '拓扑', '单机').click();
  await expect(verdict(page)).toHaveCount(0);
  await expect(status(page)).toContainText('一次 AllReduce = 6 轮 × 0.25 u = 1.5 u');
  await expect(status(page)).toContainText('没有卡在等');
  await option(page, '拓扑', '两机 · 顺序环').click();

  // Step time: 3Lf + Lc without overlap, max(3Lf + c, Lf + 2f + Lc) with it (L = 4, f = 1, c = 6).
  await page.getByRole('button', { name: '下一步：计算与通信重叠 →', exact: true }).click();
  await expect(cells(page, '重叠前后的一步训练', 0)).toHaveText(['36', '30']);
  await expect(cells(page, '重叠前后的一步训练', 5)).toHaveText(['33.3%', '40%']);
  await expect(page.locator('.lesson-reading .exp-caption')).toContainText(
    '= 30 u，与逐段排出的 30 u 一致',
  );
  await page.getByRole('button', { name: '藏住一部分', exact: true }).click();
  await page.getByRole('button', { name: '验证预测并打开重叠 →', exact: true }).click();
  await expect(verdict(page)).toContainText(
    '藏住 6 u / 24 u；空等 24 u → 18 u；利用率 33.3% → 40%',
  );
  await expect(verdict(page)).toContainText('与计算一致');
  await expect(page.getByRole('checkbox', { name: '计算与通信重叠', exact: true })).toBeChecked();
  await expect(status(page)).toContainText('当前已打开重叠，利用率 40%');
  // Longer compute hides more of the same communication: f = 4 gives 72 u → 54 u.
  await page.getByRole('slider', { name: '每层前向时间 f', exact: true }).focus();
  await page.keyboard.press('End');
  await expect(cells(page, '重叠前后的一步训练', 0)).toHaveText(['72', '54']);
  await expect(cells(page, '重叠前后的一步训练', 4)).toHaveText(['0', '18']);
  await expect(verdict(page)).toHaveCount(0);
  await page.getByText('公式与符号说明', { exact: true }).click();
  await expect(page.locator('.katex-error')).toHaveCount(0);
  await page.screenshot({
    path: `test-results/${testInfo.project.name}-sync-overlap.png`,
    fullPage: true,
    scale: 'css',
  });
  await page.getByText('适用条件与来源', { exact: true }).click();
  await expect(page.getByText('来源核对日期：2026-12-12。图形与说明为本项目编写。')).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)).toBe(false);
  expect(errors).toEqual([]);
});

test('分享恢复全部参数，坏链接回退，目录可进入本实验', async ({ page, context }) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  const state = initialSyncState();
  state.step = 2;
  state.seed = 77;
  state.config = { gpus: 8, topology: 'interleaved', slowdown: 2, compute: 1.5, overlap: true };
  state.input = { tokens: [7, 6, 5, 4, 3, 2, 1, 0], logits: 'trained', round: 5 };
  state.view = { explanations: false, speed: 2 };
  await page.goto('/gradient-sync' + serializeSyncState(state));
  await expect(page.locator('.lesson-progress')).toHaveText('3 / 6');
  await expect(option(page, '卡数 N', 'N = 8')).toHaveAttribute('aria-pressed', 'true');
  await expect(option(page, '拓扑', '两机 · 交错环')).toHaveAttribute('aria-pressed', 'true');
  await expect(option(page, '跨机慢 s 倍', 's = 2')).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByRole('spinbutton', { name: 'logits 种子' })).toHaveValue('77');
  await expect(round(page)).toHaveText('第 5 / 7 轮');
  await expect(page.getByText('先自己说一遍', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: '复制实验链接', exact: true }).click();
  const url = await page.evaluate(() => navigator.clipboard.readText());
  expect(url).toContain('/gradient-sync#sync=');
  expect(JSON.parse(decodeURIComponent(new URL(url).hash.slice(6)))).toEqual(state);
  await page.getByRole('button', { name: '恢复默认示例', exact: true }).click();
  await expect(page.locator('.lesson-progress')).toHaveText('1 / 6');
  await expect(option(page, '卡数 N', 'N = 4')).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByRole('spinbutton', { name: 'logits 种子' })).toBeDisabled();
  await page.goto('/gradient-sync#sync=%7Bbroken');
  await expect(page.getByRole('status').first()).toContainText('分享链接无效');
  await expect(page.locator('.lesson-progress')).toHaveText('1 / 6');
  await goToExperiment(page, 'MoE 与专家并行');
  await expect(page).toHaveURL(/\/moe$/);
  await goToExperiment(page, '多卡训练与梯度同步');
  await expect(page).toHaveURL(/\/gradient-sync$/);
});

test('自动逐步按轮推进，暂停与编辑会停下，键盘与减少动态效果可操作', async ({ page }, testInfo) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  // At 0.5× a whole step lasts 16 s and a ring round 4.4 s, so real time cannot outrun the clock.
  const state = initialSyncState();
  state.view.speed = 0.5;
  await page.goto('/gradient-sync' + serializeSyncState(state));
  await page.clock.install();
  await page.getByRole('button', { name: '播放自动逐步', exact: true }).click();
  await page.clock.fastForward(16100);
  await expect(page.locator('.lesson-progress')).toHaveText('2 / 6');
  await page.clock.fastForward(4500);
  await expect(round(page)).toHaveText('阶段 1 / 2');
  await page.getByRole('button', { name: '暂停自动逐步', exact: true }).click();
  await page.clock.fastForward(10000);
  await expect(round(page)).toHaveText('阶段 1 / 2');
  await page.getByRole('button', { name: '播放自动逐步', exact: true }).click();
  await option(page, '卡数 N', 'N = 8').click();
  await expect(page.getByRole('button', { name: '播放自动逐步', exact: true })).toBeVisible();
  await expect(round(page)).toHaveText('阶段 0 / 2');
  await page.clock.fastForward(10000);
  await expect(round(page)).toHaveText('阶段 0 / 2');
  await expect(page.getByRole('table', { name: '集中式 AllReduce 的收发量' })).toContainText('56');

  const next = page.getByRole('button', { name: '下一阶段 ▶', exact: true });
  if (testInfo.project.name === 'mobile') await next.tap();
  else {
    await next.focus();
    await page.keyboard.press('Enter');
  }
  await expect(round(page)).toHaveText('阶段 1 / 2');
  await scene(page, 4).click();
  const demo = page.getByRole('button', { name: '▶ 演示一轮传输', exact: true });
  if (testInfo.project.name === 'desktop') {
    await expect(demo).toBeEnabled();
    await page.emulateMedia({ reducedMotion: 'reduce' });
  }
  await expect(demo).toBeDisabled();
  await expect(page.getByText('已减少动态效果：直接显示结果。', { exact: true })).toBeVisible();
  await expect(page.locator('.lesson-motion')).toBeVisible();
  expect(errors).toEqual([]);
});
