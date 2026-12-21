import { expect, test } from '@playwright/test';

// Read-only check against a server holding the specified screening runs.
const server = process.env.DSA_HISTORY_E2E_URL;
const runIds = (process.env.DSA_HISTORY_E2E_RUNS ?? '').split(',').filter(Boolean);
test.skip(!server || !runIds.length, 'Requires existing enhanced screening history');
if (process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH) {
  test.use({ launchOptions: { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH } });
}

test('restores enhanced screening results from history', async ({ page }) => {
  const list = page.waitForResponse(r => r.url().includes('/screening/history?'));
  await page.goto(new URL('/screening', server).href);
  const { runs } = await (await list).json();
  for (const id of runIds) {
    const index = runs.findIndex((run: { run_id: string }) => run.run_id === id);
    expect(index).toBeGreaterThanOrEqual(0);
    const detail = page.waitForResponse(r => r.url().endsWith('/screening/history/' + id));
    await page.locator('section div.divide-y > button').nth(index).click();
    const { result } = await (await detail).json();
    expect(result.daily_enrich_count).toBeGreaterThan(0);
    if (result.strategy === 'momentum_quality_experimental') {
      const strategy = page.locator('#screening-strategy');
      await expect(strategy).toHaveValue('momentum_quality_experimental');
      await expect(strategy.locator('option[value="momentum_quality"]')).toHaveCount(1);
      expect(result.candidates.length).toBeGreaterThan(0);
      expect(result.candidates.length).toBeLessThanOrEqual(3);
      if (result.strategy_version === '1.3') {
        for (const { raw } of result.candidates) {
          expect(raw.strict_ma_bullish).toBe(true);
          expect(raw.relative_strength).toBeGreaterThanOrEqual(70);
          expect(raw.multi_momentum).toBeGreaterThanOrEqual(0);
        }
      } else {
        let exposure = 0;
        for (const { raw, code } of result.candidates) {
          expect(raw.trend_score).toBeGreaterThanOrEqual(0);
          expect(raw.trend_score).toBeLessThanOrEqual(100);
          expect(raw.target_weight).toBeLessThanOrEqual(1 / 3);
          expect(raw.target_weight).toBeGreaterThanOrEqual(0);
          exposure += raw.target_weight;
          const row = page.locator('tr').filter({ has: page.getByText(code, { exact: true }) });
          await expect(row).toContainText((raw.target_weight * 100).toFixed(1) + '%');
        }
        await expect(page.getByText(/模拟仓位|Model exposure/)).toContainText((exposure * 100).toFixed(1) + '%');
      }
    } else {
      expect(result.candidates).toHaveLength(3);
    }
    for (const stock of result.candidates) {
      await expect(page.getByText(stock.code, { exact: true }).first()).toBeVisible();
    }
  }
});
