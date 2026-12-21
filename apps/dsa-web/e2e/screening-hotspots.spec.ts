import { expect, test } from '@playwright/test';

// Explicit opt-in because a live refresh writes a new snapshot to the target server.
const url = process.env.DSA_SCREENING_E2E_URL;
test.skip(!url, 'Requires an isolated screening server with live market data');
if (process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH) {
  test.use({ launchOptions: { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH } });
}

test('refreshes hotspot cards using live Sina constituents', async ({ page }) => {
  test.setTimeout(150_000);
  await page.goto(new URL('/screening', url).href);
  await page.getByRole('button', { name: /展开热点题材|Expand hot topics/i }).click();
  const refresh = page.getByRole('button', { name: /刷新热点题材|Refresh hot topics/i });
  const response = page.waitForResponse((r) => {
    const endpoint = new URL(r.url());
    return endpoint.pathname === '/api/v1/screening/hotspots'
      && endpoint.searchParams.get('refresh') === 'true';
  }, { timeout: 130_000 });
  await refresh.click();
  const result = await response;
  expect(result.ok()).toBeTruthy();
  const data = await result.json();
  expect(data.cache_used).toBe(false);
  const matched = data.hotspots.find((row: { sample_stock_count: number; leader_stocks: { source: string }[] }) =>
    row.sample_stock_count > 1 && row.leader_stocks.some((stock) => stock.source?.startsWith('sina.')));
  expect(matched).toBeDefined();
  await expect(refresh).toBeEnabled();
  await expect(page.getByText(matched.topic, { exact: true }).first()).toBeVisible();
  await expect(page.getByText(`覆盖 ${matched.sample_stock_count} 股`, { exact: false }).first()).toBeVisible();
});
