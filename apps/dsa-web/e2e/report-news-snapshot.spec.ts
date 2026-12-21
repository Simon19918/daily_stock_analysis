import { expect, test } from '@playwright/test';

// Use an isolated server whose newest report contains an Agent news snapshot.
const url = process.env.DSA_NEWS_E2E_URL;
test.skip(!url, 'Requires a seeded report server');
if (process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH) {
  test.use({ launchOptions: { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH } });
}

test('report refresh preserves Agent news evidence', async ({ page }) => {
  const news = () => page.waitForResponse(r => /\/history\/[^/]+\/news/.test(r.url()));
  const first = news();
  await page.goto(new URL('/', url).href);
  const data = await (await first).json();
  expect(data.analysis_input).toBe(true);
  const label = page.getByText('本次分析检索', { exact: true });
  await expect(label).toBeVisible();
  if (process.env.NEWS_CASE === 'empty') {
    expect(data.items).toHaveLength(0);
    await expect(page.getByText('暂无相关资讯')).toBeVisible();
  } else {
    expect(data.items.length).toBeGreaterThan(0);
    await expect(page.getByText(data.items[0].title, { exact: true }).first()).toBeVisible();
  }
  const next = news();
  await label.locator('..').getByRole('button', { name: '刷新' }).click();
  expect(await (await next).json()).toEqual(data);
});
