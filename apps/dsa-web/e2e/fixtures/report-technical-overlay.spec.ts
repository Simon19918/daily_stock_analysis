import { expect, test } from '@playwright/test';

if (process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH) {
  test.use({ launchOptions: { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH } });
}

test('saved report explains technical estimates and current or legacy holder coverage', async ({ page }) => {
  let legacy = false;
  const report = {
    id: 1, stock_code: 'EXAMPLE', stock_name: 'Example', query_id: 'example',
    report_type: 'detailed', report_language: 'zh', created_at: '2026-11-20T10:00:00Z',
    current_price: 219,
  };
  await page.addInitScript(() => {
    localStorage.setItem('dsa.uiLanguage', 'zh');
    localStorage.setItem('theme', 'light');
  });
  await page.route('**/api/v1/**', async (route) => {
    const url = new URL(route.request().url());
    switch (url.pathname) {
      case '/api/v1/auth/status':
        return route.fulfill({ json: { authEnabled: false, loggedIn: true, setupState: 'no_password' } });
      case '/api/v1/system/config/setup/status':
        return route.fulfill({ json: { ready: true, checks: [] } });
      case '/api/v1/history': {
        const items = url.searchParams.get('report_type') === 'market_review' ? [] : [report];
        return route.fulfill({ json: { items, total: items.length, page: 1, limit: 20 } });
      }
      case '/api/v1/history/1':
        return route.fulfill({
          json: {
            meta: report,
            summary: { sentiment_score: 50 },
            details: {
              analysis_context_pack_overview: {
                pack_version: '1', counts: legacy ? { available: 1, partial: 2 } : { available: 2, partial: 1 },
                metadata: { news_result_count: 4 },
                warnings: ['intraday_realtime_overlay'],
                blocks: [{
                  key: 'technical', label: '技术', status: 'partial', source: 'realtime:tushare',
                  warnings: ['intraday_realtime_overlay'],
                }, {
                  key: 'news', label: '新闻', status: 'available', source: 'Agent',
                }, legacy ? {
                  key: 'fundamentals', label: '基本面', status: 'partial',
                  missing_reasons: ['institution_fallback_timeout'],
                } : {
                  key: 'fundamentals', label: '基本面', status: 'available',
                  holder_coverage: { known: 8, derived: 0, entrants: 2, aggregate: true },
                }],
              },
            },
          },
        });
      default:
        return route.fulfill({ json: { items: [], accounts: [], tasks: [], skills: [], total: 0 } });
    }
  });

  await page.goto('/');
  const panel = page.getByTestId('analysis-context-summary');
  await panel.locator('summary').click();
  await expect(panel.getByText(/技术指标使用了实时行情估算/)).toHaveCount(1);
  await expect(panel.getByText('来源: realtime:tushare')).toBeVisible();
  await expect(panel.getByText('来源: Agent')).toBeVisible();
  await expect(panel).toContainText('8/10 名的持股变动可核实');
  await expect(panel).toContainText('2 名新进前十');
  await expect(panel).toContainText('两期前十持股总量之差');
  await expect(panel.getByText('新闻结果数: 4').first()).toBeVisible();
  await expect(panel).not.toContainText('news_context_missing');
  await expect(panel).not.toContainText('intraday_realtime_overlay');
  await expect(panel).not.toContainText('仅部分数据进入本次分析');
  legacy = true;
  await page.reload();
  await panel.locator('summary').click();
  await expect(panel).toContainText('机构持仓变动数据不完整，备用数据源请求超时');
  await expect(panel).not.toContainText('8/10 名');
  await expect(panel).not.toContainText('仅部分数据进入本次分析');
});
