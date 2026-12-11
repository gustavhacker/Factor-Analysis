# Project plan: ML factor analysis

**Goal:** a fun, exploratory project (and a test of working with Claude Code) to get insight into **which company characteristics matter for long-term stock returns**. Build a point-in-time dataset of quarterly fundamentals and prices, turn it into factors, and use classical analysis and interpretable ML to see which factors explain future returns.

**Frequency:** everything runs on a **quarterly** grid, matching how companies report. Quarterly fundamentals are the only input. Prices are sampled at the same quarterly dates.

**Focus:** understanding and insight over trading performance. The key output is "which factors matter, how much, and is it stable over time?", not a production trading system.

**Data strategy (updated 2026-12-11):** **SimFin bulk CSV snapshot for fundamentals + yfinance for prices.** Wide in companies, short in time: ~3,650 US companies with quarterly reports from 2020-07 to 2025-05. Prices come from yfinance (2019 → today), with SimFin prices as fallback for delisted companies. Findings are about the 2021–2026 period: one market cycle (2022 rate shock, 2023–24 AI rally), so read them with that in mind.

> History: the project first ran on SimFin's free tier (1,943 tickers, many mega-caps missing; backed up in `data/raw/parquet/backup_free_tier_2026-12-10/`). On 2026-12-10 an older bulk CSV snapshot (`data/us-{income,balance,cashflow}-quarterly.csv`) came in via the merge and replaced it: `python -m src.simfin_data --from-csv`. Prices, companies and industries still come from the free-tier download. Never re-run SimFin downloads without backing up `data/raw` first.

## Current data inventory
All raw data is in `data/raw/` (gitignored). Load via `src.simfin_data.load_table(name)` and `src.prices.load_daily_prices()`.

| Table | Coverage |
|---|---|
| SimFin `income`, `balance`, `cashflow` (quarterly, CSV snapshot) | 3,646 tickers, report dates 2020-07 → 2025-05. Median 17 quarters per ticker; 2,649 tickers have ≥ 8. Includes large caps (MSFT, WMT, KO, AMZN, …) that the free tier lacked. |
| SimFin `companies`, `industries` | Sector/industry for ~99% of the universe. |
| SimFin `shareprices` (daily) | 5,871 tickers, 2021-01 → 2025-12. Market cap basis, and price fallback. |
| yfinance `yf_prices` (daily, adjusted) | 2,520 tickers + SPY, 2019-01 → today. 1,113 more tickers via the SimFin fallback. |
| `data/quarterly_prices.csv` | Original 49 tickers, 2010 → 2026. Cross-check only. |

Known gaps: banks and other financials (excluded from the universe anyway). Fundamentals end with reports from 2025-05, so 2025-Q3 relies on older reports and 2025-Q4 has almost no companies.

---

## Phase 0: Cleanup
- [x] Move the API keys into `.env` (template in `.env.example`). Still to do: generate new keys, since the old ones are in git history.
- [x] Shared code in `src/`: `config.py` (paths, keys) and `simfin_data.py` (download → `data/raw/parquet/`).
- [x] Alpha Vantage script and JSON moved to `archive/alpha_vantage/`.
- [x] Use a consistent folder layout: `data/raw/` (raw API output), `data/processed/` (the merged panel), `src/` (reusable code), `notebooks/` (exploration only). `data/raw/` and `data/processed/` are gitignored.
- [x] `requirements.txt` regenerated as UTF-8, with `python-dotenv` and `pyarrow` added. (`scikit-learn`, `lightgbm` and `shap` get added in Phase 5.)
- [x] Pick **one** fundamentals source: SimFin.

## Phase 1: Data layer
- [x] **Check history length:** free tier gives report dates 2021-01 → 2025-11.
- [x] **Download SimFin** fundamentals, companies, industries and share prices → `data/raw/parquet/` (`src/simfin_data.py`). Rows with publish date < report date are dropped on save.
- [x] **Prices from yfinance** for the universe + SPY, 2019 → today (`src/prices.py`, incremental and rate-limit tolerant). Result: 893 tickers via yfinance, 963 via SimFin fallback (695 of those are delisted/acquired, 163 still trading but not found on Yahoo), 1,856 / 1,943 covered. Cross-checked against `quarterly_prices.csv`: matches within dividend-adjustment differences.
- [x] **Fundamentals.** TTM (sum of last 4 consecutive quarters) for flow items, latest quarter for balance items, plus `_lag4` (one year earlier) for growth factors.
- [x] **Universe.** `in_universe` flag: market cap ≥ $300M, Financial Services excluded, price available. Price floor dropped: adjusted prices aren't real historical prices, and the market cap floor already removes penny stocks.
- [x] **Sector info** available from `companies` + `industries`.

**Effective sample (actual, CSV snapshot):** ~1,300–1,500 companies per date in the universe (2,319 tickers in total). **~24,500 rows have both TTM fundamentals and a 1-year forward return** (2021-Q2 → 2025-Q3, 18 dates). On the free tier it was ~450–700 per date and ~6,700 rows.

## Phase 2: Point-in-time merge
Built by `src/panel.py` (`python -m src.panel`, ~10 s) → `data/processed/panel.parquet`; load with `src.panel.load_panel()`.

- [x] **Quarterly** grid: one row per ticker per quarter-end, 2020-09-30 → 2025-12-31.
- [x] **Point-in-time join** via `pd.merge_asof` on publish date + 3 days. Publish date = the latest of the three statements. Fundamentals whose period ended > 270 days before the snapshot are treated as stale and dropped.
- [x] **Market cap** = SimFin Close × Shares Outstanding at the nearest date (before or after, since SimFin prices start 2021-01), scaled by the adjusted price change between that date and the snapshot. SimFin restates prices *and* share counts to today's split basis, so splits cancel out. Checked against AAPL, MSFT, NVDA, KO.
- [x] **Forward total returns** (targets for Phase 4): `ret_fwd_1q`, `ret_fwd_4q`, `ret_fwd_8q`. If a company stops trading within the horizon, the return runs to its last price and `ret_fwd_*_delisted` is set (1,281 universe rows for 4q). A series that ends only because the price data ends gets no target instead.
- [x] Output: 51,381 rows × 173 columns (30,921 in universe). Column prefixes: `inc_`, `bal_`, `cf_`; suffixes `_q` (single quarter), `_ttm`, `_lag4`.
- [x] **Check:** AAPL, NVDA and HD verified by hand (report used, market cap, TTM revenue, forward return). 0 rows use a report published on or after the snapshot date.
- Limitation: SimFin values may include later restatements (`Restated Date`), so the numbers aren't strictly as first reported. Accepted for this project.

## Phase 3: Factors (features)
**Principle (decided 2026-12-10):** start with the **standard KPIs anyone can look up**, as on Börsdata: income statement, balance sheet and cash flow ratios. That keeps the findings directly usable when screening stocks. Academic and price-based factors come second.

### Phase 3a: Börsdata-style KPIs (done)
Built by `src/factors.py` (`python -m src.factors`) → `data/processed/factors.parquet`. The KPI definitions live in one list (`KPIS`), so adding one is a single line.

| Group | KPIs |
|---|---|
| Valuation | P/E, P/S, P/B, P/FCF, EV/EBIT, EV/EBITDA, EV/S (display), analysed as yields: E/P, S/P, B/P, FCF/P, EBIT/EV, EBITDA/EV, dividend yield |
| Profitability | ROE, ROA, ROIC, gross / operating / net / FCF margin, cash conversion (OCF / net income) |
| Financial strength | Equity ratio (soliditet), net debt / EBITDA, net debt / equity, current ratio, quick ratio |
| Growth (YoY) | Revenue, EBIT, EPS, equity growth, change in share count |
| Size | log market cap |

- [x] Valuation multiples are analysed as **yields** (E/P instead of P/E): higher = cheaper, and negative earnings stay meaningful.
- [x] Ratios with a meaningless denominator (≤ 0 equity, EBITDA, revenue, …) are left blank rather than producing nonsense values.
- [x] Spot-checked AAPL, NVDA, HD against known figures.
- Coverage (universe rows with a 1-year target, CSV snapshot): ~75–80% for TTM-based KPIs (the first dates lack 4 quarters of history), ~40–70% for growth KPIs (need 8 quarters), ~100% for balance-sheet KPIs.
- Analysis uses **cross-sectional percentile ranks per date** (`cross_sectional_rank`), which handles outliers without winsorizing. Missing values are left missing per KPI (each KPI is analysed on the companies that have it).

### Phase 3b: price-based and academic factors (later)
| Group | Examples |
|---|---|
| Momentum | past 4-quarter return, past 1-quarter return |
| Risk | 12-month volatility, beta |
| Academic | gross profit / assets, accruals, asset growth |

- [ ] Add after the KPI analysis, to see whether they add anything beyond the standard KPIs.
- [ ] Sector-neutral versions of the KPIs (rank within sector), since e.g. margins differ structurally between sectors.

## Phase 4: Target and classical baseline
Built by `src/analysis.py` (`python -m src.analysis [ret_fwd_1q|ret_fwd_4q|ret_fwd_8q]`) → `results/<target>/kpi_summary.csv`, `ic_by_date.csv`, `fama_macbeth.csv`.

- [x] **Targets:** 1 year (primary), 1 quarter and 2 years. Analysis is on ranks within each date, so market-wide moves don't matter.
- [x] **IC** per KPI per date (Spearman), with Newey-West t-stats for the overlapping horizons and hit rate.
- [x] **Size-adjusted IC:** the KPI's IC after removing the market-cap effect. Added because size turned out to be the strongest single variable and correlates with many KPIs.
- [x] **Quintile portfolios** using **median** returns (excess over the date median). Means were misleading: a few loss-making small caps with huge gains dominated them.
- [x] **Stability:** IC in 2021–22 vs 2023–25.
- [x] **Fama-MacBeth** with all KPIs jointly. Limited value: the 26 KPIs are highly correlated (E/P, EBIT/EV, ROA, margins all measure "profitable"), so the coefficients are unstable. Redo with one KPI per group in Phase 5.
- [ ] Sanity check against Fama-French factors (Ken French's data library). Lower priority now that the analysis is KPI-focused.

### Findings (2021–2025, US, CSV snapshot, ~1,300–1,450 companies per date)
1. **Earnings and profitability were the strongest KPIs:** EBIT/EV, E/P, EBITDA/EV, ROE, ROA, ROIC, operating margin all had a 1-year IC of ~0.10–0.12 (t ≈ 2.4–3.1), and all **survive the size adjustment** (IC ~0.07–0.11). Much of it is "loss-makers did badly": the ~21% of rows with negative EBIT landed ~11 pp below the median. Among profitable companies, the middle EBIT/EV quintiles did best (+5 pp), not the very cheapest (+3 pp).
2. **Size:** IC 0.09 (t ≈ 2.8) at 1 year, 0.12 (t ≈ 4.5) at 2 years; strongest variable in the joint Fama-MacBeth regression. Smallest quintile ~6 pp below median, largest ~5 pp above.
3. **Growth:** EBIT and EPS growth positive (IC ~0.11, t ≈ 2.8–3.3), and EPS growth was strongest at 1 quarter (earnings momentum). Revenue growth weaker (IC 0.05).
4. **Dividend yield** steadily positive (IC 0.09, positive in 89% of quarters; 0.12 with a 100% hit rate at 2 years).
5. **P/B (book yield)** weak on its own (IC 0.05, t ≈ 1.0), a bit stronger after the size adjustment (0.08, t ≈ 1.9).
6. **Financial strength was *negative*:** high equity ratio (soliditet), quick ratio and current ratio all predicted *lower* returns (IC −0.07 to −0.09; stronger at 2 years). Net debt / equity was *positive* (0.11). Together: cash-rich companies without earnings (biotech, early-stage tech) did badly.
7. **Gross margin negative** (IC −0.08, t ≈ −3.9; never positive at 2 years). Probably a sector effect (energy and other low-margin industries did well in 2021–22). Needs the sector-neutral version (Phase 3b).
8. **Share issuance** negative (IC −0.08), concentrated in 2021–22.
9. **Stability:** almost every effect was 2–4× stronger in 2021–22 (rate shock: profitable/cheap beat speculative) than in 2023–25, but kept the same sign in both. Size was the exception: about equally strong in both periods (0.09).

**Changes vs the free-tier sample (~450 companies/date):** profitability now survives the size adjustment (it didn't before); equity ratio went from no effect to clearly negative; gross margin got more negative; size got weaker (IC 0.13 → 0.09).

**Caveats:** 14–21 dates; 26 KPIs tested, so ~1 could reach t > 2 by chance; one market regime.

## Phase 5: ML models
Built by `src/models.py` (`python -m src.models`) → `results/ml/*.csv`.

- [x] **Validation:** walk-forward, expanding window, one test quarter at a time, 4-quarter embargo (train only on dates whose 1-year outcome was known). Min 6 training dates → 12 test quarters (2022-12 → 2025-09).
- [x] **Features/target:** the 26 analysed KPIs as within-date percentile ranks; target = within-date rank of the 1-year return.
- [x] **Models:** size only (benchmark), IC-weighted KPI composite (weights from training data only), Ridge, LightGBM (small, regularized). SHAP via LightGBM's built-in `pred_contrib`.
- [x] **Evaluate on:** OOS IC (Newey-West t) and median excess return of top/bottom quintile.
- [x] **Interpretation:** SHAP importance, SHAP shape per KPI decile (with real KPI values per decile, to read thresholds), importance per walk-forward fold, Ridge coefficients.
- [ ] Sector as a feature / sector-neutral KPIs (see Phase 3b).

### Findings
**Out of sample, no model beat "size only".**

| Model | OOS IC | t (NW) | Q5 − Q1 (median, 1y) |
|---|---|---|---|
| Size only | 0.091 | 2.5 | 11.5 pp |
| IC-weighted KPIs | 0.074 | 1.8 | 8.9 pp |
| Ridge | 0.077 | 1.9 | 9.6 pp |
| LightGBM | 0.082 | 2.5 | 10.3 pp |

All models were good from 2022-12 to 2024 (IC 0.05–0.21) and turned **negative in 2025**: what worked in 2021–22 (which dominates the training data) stopped working. With 12 test quarters and one regime change, the honest conclusion is that the KPI combinations did not add predictive power beyond size *in this sample*. (On the free tier the gap was larger: KPI models 0.04–0.05 vs size 0.08.)

**What the model learned (SHAP shapes) is mostly "avoid" rules, not "buy the best" rules.** Top SHAP importance: market cap, net debt / equity, gross margin, P/B, dividend yield, quick ratio.
- **Size:** penalty below ~$1.5B (smallest decile −3 pts), flat ~$2.5–10B, then a growing bonus for the largest (top decile, ~$80B, +4 pts).
- **Net debt / equity:** large net cash (below about −0.4× equity) is clearly penalised; moderate to high debt gets a small bonus.
- **Quick ratio (kassalikviditet):** inverted U. Below ~0.4 mildly bad, 0.6–2 best, above ~3 clearly bad (cash-rich, cash-burning companies).
- **P/B:** a clean slope. Negative equity and P/B above ~5 are penalised, P/B below ~1.5 gets a bonus. (Changed: on the free tier it was flat below ~5.)
- **P/S:** almost no effect. (Changed: the free tier showed a penalty above ~6–9.)
- **EBIT/EV:** loss-makers penalised, profitable companies roughly flat; being *cheaper* adds little.
- **Revenue growth:** flat or shrinking revenue penalised, above ~25% YoY gets a bonus.
- **Gross margin:** low gross margins (~10–25%) get a clear bonus; likely sector effects.

Importance is spread across correlated KPIs (E/P vs EBIT/EV vs EBITDA/EV) and favours KPIs with full coverage (balance-sheet ratios), so read the ranking loosely.

## Phase 6: Simple backtest (as a sanity check)
Built by `src/backtest.py` (`python -m src.backtest`, after `src.models`) → `results/backtest/*.csv`.

- [x] Quarterly formation from 2021-12-31, 1-year holding with 4 overlapping tranches, equal-weight, 0.25% one-way costs. Holding returns from daily prices (holdings keep earning even if their fundamentals stop updating; delisted stocks exit at their last price).
- [x] Strategies: SPY; universe equal-weight; **a priori rules** (large caps = top 20% by market cap, cheapest 20% by EBIT/EV, Magic Formula); **in-sample rules from Phases 4–5** (quality screen: market cap ≥ $1.5B, EBIT > 0, FCF > 0, P/S ≤ 6, 0 < P/B ≤ 5, quick ratio 0.5–3; and the same without the size filter); **out-of-sample LightGBM** top 20% (from 2023-03).
- [x] Sub-periods: 2022, 2023–24, 2025–26. Robustness: quality screen with and without the size filter.

### Results (2022-Q1 → 2026-Q3, 19 quarters)
| Strategy | CAGR | Volatility | Max drawdown | 2022 | 2023–24 | 2025–26 |
|---|---|---|---|---|---|---|
| SPY | **12.0%** | 15.5% | −20.2% | −18.2% | +57.6% | +32.7% |
| Universe, equal-weight | 6.3% | 18.6% | −20.5% | −22.5% | +31.7% | +31.1% |
| Large caps (top 20%) | 10.6% | 16.8% | −20.5% | −18.8% | +43.3% | **+38.9%** |
| Cheapest 20% EBIT/EV | 7.1% | 15.1% | −18.4% | −10.3% | +32.1% | +17.1% |
| Magic Formula | 8.5% | 14.7% | **−17.7%** | −11.5% | +36.2% | +22.1% |
| Quality screen *(in-sample)* | 8.7% | **14.6%** | −18.5% | −8.1% | +30.9% | +23.8% |
| Quality screen, no size *(in-sample)* | 8.4% | 15.4% | −18.4% | **−7.7%** | +28.7% | +23.6% |
| LightGBM top 20% *(OOS, 2023-03 →)* | 14.1%* | 11.1% | −5.4% | – | +29.5% | +26.6% |

\* Same window (2023-03 → 2026-09): SPY 21.7%, large caps 20.2%, universe 15.7%, Magic Formula 14.5%, quality screen 13.7%. LightGBM lagged SPY, large caps and the universe.

**Takeaways**
1. **Nothing beat SPY.** Cap-weighted SPY was carried by a few mega-caps; even the largest 20% equal-weighted made less (10.6%).
2. **Every rule beat the equal-weight universe** (6.3%) by 0.8–2.4 pp per year, with lower volatility. The value/quality rules lost 8–12% in 2022 vs 18–23% for SPY, large caps and the universe, then lagged in the 2025–26 rally.
3. **The quality screen no longer stands out on return** (8.7%, about the same as Magic Formula). Its thresholds were chosen on the free-tier sample, so this is a partly out-of-sample check, and it mostly kept the downside protection, not the extra return.
4. **Cheapest by EV/EBIT is no longer the worst rule** (7.1% vs 6.3% for the universe) but still the weakest of the screens.
5. **The OOS ML model did not add value** over the index or simple rules.

**Changes vs the free-tier sample:** large caps 14.6% → 10.6%, quality screen 13.7% → 8.7%, universe 8.9% → 6.3%. The free-tier universe was a smaller, more survivor-like set.

**Caveats:** 19 quarters, one regime; the quality screen is partly in-sample; costs are a flat approximation.

## Phase 7: Summarize insights
- [x] Write up the findings: which factors matter for 1-year returns, how strong, how stable, and where the classical analysis and ML agree or disagree. → [FINDINGS.md](FINDINGS.md)
- [x] Visual version with charts: `docs/findings.html`, rebuilt from `results/` by `python -m src.report` (template in `docs/findings_template.html`).
- [ ] Optional: a quarterly refresh script that updates data after each reporting season and shows the current ranking.

---

## Open decisions
1. ~~**Goal**~~ — decided: fun/exploratory, focused on insight into long-term returns.
2. ~~**Frequency**~~ — decided: quarterly, matching company reporting.
3. ~~**Universe / data source**~~ — decided: SimFin bulk CSV snapshot (~3,650 companies, reports 2020-07 → 2025-05) + yfinance prices. Replaced the free tier on 2026-12-11.
4. **Longer history later?** If results look interesting, SimFin's paid tier (back to ~2000) would allow testing whether factors hold across several market cycles.
5. **Markets:** US only, or Swedish/European stocks later? SimFin's coverage outside the US is limited.

## Known pitfalls
- **Look-ahead bias:** always align fundamentals by publish date, never by fiscal period end.
- **Survivorship bias:** a ticker list chosen today favors companies that survived and grew. Use a universe defined per date. Check whether the free SimFin data includes delisted companies; if not, note it as a bias.
- **Short sample:** 5 years is one market regime. A factor that "works" here (e.g. momentum during the AI rally) may just reflect this period. Report findings as "in 2020–2025" and not as general truths.
- **Overfitting:** many factors × many models × one history. Keep a final hold-out period that is only touched once.
