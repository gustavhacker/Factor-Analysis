# Project plan: ML factor analysis

**Goal:** a fun, exploratory project (and a test of working with Claude Code) to get insight into **which company characteristics matter for long-term stock returns**. Build a point-in-time dataset of quarterly fundamentals and prices, turn it into factors, and use classical analysis and interpretable ML to see which factors explain future returns.

**Frequency:** everything runs on a **quarterly** grid, matching how companies report. Quarterly fundamentals are the only input. Prices are sampled at the same quarterly dates.

**Focus:** understanding and insight over trading performance. The key output is "which factors matter, how much, and is it stable over time?", not a production trading system.

**Data strategy (decided 2026-12-10):** **free SimFin tier for fundamentals + yfinance for prices.** Wide in companies, short in time: ~1,100–1,300 US companies per year with fundamentals from 2021 to 2025. Prices come from yfinance (2019 → today), with SimFin prices as fallback for delisted companies. Findings are about the 2021–2025 period: one market cycle (2022 rate shock, 2023–24 AI rally), so read them with that in mind.

> Note: the May 2026 SimFin snapshot (~4,000 tickers, 2020-06 → 2025-04) was overwritten by a re-download on 2026-12-10. The free tier now serves a smaller set. `src/simfin_data.py` no longer auto-refreshes, so this can't happen again by accident.

## Current data inventory
All raw data is in `data/raw/` (gitignored). Load via `src.simfin_data.load_table(name)` and `src.prices.load_daily_prices()`.

| Table | Coverage |
|---|---|
| SimFin `income`, `balance`, `cashflow` (quarterly) | 1,943 tickers, report dates 2021-01 → 2025-11, publish dates up to 2026-07. Median 9 quarters per ticker; 1,119 tickers have ≥ 8. Series are gap-free. Includes some `_delisted` tickers (helps against survivorship bias). |
| SimFin `companies`, `industries` | Sector/industry for ~99% of the universe. |
| SimFin `shareprices` (daily) | 5,871 tickers, 2021-01 → 2025-12. Used as fallback only. |
| yfinance `yf_prices` (daily, adjusted) | Universe tickers + SPY, 2019-01 → today. |
| `data/quarterly_prices.csv` | Original 49 tickers, 2010 → 2026. Cross-check only. |

Known gaps: many large caps are missing from the free fundamentals (MSFT, WMT, KO, PEP, CVX, CAT, GE, PFE, banks, …). Coverage thins in 2025 (737 companies vs ~1,280 in 2021–22), since the free tier lags.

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

**Effective sample (actual):** ~450–700 companies per date in the universe, declining over time as free-tier coverage thins. **~6,700 rows have both TTM fundamentals and a 1-year forward return** (2021-Q4 → 2025-Q3, ~16 dates). Smaller than first estimated, but enough for IC analysis, quintile portfolios and small, regularized models.

## Phase 2: Point-in-time merge
Built by `src/panel.py` (`python -m src.panel`, ~10 s) → `data/processed/panel.parquet`; load with `src.panel.load_panel()`.

- [x] **Quarterly** grid: one row per ticker per quarter-end, 2021-03-31 → 2026-06-30.
- [x] **Point-in-time join** via `pd.merge_asof` on publish date + 3 days. Publish date = the latest of the three statements. Fundamentals whose period ended > 270 days before the snapshot are treated as stale and dropped.
- [x] **Market cap** = SimFin Close × Shares Outstanding at the nearest earlier date, scaled by the yfinance price change since then. SimFin restates prices *and* share counts to today's split basis, so splits cancel out.
- [x] **Forward total returns** (targets for Phase 4): `ret_fwd_1q`, `ret_fwd_4q`, `ret_fwd_8q`. If a company stops trading within the horizon, the return runs to its last price and `ret_fwd_*_delisted` is set (1,143 universe rows for 4q). A series that ends only because the SimFin data ends (Dec 2025) gets no target instead.
- [x] Output: 21,051 rows × 173 columns (10,585 in universe). Column prefixes: `inc_`, `bal_`, `cf_`; suffixes `_q` (single quarter), `_ttm`, `_lag4`.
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
- Coverage (universe rows with a 1-year target): ~70% for TTM-based KPIs (the 2021 dates lack 4 quarters of history), ~30–45% for growth KPIs (need 8 quarters), ~100% for balance-sheet KPIs.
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

### Findings (2021–2025, US, ~450 companies per date)
1. **Size was the strongest factor:** larger companies beat smaller ones (1-year IC 0.13, t ≈ 4.5; the smallest quintile ~9 pp below the median, the largest ~5 pp above). Strongest at the 2-year horizon. This was the era of mega-cap dominance, so it may not generalise.
2. **Cheap on earnings beat expensive** (E/P, EBIT/EV, EBITDA/EV, FCF/P; IC ~0.09–0.11, t ≈ 2–3) and this **survives the size adjustment**. Much of the effect is "loss-making companies did badly": the lowest quintile is mostly loss-makers (~10 pp below median). Among profitable companies, the 2nd-cheapest quintile did best, not the very cheapest.
3. **Profitability** (ROE, ROA, ROIC, margins) was positive (IC ~0.09–0.10) but weakens after the size adjustment (t ≈ 1.3–1.6): partly a "big, established company" effect.
4. **Dividend yield** was a steady positive (IC 0.06, positive in 81% of quarters, very consistent at 2 years).
5. **P/B (book yield) didn't matter at all.** The classic value measure was flat; earnings-based valuation is what worked.
6. **Financial strength:** no clear benefit. A very high current/quick ratio was slightly *negative* (cash-rich but cash-burning companies, e.g. biotech). High net debt / EBITDA was mildly negative, clearer at 2 years.
7. **Growth** (revenue, EBIT, EPS) weakly positive but with few dates (needs 8 quarters of history), so not conclusive. EPS growth was strongest at the 1-quarter horizon (earnings momentum).
8. **Gross margin slightly negative**, probably a sector effect (energy has low gross margins and did very well in 2021–22). Needs the sector-neutral version (Phase 3b).
9. **Stability:** almost every effect was 2–4× stronger in 2021–22 (rate shock: profitable/cheap beat speculative) than in 2023–25, but kept the same sign in both.

**Caveats:** only 12–19 dates; 26 KPIs tested, so ~1 could reach t > 2 by chance; one market regime; free-tier coverage misses many large caps.

## Phase 5: ML models
Built by `src/models.py` (`python -m src.models`) → `results/ml/*.csv`.

- [x] **Validation:** walk-forward, expanding window, one test quarter at a time, 4-quarter embargo (train only on dates whose 1-year outcome was known). Min 6 training dates → 10 test quarters (2023-06 → 2025-09).
- [x] **Features/target:** the 26 analysed KPIs as within-date percentile ranks; target = within-date rank of the 1-year return.
- [x] **Models:** size only (benchmark), IC-weighted KPI composite (weights from training data only), Ridge, LightGBM (small, regularized). SHAP via LightGBM's built-in `pred_contrib`.
- [x] **Evaluate on:** OOS IC (Newey-West t) and median excess return of top/bottom quintile.
- [x] **Interpretation:** SHAP importance, SHAP shape per KPI decile (with real KPI values per decile, to read thresholds), importance per walk-forward fold, Ridge coefficients.
- [ ] Sector as a feature / sector-neutral KPIs (see Phase 3b).

### Findings
**Out of sample, no model beat "size only".**

| Model | OOS IC | t (NW) | Q5 − Q1 (median, 1y) |
|---|---|---|---|
| Size only | 0.084 | 2.4 | 10.0 pp |
| IC-weighted KPIs | 0.045 | 1.0 | 7.6 pp |
| Ridge | 0.044 | 0.9 | 4.9 pp |
| LightGBM | 0.040 | 1.4 | 3.3 pp |

All models were good in 2023–24 (IC 0.06–0.20) and turned **negative in 2025**: what worked in 2021–22 (which dominates the training data) stopped working. With 10 test quarters and one regime change, the honest conclusion is that the KPI combinations did not add predictive power beyond size *in this sample*.

**What the model learned (SHAP shapes) is mostly "avoid" rules, not "buy the best" rules.** Most KPIs are flat across the good half and only penalise an extreme:
- **Size:** threshold. The smallest ~30% (market cap below ~$1–1.5B) are clearly penalised; above that it's roughly flat with a slight tilt to the largest.
- **Quick ratio (kassalikviditet):** inverted U. Below ~0.4 is bad, 0.6–1.6 is best, above ~3 is bad again (cash-rich, cash-burning companies).
- **Net debt / equity:** big net cash relative to equity is bad (same cash-burner profile); moderate debt is fine; very high debt fades.
- **P/B:** P/B above ~4–5 and negative equity are penalised; below that it's flat. (Flat IC in Phase 4, but a clear threshold here.)
- **P/S:** above ~6–9 is penalised; below, flat.
- **EBIT/EV, FCF/P:** negative EBIT/FCF is penalised; among profitable companies, being *cheaper* adds little.
- **Revenue growth:** the top decile (> ~35% YoY) gets a bonus; shrinking slightly is mildly negative.
- **Share change:** heavy share issuance gets a *positive* score, which contradicts the usual finding (dilution is bad). Likely spurious/interaction; don't trust.
- **Gross margin:** noisy, no clear shape; likely sector effects.

Importance is spread across correlated KPIs (E/P vs EBIT/EV vs EBITDA/EV) and favours KPIs with full coverage (balance-sheet ratios), so read the ranking loosely.

## Phase 6: Simple backtest (as a sanity check)
Built by `src/backtest.py` (`python -m src.backtest`, after `src.models`) → `results/backtest/*.csv`.

- [x] Quarterly formation from 2021-12-31, 1-year holding with 4 overlapping tranches, equal-weight, 0.25% one-way costs. Holding returns from daily prices (holdings keep earning even if their fundamentals stop updating; delisted stocks exit at their last price).
- [x] Strategies: SPY; universe equal-weight; **a priori rules** (large caps = top 20% by market cap, cheapest 20% by EBIT/EV, Magic Formula); **in-sample rules from Phases 4–5** (quality screen: market cap ≥ $1.5B, EBIT > 0, FCF > 0, P/S ≤ 6, 0 < P/B ≤ 5, quick ratio 0.5–3; and the same without the size filter); **out-of-sample LightGBM** top 20% (from 2023-09).
- [x] Sub-periods: 2022, 2023–24, 2025–26. Robustness: quality screen with and without the size filter.

### Results (2022-Q1 → 2026-Q3, 19 quarters)
| Strategy | CAGR | Volatility | Max drawdown | 2022 | 2023–24 | 2025–26 |
|---|---|---|---|---|---|---|
| SPY | 12.0% | 15.5% | −20.2% | −18.2% | +57.6% | +32.7% |
| Universe, equal-weight | 8.9% | 18.3% | −20.0% | −21.6% | +38.7% | +38.0% |
| Large caps (top 20%) | **14.6%** | 21.2% | −21.7% | −21.4% | +65.2% | +47.2% |
| Cheapest 20% EBIT/EV | 6.5% | 17.3% | −21.7% | −23.5% | +38.9% | +26.7% |
| Magic Formula | 8.7% | 18.5% | −19.4% | −23.4% | +45.0% | +33.6% |
| Quality screen *(in-sample)* | 13.7% | 16.9% | **−15.7%** | **−10.4%** | +35.3% | **+51.5%** |
| Quality screen, no size *(in-sample)* | 11.8% | 17.4% | −18.2% | −15.4% | +34.8% | +48.7% |
| LightGBM top 20% *(OOS, 2023-09 →)* | 16.5%* | 13.6% | −8.0% | – | – | +34.8% |

\* Same window (2023-09 → 2026-09): SPY 19.6%, universe 17.1%, large caps 25.6%, quality screen 20.9%. LightGBM lagged them all.

**Takeaways**
1. **Size again:** large caps returned the most, and cap-weighted SPY beat the equal-weight universe. Consistent with Phases 4–5, and with 2022–26 being a mega-cap era.
2. **The quality screen had the best risk profile:** close to large caps in return, much lower drawdown, and it lost only ~10% in 2022 vs ~18–22% for the others. But its thresholds were picked from this same data, so this is an upper bound, not a forecast. Without the size filter it still beat the universe (11.8% vs 8.9%), so it's not only a size effect.
3. **Buying the very cheapest was the worst rule** (6.5%), and Magic Formula only matched the universe. Consistent with Phase 4: avoiding losses mattered more than buying the cheapest.
4. **The OOS ML model did not add value** over simple rules or the index.

**Caveats:** 19 quarters, one regime; the quality screen is in-sample; the free-tier universe lacks many mega-caps that drove SPY; costs are a flat approximation.

## Phase 7: Summarize insights
- [x] Write up the findings: which factors matter for 1-year returns, how strong, how stable, and where the classical analysis and ML agree or disagree. → [FINDINGS.md](FINDINGS.md)
- [x] Visual version with charts: `docs/findings.html`, rebuilt from `results/` by `python -m src.report` (template in `docs/findings_template.html`).
- [ ] Optional: a quarterly refresh script that updates data after each reporting season and shows the current ranking.

---

## Open decisions
1. ~~**Goal**~~ — decided: fun/exploratory, focused on insight into long-term returns.
2. ~~**Frequency**~~ — decided: quarterly, matching company reporting.
3. ~~**Universe / data source**~~ — decided: free SimFin fundamentals (~1,100–1,300 companies/year, 2021–2025) + yfinance prices.
4. **Longer history later?** If results look interesting, SimFin's paid tier (back to ~2000) would allow testing whether factors hold across several market cycles.
5. **Markets:** US only, or Swedish/European stocks later? SimFin's coverage outside the US is limited.

## Known pitfalls
- **Look-ahead bias:** always align fundamentals by publish date, never by fiscal period end.
- **Survivorship bias:** a ticker list chosen today favors companies that survived and grew. Use a universe defined per date. Check whether the free SimFin data includes delisted companies; if not, note it as a bias.
- **Short sample:** 5 years is one market regime. A factor that "works" here (e.g. momentum during the AI rally) may just reflect this period. Report findings as "in 2020–2025" and not as general truths.
- **Overfitting:** many factors × many models × one history. Keep a final hold-out period that is only touched once.
