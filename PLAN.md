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
- [ ] **Prices from yfinance** for the universe + SPY, 2019 → today (`src/prices.py`, incremental and rate-limit tolerant). SimFin prices fill in for tickers Yahoo lacks (mostly delisted). Cross-check a few tickers against `quarterly_prices.csv`.
- [ ] **Fundamentals.** Compute TTM (sum of the last 4 quarters) for flow items (revenue, earnings, cash flow) so seasonality doesn't distort ratios. Balance-sheet items use the latest quarter. Keep `Publish Date`.
- [ ] **Universe.** Companies with fundamentals + prices, filtered per quarter: market cap above a floor (e.g. $300M) and a minimum price (e.g. $5), to avoid micro-cap noise. Exclude the Financial Services sector (274 companies; their ratios aren't comparable). Market cap = price × shares from the latest published report.
- [x] **Sector info** available from `companies` + `industries`.

**Effective sample:** TTM needs 4 quarters, so factors start ~2021-Q4; yfinance prices to today mean even the latest reports get 1-year forward returns. Roughly **~16 quarter-end dates × ~700–1,000 companies (after filters) ≈ 12,000–15,000 rows.** Smaller than first hoped, but enough for IC analysis, quintile portfolios and small models.

## Phase 2: Point-in-time merge
- [ ] Use a **quarterly** grid: one row per ticker per quarter-end.
- [ ] For each ticker and quarter-end, take the **latest fundamentals published before that date**. A report for Q1 (period ending March 31) is typically published in late April/May, so at the June 30 snapshot the Q1 numbers are the most recent known. Use `pd.merge_asof` on `Publish Date`, plus a safety lag of a few days.
- [ ] Output one long panel, `date × ticker`, with prices, market cap and fundamentals.
- [ ] **Check:** pick 2–3 company/date combinations and verify by hand that only already-published figures are used.

## Phase 3: Factors (features)
| Group | Examples |
|---|---|
| Value | B/M, E/P, FCF yield, EV/EBIT |
| Quality / profitability | ROE, gross profit / assets, accruals |
| Investment / growth | asset growth, revenue growth |
| Momentum | past 4-quarter return, past 1-quarter return |
| Risk | 4-quarter (or daily-based 12-month) volatility, beta |
| Size | log(market cap) |

- [ ] Fundamentals-only factors are computed from SimFin; momentum, volatility, beta and market cap come from the SimFin price data (which goes back further than 2020, so momentum is available from the start).
- [ ] Note: TTM and year-over-year growth need 4–8 prior quarters, which eats into the 5-year window. TTM-based factors start ~2021-Q2; YoY growth factors start ~2021-Q2 (vs. TTM) or ~2022-Q2 (TTM vs. prior TTM). Keep the factor set lean enough that the sample doesn't shrink too much.
- [ ] Process each factor cross-sectionally per date: winsorize at 1/99%, compute z-scores or ranks, and optionally neutralize by sector.
- [ ] Handle missing values explicitly (for example, fill with the sector median plus a missing flag).

## Phase 4: Target and classical baseline
- [ ] **Target:** long-term forward return. Primary: the **next 4 quarters (1 year)**. Compare with 1 quarter (more dates) and 8 quarters (very few dates in a 5-year sample; treat as indicative only) to see which factors matter at which horizon. Express it as a cross-sectional rank or as excess return over the universe average.
- [ ] Note: with a 4-quarter target, consecutive rows overlap in time, so their errors are correlated. Use Newey-West standard errors (or non-overlapping samples) when judging significance.
- [ ] **Baseline analysis before any ML:**
  - Information coefficient (Spearman correlation between each factor and future returns), quarter by quarter.
  - Quintile portfolios per factor: is the return spread between the top and bottom quintile monotonic?
  - Fama-MacBeth regressions.
  - Sanity check: value and momentum returns should correlate with Fama-French factors from Ken French's data library.

## Phase 5: ML models
- [ ] **Validation:** walk-forward only with an expanding training window, testing one quarter at a time, and an embargo gap of 4 quarters to match the 1-year target. Never use random k-fold on time series. With ~17 dates this leaves only ~5–8 out-of-sample test quarters, so the ML results are noisy: lean on the cross-section (thousands of companies per date) and compare against the classical baseline rather than reading too much into one number.
- [ ] **Models, in order:** linear (Ridge) → gradient boosting (LightGBM). Keep them small and regularized: quarterly data gives limited observations, so a neural network is unlikely to add anything.
- [ ] **Interpretation (the main deliverable):** SHAP values and feature importance. Which factors does the model actually use? Are the relationships linear or threshold-like (e.g. "only very high debt hurts")? Do the important factors change over time or across sectors?
- [ ] **Evaluate on:** out-of-sample IC and portfolio results, not R².

## Phase 6: Simple backtest (as a sanity check)
- [ ] Turn the model's ranking into a simple portfolio: long top quintile, equal-weight, rebalanced quarterly, held for a year.
- [ ] Compare against an equal-weight universe and SPY: annual return, volatility, max drawdown.
- [ ] Check robustness across sub-periods (e.g. 2021–22 rate shock vs. 2023–25 rally) and after removing the largest stocks.
- [ ] This is to confirm that the insights hold up, not to optimize a strategy.

## Phase 7: Summarize insights
- [ ] Write up the findings: which factors matter for 1-year returns, how strong, how stable, and where the classical analysis and ML agree or disagree.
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
