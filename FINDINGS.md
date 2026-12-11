# What mattered for stock returns? Findings, US 2021–2026

*Project summary, updated 2026-12-11 on the larger SimFin snapshot. Method details and all phase notes: [PLAN.md](PLAN.md). Tables: [results/](results/).*

## In short

Over 2021–2026, in the US, **profitable, reasonably priced companies with a normal balance sheet** did better than the average stock, and they fell much less in the 2022 downturn. The clearest signal was negative: **loss-makers, cash-burners and small companies** did badly. **Nothing beat the S&P 500**, which was carried by a handful of mega-caps. Machine learning found **no edge beyond ranking by size**.

So the useful insight is **"what to avoid"**, not "what to buy": small companies, loss-makers, companies burning cash, cash-rich companies with no earnings, and very high P/B.

---

## What was done

- **Data:** quarterly reports for ~3,650 US companies (a SimFin bulk snapshot covering reports from 2020-07 to 2025-05) and daily prices (yfinance; SimFin for delisted companies). Each quarter, only the reports that had *already been published* were used, so the analysis never "knew the future".
- **Universe:** ~1,300–1,500 companies per quarter with market cap ≥ $300M, excluding banks and other financials. Includes companies that were later delisted or acquired.
- **Measures:** 26 standard KPIs you can find on Börsdata: P/E, EV/EBIT, P/B, P/S, dividend yield, ROE, ROIC, margins, equity ratio (soliditet), net debt/EBITDA, quick ratio (kassalikviditet), growth, market cap, and so on.
- **Question:** which KPIs, measured at a quarter-end, predicted the **next 1-year return** relative to other companies at the same time?
- **Three angles:** each KPI on its own (Phase 4), ML models combining them (Phase 5), simple portfolio backtests (Phase 6).

*Earlier version:* the first run used SimFin's free tier (~1,900 companies, ~450–700 per quarter, many mega-caps missing). The tripled sample confirmed the "avoid" findings and overturned a few others; they're noted below.

---

## Findings

### 1. Loss-makers and cash-burners did worst
About a fifth of the universe had negative operating profit (EBIT) over the last 12 months. Their median return over the next year was **~11 percentage points below the median company**. Companies with negative free cash flow were ~7 points below. This is the most consistent result in the project: it shows up in every angle and every sub-period.

### 2. Profitable and reasonably priced beat both expensive and the very cheapest
Earnings-based valuation (E/P, EV/EBIT, EV/EBITDA) and profitability (ROE, ROA, ROIC, operating margin) were the strongest KPIs, with a 1-year IC of about 0.10–0.12. Both **survive the adjustment for size**.

Among profitable companies, the middle of the range did best: the 3rd and 4th quintiles by EV/EBIT returned ~5 points above the median, the very cheapest ~3 points, and the most expensive ~2 points *below*. "Fairly cheap" beat "cheapest".

### 3. Size mattered, but mainly as a penalty for small companies
Smaller companies did worse than larger ones in most quarters (IC 0.09, strongest at 2 years). The smallest fifth landed ~6 points below the median and the largest fifth ~5 points above. The model's penalty applies **below ~$1.5B market cap**. From ~$2.5B to ~$10B it's flat, and the bonus grows from there, largest for the mega-caps.

But the largest 20%, equal-weighted, still made less than the S&P 500 (10.6% vs 12.0% per year). The index's lead came from a few mega-caps, not from "large" in general.

### 4. P/B: cheap helped, very expensive hurt
The model learned a clean slope: P/B below ~1.5 got a bonus, and **P/B above ~5 or negative equity** got a clear penalty. On its own, P/B was weak (IC 0.05, not significant), and only a little stronger after adjusting for size (t ≈ 1.9). *(Changed: on the smaller free-tier sample P/B showed nothing.)* P/S had almost no effect.

### 5. Cash-rich balance sheets were a warning sign
- **Quick ratio (kassalikviditet):** best around 0.6–2. Below ~0.4 was mildly bad, and **above ~3 clearly bad**.
- **Net debt / equity:** a large net cash pile was the single most negative pattern in the model. Moderate to high debt was *not* penalised.
- **Equity ratio (soliditet):** higher was *worse* (IC −0.07, t ≈ −2.5). *(Changed: previously no effect.)*

All three describe the same companies: lots of cash or equity, little or no earnings, typically early-stage biotech and tech burning money. A strong balance sheet is not a good sign on its own; it depends on whether the company earns anything.

### 6. Weaker or less certain signals
- **Dividend yield:** steadily positive (IC 0.09, positive in 89% of quarters). Dividend payers (a third of the universe) beat non-payers by ~7 points at the median.
- **Growth:** EBIT and EPS growth were positive and stable (IC ~0.11). Revenue growth only mattered at the top: above ~25% got a bonus, and shrinking or flat revenue was penalised. EPS growth also helped over the next *quarter*.
- **Gross margin:** consistently *negative* (low gross margins did better). Almost certainly a sector effect: energy and other low-margin industries did very well in 2021–22. Not tested sector-neutral yet.
- **Share issuance:** companies that increased their share count did somewhat worse, mainly in 2021–22.

### 7. Machine learning didn't beat ranking by size
Ridge regression and LightGBM, trained only on past data and tested on later quarters (2022-12 → 2025-09), scored an out-of-sample IC of 0.08, slightly *below* simply ranking by market cap (0.09). All models worked in 2023–24 and turned negative in 2025: the patterns learned in 2021–22 stopped working. With ~20 quarters and one regime change, there isn't enough history for ML to learn anything robust.

### 8. Backtest (2022-Q1 → 2026-Q3, after costs)

| Strategy | Return/year | Worst drawdown | 2022 |
|---|---|---|---|
| S&P 500 (SPY) | **12.0%** | −20% | −18% |
| Largest 20% | 10.6% | −21% | −19% |
| Quality screen (below) ⚠️ | 8.7% | −19% | **−8%** |
| Magic Formula (cheap + high ROIC) | 8.5% | −18% | −12% |
| Cheapest 20% by EV/EBIT | 7.1% | −18% | −10% |
| All companies, equal-weight | 6.3% | −21% | −23% |
| ML model (2023-03 →) | 14.1%, vs 21.7% for SPY in the same window | −5% | – |

- **Nothing beat SPY.** In a mega-cap era, an equal-weighted portfolio of hundreds of stocks is a tough comparison against a cap-weighted index.
- **Every rule beat the average stock** (6.3%) by 0.8–2.4 points per year, and the value and quality rules lost **less than half as much in 2022**. The gain came from avoiding losers, not from picking winners.
- The ML portfolio lagged SPY, large caps and even the equal-weight universe over its window.

⚠️ The quality screen's thresholds were chosen *from the earlier, smaller sample*, so it isn't fully out of sample. On the larger sample it no longer stands out on return. Without the size filter it made 8.4%.

---

## A screening checklist based on the findings

These rules summarise what worked in 2021–2026 in the US. They were not tested out of sample, so treat them as **filters that remove companies**, not as a strategy that picks winners.

| Check | Avoid if |
|---|---|
| Operating profit (EBIT) | negative over the last 12 months |
| Free cash flow | negative over the last 12 months |
| Market cap (börsvärde) | below ~$1.5B (or the local equivalent) |
| P/B | above ~5, or negative equity |
| Quick ratio (kassalikviditet) | above ~3 (or below ~0.4) |
| Net cash | more than ~40% of equity, unless the company is clearly profitable |

What passes this filter isn't automatically a buy. It's what's left to analyse further.

---

## How reliable is this?

| Limitation | Why it matters |
|---|---|
| **Short period** (~18–21 quarters, 2020–2026) | One market regime: rate shock, then mega-cap/AI rally. Effects were 2–4× stronger in 2021–22 than 2023–25. |
| **Many KPIs tested** (26) | One or two "significant" results could be chance. |
| **Data gaps** | Banks and other financials are excluded. Fundamentals end with reports from mid-2025, so the last quarters rely on older reports. |
| **Rules fitted to the data** | The quality screen and thresholds are in-sample. |
| **US only** | Swedish/Nordic stocks may behave differently (smaller companies, different sector mix). |
| **Restated figures** | SimFin may store revised numbers, not exactly what was first reported. |

The findings that **agree across every angle** (single KPIs, ML shapes, backtest, both sub-periods, both data samples) are the most trustworthy: *avoid loss-makers, cash-burners and small companies; the very cheapest aren't the best; very high P/B is penalised.* Everything else is suggestive.

---

## Ideas for next steps
- **Longer history** (SimFin paid tier back to ~2000) to see whether the findings survive several market cycles. This is the single biggest improvement.
- **Sector-neutral KPIs** to separate "good company" from "good sector" (would settle the gross-margin question).
- **Momentum** (past 6–12 month return), which is freely available and one of the best-documented factors.
- **Swedish/Nordic stocks**, e.g. Börsdata's API, to test the checklist where it would actually be used.
- **Quarterly refresh** of the screen after each reporting season.

---

## Reproducing

```bash
python -m src.simfin_data --from-csv  # fundamentals from data/us-*-quarterly.csv (back up data/raw first)
python -m src.prices                  # yfinance prices (incremental)
python -m src.panel                   # point-in-time quarterly panel
python -m src.factors                 # KPIs
python -m src.analysis                # Phase 4: per-KPI analysis (add ret_fwd_1q / ret_fwd_8q for other horizons)
python -m src.models                  # Phase 5: walk-forward ML + SHAP
python -m src.backtest                # Phase 6: backtest
python -m src.report                  # docs/findings.html
```
