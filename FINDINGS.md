# What mattered for stock returns? Findings, US 2021–2026

*Project summary, 2026-12-10. Method details and all phase notes: [PLAN.md](PLAN.md). Tables: [results/](results/).*

## In short

Over 2021–2026, in the US, **large, profitable, not extremely expensive companies with a normal balance sheet** did best, and they fell much less in the 2022 downturn. **Buying the very cheapest stocks did worst.** Machine learning found **no edge beyond simple rules** in this short sample.

The useful insight is less "what to buy" and more **"what to avoid"**: small companies, loss-makers, companies burning cash, and very expensive stocks (high P/S or P/B).

---

## What was done

- **Data:** quarterly reports for ~1,900 US companies (SimFin, free tier) and daily prices (yfinance), 2021–2026. Each quarter, only the reports that had *already been published* were used, so the analysis never "knew the future".
- **Universe:** ~450–700 companies per quarter with market cap ≥ $300M, excluding banks/financials. Includes companies that were later delisted or acquired.
- **Measures:** 26 standard KPIs you can find on Börsdata: P/E, EV/EBIT, P/B, P/S, dividend yield, ROE, ROIC, margins, equity ratio, net debt/EBITDA, quick ratio, growth, market cap, and so on.
- **Question:** which KPIs, measured at a quarter-end, predicted the **next 1-year return** relative to other companies at the same time?
- **Four angles:** each KPI on its own (Phase 4), ML models combining them (Phase 5), simple portfolio backtests (Phase 6).

---

## Findings

### 1. Size was the strongest single factor
Larger companies beat smaller ones in almost every quarter. The smallest fifth landed ~9 percentage points below the median company over the next year; the largest fifth ~5 points above. The effect is mainly a **penalty below ~$1–1.5B market cap**; above that it's fairly flat.

*Caveat:* 2021–2026 was an era of mega-cap dominance. Historically, small caps have done better than large over long periods, so don't assume this persists.

### 2. Being profitable mattered more than being cheap
Valuation measures based on earnings (E/P, EV/EBIT, EV/EBITDA, P/FCF) predicted returns, and the effect remained after accounting for size. But most of it came from one thing: **loss-making companies did badly** (~10 points below the median). Among profitable companies, the very cheapest were *not* the best; the "fairly cheap" group did slightly better.

In the backtest, buying the cheapest 20% by EV/EBIT was the **worst strategy** (6.5% per year vs 12% for the S&P 500).

### 3. Very expensive stocks were penalised; otherwise valuation mattered little
The ML model learned thresholds rather than "cheaper is always better":
- **P/S above ~6–9** and **P/B above ~4–5** (or negative equity) were clearly negative.
- Below those levels, the exact multiple mattered little.
- P/B on its own (the classic value measure) had no predictive power at all.

### 4. A "normal" balance sheet beat both extremes
- **Quick ratio (kassalikviditet):** best around 0.6–1.6. Very low (< 0.4) was bad, and *very high* (> 3) was also bad. Those are typically cash-rich companies burning money (e.g. early-stage biotech).
- **Net debt:** a large net cash pile relative to equity was negative (same profile); moderate debt was fine; very high net debt/EBITDA was mildly negative.
- **Equity ratio (soliditet)** on its own didn't matter.

### 5. Weaker or unclear signals
- **Dividend yield:** small but very consistent positive effect (positive in 81% of quarters).
- **Profitability** (ROE, ROIC, margins): positive, but much of it is the size effect in disguise.
- **Growth:** only very high revenue growth (> ~35%) got a bonus. EPS growth helped most over the next *quarter* (earnings momentum). Too little history to be confident.
- **Gross margin:** slightly negative overall, probably a sector effect (energy, with low gross margins, did very well in 2022). Not tested sector-neutral yet.

### 6. Machine learning didn't beat simple rules
Ridge regression and LightGBM, trained only on past data and tested on later quarters, did **worse than simply ranking by market cap**. They worked in 2023–24 and turned negative in 2025: the patterns learned in 2021–22 stopped working. With ~16 quarters of data and one regime change, there wasn't enough history for ML to learn anything robust.

### 7. Backtest (2022-Q1 → 2026-Q3, after costs)

| Strategy | Return/year | Worst drawdown | 2022 |
|---|---|---|---|
| S&P 500 (SPY) | 12.0% | −20% | −18% |
| All companies, equal-weight | 8.9% | −20% | −22% |
| Largest 20% | **14.6%** | −22% | −21% |
| Cheapest 20% by EV/EBIT | 6.5% | −22% | −24% |
| Magic Formula (cheap + high ROIC) | 8.7% | −19% | −23% |
| Quality screen (below) ⚠️ | 13.7% | **−16%** | **−10%** |
| ML model (2023-09 →) | lagged SPY and simple rules | | |

⚠️ The quality screen's thresholds were chosen *from this same data*, so its result is a best case, not a forecast. Without the size filter it still beat the equal-weight universe (11.8% vs 8.9%).

---

## A screening checklist based on the findings

These rules are a summary of what worked in 2021–2026 in the US. They were not tested out of sample, so treat them as **filters that remove companies**, not as a strategy that picks winners.

| Check | Avoid if |
|---|---|
| Market cap (börsvärde) | below ~$1.5B (or the local equivalent) |
| Operating profit (EBIT) | negative over the last 12 months |
| Free cash flow | negative over the last 12 months |
| P/S | above ~6 |
| P/B | above ~5, or negative equity |
| Quick ratio (kassalikviditet) | below ~0.5 or above ~3 |

What passes this filter isn't automatically a buy. It's what's left to analyse further.

---

## How reliable is this?

| Limitation | Why it matters |
|---|---|
| **Short period** (~16–19 quarters, 2021–2026) | One market regime: rate shock, then mega-cap/AI rally. Effects were 2–4× stronger in 2021–22 than 2023–25. |
| **Many KPIs tested** (26) | One or two "significant" results could be chance. |
| **Free data** | Many large caps (Microsoft, Walmart, Coca-Cola, …) and all banks are missing; coverage thins after 2024. |
| **Rules fitted to the same data** | The quality screen and thresholds are in-sample. |
| **US only** | Swedish/Nordic stocks may behave differently (smaller companies, different sector mix). |
| **Restated figures** | SimFin may store revised numbers, not exactly what was first reported. |

The findings that **agree across every angle** (single KPIs, ML shapes, backtest, both sub-periods) are the most trustworthy: *avoid small and loss-making companies; the very cheapest aren't the best; very expensive is penalised.* Everything else is suggestive.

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
python -m src.simfin_data   # SimFin download (only if data/raw is empty; back it up first)
python -m src.prices        # yfinance prices (incremental)
python -m src.panel         # point-in-time quarterly panel
python -m src.factors       # KPIs
python -m src.analysis      # Phase 4: per-KPI analysis (add ret_fwd_1q / ret_fwd_8q for other horizons)
python -m src.models        # Phase 5: walk-forward ML + SHAP
python -m src.backtest      # Phase 6: backtest
```
