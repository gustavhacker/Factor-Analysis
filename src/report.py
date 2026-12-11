"""Build the visual findings page from the results CSVs.

Reads results/ (Phases 4-6), embeds the numbers as JSON in
docs/findings_template.html and writes docs/findings.html.

Run from the project root (after src.analysis, src.models, src.backtest):
    python -m src.report
"""
import json
import math

import pandas as pd

from src.config import ROOT

RES = ROOT / "results"
TEMPLATE = ROOT / "docs" / "findings_template.html"
OUT = ROOT / "docs" / "findings.html"

STRATEGIES = {  # key -> display name, in table order
    "SPY": "S&P 500 (SPY)",
    "large_caps": "Largest 20% by market cap",
    "quality_screen": "Quality screen (in-sample)",
    "magic_formula": "Magic Formula",
    "quality_no_size": "Quality screen without size filter (in-sample)",
    "value_ebit_ev": "Cheapest 20% by EV/EBIT",
    "universe_ew": "All companies, equal-weight",
    "lightgbm_top20": "LightGBM top 20% (out-of-sample, from 2023-03)",
}

SHAPES = [  # kpi, title, how to turn the decile median into a label
    ("log_market_cap", "Market cap (börsvärde)", "mcap"),
    ("ebit_ev", "EV/EBIT", "inv_loss"),
    ("net_debt_equity", "Net debt / equity (skuldsättningsgrad)", "num"),
    ("book_yield", "P/B", "inv_neg"),
    ("quick_ratio", "Quick ratio (kassalikviditet)", "num"),
    ("revenue_growth", "Revenue growth (omsättningstillväxt)", "pct"),
]


def _label(v: float, kind: str) -> str:
    if kind == "mcap":
        b = math.exp(v) / 1e9
        return f"${b:.1f}B" if b < 10 else f"${b:.0f}B"
    if kind == "inv_loss":
        return "loss" if v <= 0 else f"{1 / v:.0f}"
    if kind == "inv_neg":
        return "neg." if v <= 0 else f"{1 / v:.1f}"
    if kind == "inv":
        return f"{1 / v:.1f}" if v > 0 else "n/a"
    if kind == "pct":
        return f"{v * 100:.0f}%"
    return f"{v:.1f}"


def build_data() -> dict:
    q = pd.read_csv(RES / "backtest" / "quarterly_returns.csv", index_col=0, parse_dates=True)
    cols = [c for c in q.columns if c != "lightgbm_top20"]
    growth = (1 + q[cols]).cumprod() * 100
    start = growth.index[0] - pd.offsets.QuarterEnd(1)
    growth.loc[start] = 100.0
    growth = growth.sort_index().round(1)

    full = pd.read_csv(RES / "backtest" / "summary_full_period.csv", index_col=0)
    sub = pd.read_csv(RES / "backtest" / "sub_periods.csv", index_col=0)
    table = []
    for k, name in STRATEGIES.items():
        r, s = full.loc[k], sub.loc[k]
        table.append({"key": k, "name": name, "cagr": r.cagr, "vol": r.volatility,
                      "mdd": r.max_drawdown_q, "p22": s.iloc[0], "p2324": s.iloc[1],
                      "p2526": s.iloc[2], "start": r.start})

    ic = pd.read_csv(RES / "ret_fwd_4q" / "kpi_summary.csv")
    ic_rows = [{"kpi": r.kpi, "label": r.label, "ic": r.mean_ic, "t": r.t_stat_nw,
                "ic_sa": None if pd.isna(r.ic_size_adj) else r.ic_size_adj, "hit": r.hit_rate}
               for r in ic.itertuples()]

    sh = pd.read_csv(RES / "ml" / "shap_shapes.csv")
    shapes = []
    for kpi, title, kind in SHAPES:
        g = sh[(sh.kpi == kpi) & (sh.decile != "missing")].copy()
        g["d"] = g.decile.astype(int)
        g = g.sort_values("d")
        shapes.append({"kpi": kpi, "title": title,
                       "bars": [{"v": round(r.avg_shap * 100, 2), "x": _label(r.kpi_median, kind)}
                                for r in g.itertuples()]})

    oos = pd.read_csv(RES / "ml" / "oos_ic_by_date.csv", parse_dates=["date"])
    mets = pd.read_csv(RES / "ml" / "oos_metrics.csv", index_col=0)

    return {
        "growth": {"dates": [d.strftime("%Y-%m-%d") for d in growth.index],
                   "series": {c: growth[c].tolist() for c in cols}},
        "table": table,
        "ic": ic_rows,
        "shapes": shapes,
        "oos": {"dates": [d.strftime("%Y-%m-%d") for d in oos.date],
                "size_only": oos.size_only.round(3).tolist(),
                "lightgbm": oos.lightgbm.round(3).tolist(),
                "metrics": {m: {"ic": mets.loc[m, "oos_mean_ic"], "t": mets.loc[m, "t_stat_nw"]}
                            for m in mets.index}},
    }


def main() -> None:
    data = build_data()
    html = TEMPLATE.read_text(encoding="utf-8")
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    OUT.write_text(html.replace("/*__DATA__*/null", blob), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
