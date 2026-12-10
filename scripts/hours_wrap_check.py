"""Descriptive check for wrap-around of the `hours` field (pre-registered, section 5).

Under the dataset author's parser (``re.findall(r"([\\d.]+) hrs on record")``) a card showing
"1,234.5 hrs on record" is stored as 234.5: values >= 1,000 h wrap into [0, 1000) instead of
being capped. This script reports distributions that distinguish a cap, a truncation and a wrap:

* 10-hour bin shares over [0, 1000) for Dota 2, CS:GO, TF2 and all other games pooled;
* exact-0.0 rows, rows in [0, 1) and rows in [500, 1000);
* the 0.1-hour cells at 999.0-1000.0 (a cap would pile up at 1000.0);
* the same summaries by review year for the heavy games (older reviews have had longer to pass 1,000 h).

It makes no claim by itself; the expected signature of wrapping is an excess of low and mid values
for the heavy games that grows with review age, rather than a cliff or a spike at the top.

Usage:
    python scripts/hours_wrap_check.py --recs /content/drive/MyDrive/steamRS/recommendations.csv --out hours_wrap
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HEAVY = {570: "Dota 2", 730: "Counter-Strike: GO", 440: "Team Fortress 2"}
EDGES = np.arange(0, 1010, 10.0)


def summarise(h: np.ndarray) -> dict[str, Any]:
    n = len(h)
    counts, _ = np.histogram(h, bins=EDGES)
    return {"rows": int(n), "share_eq_0": float((h == 0).mean()), "share_lt_1h": float((h < 1).mean()),
            "share_lt_10h": float((h < 10).mean()), "share_500_1000": float(((h >= 500) & (h < 1000)).mean()),
            "share_900_1000": float(((h >= 900) & (h < 1000)).mean()), "share_ge_1000": float((h >= 1000).mean()),
            "median": float(np.median(h)) if n else None,
            "bin10_shares": (counts / max(n, 1)).round(7).tolist()}


def top_cells(h: np.ndarray) -> dict[str, int]:
    """Row counts in 0.1-hour cells from 999.0 to 1000.0 (inclusive)."""
    r = np.round(h, 1)
    return {f"{v:.1f}": int((r == round(v, 1)).sum()) for v in np.arange(999.0, 1000.05, 0.1)}


def run(recs_path: str) -> dict[str, Any]:
    df = pd.read_csv(recs_path, usecols=["app_id", "date", "hours"], dtype={"app_id": "int64", "hours": "float64"})
    df["year"] = pd.to_datetime(df["date"]).dt.year
    h = df["hours"].to_numpy()
    heavy = df["app_id"].isin(list(HEAVY)).to_numpy()
    out: dict[str, Any] = {"bin_edges_hours": EDGES.tolist(), "all_rows": summarise(h),
                           "top_cells_all_rows": top_cells(h), "groups": {}, "heavy_by_year": {},
                           "other_by_year": {}}
    for app, name in HEAVY.items():
        out["groups"][name] = summarise(df.loc[df["app_id"] == app, "hours"].to_numpy())
    out["groups"]["Three heavy games pooled"] = summarise(h[heavy])
    out["groups"]["All other games"] = summarise(h[~heavy])
    for y, g in df[heavy].groupby("year"):
        s = summarise(g["hours"].to_numpy())
        s.pop("bin10_shares")
        out["heavy_by_year"][int(y)] = s
    for y, g in df[~heavy].groupby("year"):
        s = summarise(g["hours"].to_numpy())
        s.pop("bin10_shares")
        out["other_by_year"][int(y)] = s
    return out


def plot(rep: dict[str, Any], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mids = (np.asarray(rep["bin_edges_hours"][:-1]) + 5)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    styles = {"Three heavy games pooled": ("#c0392b", "-"), "All other games": ("#2c3e50", "-")}
    for name, (col, ls) in styles.items():
        ax.plot(mids, rep["groups"][name]["bin10_shares"], color=col, ls=ls, lw=1.6, label=name)
    ax.set_yscale("log")
    ax.set_xlabel("Recorded hours (10-hour bins)")
    ax.set_ylabel("Share of the group's reviews")
    ax.set_xlim(0, 1000)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def markdown(rep: dict[str, Any]) -> str:
    lines = ["# Hours wrap check", "", "| Group | rows | =0 h | <1 h | <10 h | 500-1000 h | 900-1000 h | >=1000 h | median |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, s in rep["groups"].items():
        lines.append(f"| {name} | {s['rows']:,} | {100*s['share_eq_0']:.2f}% | {100*s['share_lt_1h']:.2f}% | "
                     f"{100*s['share_lt_10h']:.2f}% | {100*s['share_500_1000']:.2f}% | {100*s['share_900_1000']:.2f}% | "
                     f"{100*s['share_ge_1000']:.3f}% | {s['median']:.1f} |")
    lines += ["", "## Heavy games by review year", "", "| Year | rows | <1 h | <10 h | 500-1000 h | median |",
              "|---|---|---|---|---|---|"]
    for y, s in rep["heavy_by_year"].items():
        lines.append(f"| {y} | {s['rows']:,} | {100*s['share_lt_1h']:.2f}% | {100*s['share_lt_10h']:.2f}% | "
                     f"{100*s['share_500_1000']:.2f}% | {s['median']:.1f} |")
    lines += ["", "## 0.1-hour cells 999.0-1000.0 (all rows)", "",
              ", ".join(f"{k}: {v}" for k, v in rep["top_cells_all_rows"].items())]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recs", required=True)
    ap.add_argument("--out", required=True, help="output prefix (.json, .md, .png)")
    args = ap.parse_args()
    rep = run(args.recs)
    Path(args.out + ".json").write_text(json.dumps(rep, indent=2))
    Path(args.out + ".md").write_text(markdown(rep))
    plot(rep, Path(args.out + ".png"))
    print(markdown(rep))


if __name__ == "__main__":
    main()
