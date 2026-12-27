"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Cells: precision (fp, absmean ternary), 10 seeds each, SVHN test accuracy in %, 30 epochs. A diverged run is scored 10.0 (chance) and counted.
Delta = mean acc of the ternary network minus mean acc of the dense network (negative = ternary penalty).
Confirmatory (one contrast): equivalence of Delta to zero within +-1.0 pp (the margin of E000007) by two one-sided Welch tests (TOST); H1 = shown at alpha 0.05.
Exploratory (uncorrected): the 90% interval read against a +-0.5 pp margin, 95% interval, per-seed spread, train accuracy on 5000 training images, seconds per run, selected configurations, diverged runs."""
import json, math
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SP = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
ARMS, LN = SP["precisions"], SP["lengths"][0]
MARGIN = 1.0


def cell(arm, field="acc"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[field] for p in sorted((RES / "final").glob(f"{arm}_e{LN}_seed*.json"))], dtype=float)


def welch(a, b, margin):
    est = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb); df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t95, t90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
    p_low = float(1 - stats.t.cdf((est + margin) / se, df)); p_up = float(stats.t.cdf((est - margin) / se, df))
    return {"est": float(est), "ci95": [float(est - t95 * se), float(est + t95 * se)], "ci90": [float(est - t90 * se), float(est + t90 * se)], "df": float(df), "p_tost": max(p_low, p_up)}


def main():
    out = {"cells": {}}
    L = ["SVHN test accuracy (%), mean +- std over 10 seeds; train accuracy (%) on 5000 training images; seconds per run", "",
         "| Precision | Test acc. | min / max | Train acc. | Train s / run | Diverged | Tuning best val / median val |", "|---|---|---|---|---|---|---|"]
    for a in ARMS:
        t = cell(a); tr = cell(a, "train_acc"); sec = cell(a, "train_seconds"); dv = int(cell(a, "diverged").sum())
        cfg = yaml.safe_load(open(ROOT / "configs" / f"best_{a}_e{LN}.yaml", encoding="utf-8"))
        out["cells"][a] = {"mean": float(t.mean()), "std": float(t.std(ddof=1)), "min": float(t.min()), "max": float(t.max()), "train_acc": float(tr.mean()), "seconds": float(sec.mean()), "diverged": dv, "lr": cfg["lr"], "weight_decay": cfg["weight_decay"]}
        L.append(f"| {a} | {t.mean():.2f} +- {t.std(ddof=1):.2f} | {t.min():.2f} / {t.max():.2f} | {tr.mean():.2f} | {sec.mean():.0f} | {dv} | {cfg['val_acc']:.2f} / {cfg['median_val_acc']:.2f} |")
    r = welch(cell("absmean"), cell("fp"), MARGIN)
    eq1 = bool(r["p_tost"] < 0.05); eq05 = bool(r["ci90"][0] > -0.5 and r["ci90"][1] < 0.5)
    out["delta"] = {**r, "equiv_1pp": eq1, "ci90_inside_0.5pp": eq05}; out["h1"] = eq1
    L += ["", "Ternary minus dense (pp)", "", "| Contrast | Estimate [95% CI] | 90% CI | TOST p (margin 1.0 pp) | Equivalent within +-1.0 pp? | 90% CI inside +-0.5 pp? (exploratory) |", "|---|---|---|---|---|---|",
          f"| ternary - dense | {r['est']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | [{r['ci90'][0]:+.2f}, {r['ci90'][1]:+.2f}] | {r['p_tost']:.4g} | {'yes' if eq1 else 'no'} | {'yes' if eq05 else 'no'} |",
          "", "H1 (equivalence within +-1.0 pp shown by TOST at alpha 0.05): " + ("**supported**" if eq1 else "**not supported**")]
    (RES / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
