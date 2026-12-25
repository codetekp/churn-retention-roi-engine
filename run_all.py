"""End-to-end pipeline:  load/clean -> features -> split -> benchmark -> ROI sweep -> pytest -> summary.

Usage (Windows):
    .venv\\Scripts\\python run_all.py              # real Kaggle CSV if present, else synthetic
    .venv\\Scripts\\python run_all.py --synthetic  # force synthetic data
    .venv\\Scripts\\python run_all.py --skip-tests
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import sys
import time

import joblib
import pandas as pd
from tabulate import tabulate

from src.config import MODEL_DIR, OUTPUT_DIR, ROOT
from src.data import clean, load_raw
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, add_features, split_data
from src.roi import Assumptions, best_threshold, compare_strategies, sensitivity, threshold_sweep
from src.train import benchmark, forest_importances, logistic_coefficients

log = logging.getLogger("run_all")


def run_roi(results: dict, y_train, y_test) -> dict:
    """Pick each model's threshold on out-of-fold train predictions, then score it on test."""
    roi = {}
    for key, r in results.items():
        oof_sweep = threshold_sweep(y_train, r["oof"])
        t_opt = best_threshold(oof_sweep)
        roi[key] = {
            "threshold": t_opt,
            "oof_sweep": oof_sweep,
            "test_sweep": threshold_sweep(y_test, r["p_test"]),
            "strategies": compare_strategies(y_test, r["p_test"], t_opt),
            "sensitivity": sensitivity(y_train, r["oof"], y_test, r["p_test"]),
        }
        log.info("%s | ROI threshold (from OOF) = %.2f", r["name"], t_opt)
    return roi


def benchmark_table(results: dict) -> pd.DataFrame:
    rows = []
    for r in results.values():
        rows.append({
            "model": r["name"],
            "cv_roc_auc": r["cv_mean"]["roc_auc"], "cv_roc_auc_std": r["cv_std"]["roc_auc"],
            "cv_pr_auc": r["cv_mean"]["pr_auc"],
            "test_roc_auc": r["test"]["roc_auc"], "test_pr_auc": r["test"]["pr_auc"],
            "test_recall": r["test"]["recall"], "test_precision": r["test"]["precision"],
            "test_f1": r["test"]["f1"],
            "train_roc_auc": r["train"]["roc_auc"], "overfit_gap_auc": r["overfit_gap_auc"],
            "latency_ms_per_1k": r["latency"]["batch_ms_per_1k"],
            "latency_ms_single": r["latency"]["single_ms"],
        })
    return pd.DataFrame(rows)


def save_artifacts(report, source, results, roi, best_key, bench, X_train, y_test) -> dict:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for key, r in results.items():
        joblib.dump(r["model"], MODEL_DIR / f"{key}.joblib")

    bench.to_csv(OUTPUT_DIR / "benchmark.csv", index=False)
    logistic_coefficients(results["logistic_regression"]["model"]).to_csv(
        OUTPUT_DIR / "lr_coefficients.csv", index=False)
    forest_importances(results["random_forest"]["model"]).to_csv(
        OUTPUT_DIR / "rf_importances.csv", index=False)
    pd.DataFrame({"y_true": y_test.to_numpy(),
                  **{f"p_{k}": r["p_test"] for k, r in results.items()}}
                 ).to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    sweeps, strategies, sens = [], [], []
    for key, d in roi.items():
        sweeps.append(d["oof_sweep"].assign(model=key, split="oof_train"))
        sweeps.append(d["test_sweep"].assign(model=key, split="test"))
        strategies.append(d["strategies"].assign(model=key))
        sens.append(d["sensitivity"].assign(model=key))
    pd.concat(sweeps).to_csv(OUTPUT_DIR / "roi_sweep.csv", index=False)
    pd.concat(strategies).to_csv(OUTPUT_DIR / "roi_strategies.csv", index=False)
    pd.concat(sens).to_csv(OUTPUT_DIR / "roi_sensitivity.csv", index=False)

    # A "typical customer" (train medians / modes) for the dashboard calculator defaults.
    typical = {**X_train[NUMERIC_FEATURES].median().to_dict(),
               **X_train[CATEGORICAL_FEATURES].mode().iloc[0].to_dict()}
    (OUTPUT_DIR / "typical_customer.json").write_text(json.dumps(typical, indent=2, default=float))

    a = Assumptions()
    metrics = {
        "data_source": source,
        "cleaning": {k: v for k, v in report.items()},
        "n_train": int(len(X_train)), "n_test": int(len(y_test)),
        "best_model": best_key,
        "assumptions": {"offer_cost": a.offer_cost, "saved_ltv": a.saved_ltv,
                        "acceptance_rate": a.acceptance_rate,
                        "break_even_precision": a.break_even_precision},
        "rf_depth_search": results["random_forest"]["depth_search"],
        "rf_max_depth": results["random_forest"]["max_depth"],
        "models": {k: {"name": r["name"], "cv_mean": r["cv_mean"], "cv_std": r["cv_std"],
                       "train": r["train"], "test": r["test"],
                       "overfit_gap_auc": r["overfit_gap_auc"], "latency": r["latency"],
                       "roi_threshold": roi[k]["threshold"],
                       "strategies": roi[k]["strategies"].to_dict(orient="records"),
                       "sensitivity": roi[k]["sensitivity"].to_dict(orient="records")}
                   for k, r in results.items()},
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    return metrics


def run_tests() -> tuple[bool, str]:
    log.info("Running pytest ...")
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT,
                          capture_output=True, text=True)
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    summary = lines[-1] if lines else "no pytest output"
    if proc.returncode != 0:
        print(proc.stdout[-4000:], proc.stderr[-2000:])
    return proc.returncode == 0, re.sub(r"=+", "", summary).strip()


def print_summary(metrics, bench, roi, best_key, lr_top, tests, elapsed) -> None:
    c = metrics["cleaning"]
    best = metrics["models"][best_key]
    strat = roi[best_key]["strategies"]
    default, optimized = strat.iloc[1], strat.iloc[2]

    bar = "=" * 78
    print(f"\n{bar}\n  CUSTOMER CHURN & RETENTION ROI ENGINE - FINAL METRICS\n{bar}")
    print(f"Data      : {metrics['data_source']} | {c['rows_out']:,} rows | churn rate "
          f"{c['churn_rate']:.1%} | train {metrics['n_train']:,} / test {metrics['n_test']:,}")
    print(f"Cleaning  : {c['totalcharges_blank_to_nan']} blank TotalCharges -> NaN, "
          f"{c['duplicate_ids_dropped']} duplicate IDs dropped, missing left for imputer: "
          f"{c['missing_after_clean']}")

    show = bench[["model", "cv_roc_auc", "test_roc_auc", "test_pr_auc", "test_recall",
                  "test_precision", "test_f1", "overfit_gap_auc", "latency_ms_single"]]
    show.columns = ["Model", "CV AUC", "Test AUC", "PR-AUC", "Recall", "Precision", "F1",
                    "AUC gap", "ms/cust"]
    print("\nModel benchmark (CV = 5-fold on train; metrics at 0.50 cutoff on held-out test)")
    print(tabulate(show, headers="keys", tablefmt="github", showindex=False, floatfmt=".3f"))

    s = strat[["strategy", "targeted", "churners_caught", "recall", "precision",
               "net_profit", "lift_vs_default_pct"]].copy()
    s.columns = ["Strategy", "Targeted", "Caught", "Recall", "Precision", "Net $", "Lift vs 0.50"]
    print(f"\nRetention ROI on test ({best['name']}; $50 offer, $450 LTV, 40% acceptance; "
          f"threshold tuned on OOF train)")
    print(tabulate(s, headers="keys", tablefmt="github", showindex=False,
                   floatfmt=("", ".0f", ".0f", ".1%", ".1%", ",.0f", "+.1f")))

    sens = roi[best_key]["sensitivity"][["offer_cost", "break_even_precision", "roi_threshold",
                                         "net_default_050", "net_roi_optimized", "lift_pct"]].copy()
    sens.columns = ["Offer $", "Break-even prec.", "Tuned thr.", "Net @0.50", "Net tuned", "Lift %"]
    print("\nSensitivity: offer cost vs tuned threshold (OOF-tuned, scored on test)")
    print(tabulate(sens, headers="keys", tablefmt="github", showindex=False,
                   floatfmt=(".0f", ".1%", ".2f", ",.0f", ",.0f", "+.1f")))

    print("\nTop churn drivers (Logistic Regression coefficients, standardized / one-hot)")
    print("  raises churn : " + ", ".join(lr_top.head(3)["feature"]))
    print("  lowers churn : " + ", ".join(lr_top.tail(3)["feature"].iloc[::-1]))
    print("  note: coefficients are conditional on the other features; correlated inputs "
          "(tenure, tenure_bucket, TotalCharges, services) share credit")
    print(f"\nTests     : {'PASS' if tests[0] else 'FAIL'} - {tests[1]}")
    print(f"Runtime   : {elapsed:.1f}s | artifacts in outputs/")

    def usd(x):
        return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"

    blanket = strat.iloc[3]
    sens_df = roi[best_key]["sensitivity"]
    swing = sens_df.loc[sens_df["gain_usd"].idxmax()]  # where threshold tuning matters most
    n_tests = tests[1].split(" passed")[0] if "passed" in tests[1] else "the"
    print(f"\nCV-ready bullets\n{'-' * 16}")
    print(f"- Built a leakage-safe scikit-learn churn pipeline on {c['rows_out']:,} customers; "
          f"{best['name'].split(' (')[0]} reached {best['test']['roc_auc']:.3f} test ROC-AUC / "
          f"{best['test']['pr_auc']:.3f} PR-AUC (5-fold CV {best['cv_mean']['roc_auc']:.3f}), "
          f"catching {optimized['recall']:.0%} of churners.")
    lift = optimized["lift_vs_default_pct"]
    if abs(lift) < 3:
        vs_default = f"roughly matched the 0.50 default ({lift:+.1f}%)"
    else:
        vs_default = f"{'beat' if lift > 0 else 'trailed'} the 0.50 default by {abs(lift):.1f}%"
    print(f"- Converted churn scores into a profit-based retention policy: "
          f"{usd(optimized['net_profit'])} net on {metrics['n_test']:,} held-out customers vs "
          f"{usd(blanket['net_profit'])} for blanket offers; the OOF-tuned threshold {vs_default} "
          f"at $50/offer, and at ${swing['offer_cost']:.0f}/offer turns "
          f"{usd(swing['net_default_050'])} into {usd(swing['net_roi_optimized'])}.")
    print(f"- Shipped {n_tests} pytest checks (leakage, data quality, reproducibility, ROI) "
          f"and a Streamlit risk & offer calculator.")
    print(bar)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="force synthetic data")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s | %(name)-9s | %(message)s")
    start = time.perf_counter()

    df_raw, source = load_raw(force_synthetic=args.synthetic)
    df, report = clean(df_raw)
    df = add_features(df)
    X_train, X_test, y_train, y_test = split_data(df)
    log.info("Split: train=%d test=%d | churn train=%.3f test=%.3f",
             len(X_train), len(X_test), y_train.mean(), y_test.mean())

    results = benchmark(X_train, y_train, X_test, y_test)
    roi = run_roi(results, y_train, y_test)
    best_key = max(results, key=lambda k: results[k]["cv_mean"]["pr_auc"])  # chosen on CV, not test
    bench = benchmark_table(results)
    metrics = save_artifacts(report, source, results, roi, best_key, bench, X_train, y_test)
    lr_coefs = logistic_coefficients(results["logistic_regression"]["model"])

    tests = (True, "skipped") if args.skip_tests else run_tests()
    print_summary(metrics, bench, roi, best_key, lr_coefs, tests, time.perf_counter() - start)
    if not tests[0]:
        sys.exit(1)


if __name__ == "__main__":
    main()
