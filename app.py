"""Streamlit dashboard:  .venv\\Scripts\\streamlit run app.py   (run run_all.py first)."""
import json

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import MODEL_DIR, OUTPUT_DIR
from src.features import NUMERIC_FEATURES, add_features, pretty_name

st.set_page_config(page_title="Churn & Retention ROI Engine", layout="wide")
RED, BLUE, GREY = "#d1495b", "#2e86ab", "#8d99ae"
MODEL_LABELS = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest"}


@st.cache_data
def load_outputs():
    files = ["benchmark", "lr_coefficients", "rf_importances", "test_predictions",
             "roi_sweep", "roi_strategies", "roi_sensitivity"]
    data = {f: pd.read_csv(OUTPUT_DIR / f"{f}.csv") for f in files}
    data["metrics"] = json.loads((OUTPUT_DIR / "metrics.json").read_text())
    data["typical"] = json.loads((OUTPUT_DIR / "typical_customer.json").read_text())
    return data


@st.cache_resource
def load_model(key):
    return joblib.load(MODEL_DIR / f"{key}.joblib")


if not (OUTPUT_DIR / "metrics.json").exists():
    st.error("No results yet. Run `.venv\\Scripts\\python run_all.py` first.")
    st.stop()

D = load_outputs()
M = D["metrics"]
best = M["best_model"]

st.title("Customer Churn & Retention ROI Engine")
st.caption(f"Data: {M['data_source']} · {M['cleaning']['rows_out']:,} customers · "
           f"churn rate {M['cleaning']['churn_rate']:.1%} · test set {M['n_test']:,} customers")

tab1, tab2 = st.tabs(["Model & ROI Benchmark", "Customer Risk & Offer Calculator"])

# =========================================================================== TAB 1
with tab1:
    bm = M["models"][best]
    opt = next(s for s in bm["strategies"] if s["strategy"].startswith("ROI-Optimized"))
    default = next(s for s in bm["strategies"] if s["strategy"].startswith("Default"))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Test ROC-AUC ({MODEL_LABELS[best]})", f"{bm['test']['roc_auc']:.3f}")
    c2.metric("Test PR-AUC", f"{bm['test']['pr_auc']:.3f}",
              help=f"Random baseline = churn rate ≈ {M['cleaning']['churn_rate']:.3f}")
    c3.metric("ROI threshold (from OOF train)", f"{bm['roi_threshold']:.2f}")
    c4.metric("Net profit on test", f"${opt['net_profit']:,.0f}",
              f"{opt['net_profit'] - default['net_profit']:+,.0f} vs 0.50 cutoff")

    st.subheader("Model benchmark")
    b = D["benchmark"].set_index("model")
    st.dataframe(b.style.format("{:.3f}"), width="stretch")
    st.caption("CV = 5-fold stratified on train. Test metrics use the 0.50 cutoff. "
               "AUC gap = train − test ROC-AUC (overfitting check). Latency in milliseconds.")

    preds = D["test_predictions"]
    roc_fig, pr_fig = go.Figure(), go.Figure()
    for key, color in [("logistic_regression", BLUE), ("random_forest", RED)]:
        y, p = preds["y_true"], preds[f"p_{key}"]
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        auc, ap = M["models"][key]["test"]["roc_auc"], M["models"][key]["test"]["pr_auc"]
        roc_fig.add_scatter(x=fpr, y=tpr, name=f"{MODEL_LABELS[key]} (AUC {auc:.3f})", line_color=color)
        pr_fig.add_scatter(x=rec, y=prec, name=f"{MODEL_LABELS[key]} (AP {ap:.3f})", line_color=color)
    roc_fig.add_scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(color=GREY, dash="dash"))
    pr_fig.add_hline(y=preds["y_true"].mean(), line_dash="dash", line_color=GREY,
                     annotation_text="Random = churn rate")
    roc_fig.update_layout(title="ROC curve (test)", xaxis_title="False positive rate",
                          yaxis_title="True positive rate (recall)", height=400)
    pr_fig.update_layout(title="Precision-Recall curve (test)", xaxis_title="Recall",
                         yaxis_title="Precision", height=400)
    col_a, col_b = st.columns(2)
    col_a.plotly_chart(roc_fig, width="stretch")
    col_b.plotly_chart(pr_fig, width="stretch")

    st.subheader("Top churn drivers")
    lr = D["lr_coefficients"]
    top_lr = pd.concat([lr.head(8), lr.tail(8)]).iloc[::-1]
    lr_fig = go.Figure(go.Bar(x=top_lr["coefficient"], y=top_lr["feature"], orientation="h",
                              marker_color=np.where(top_lr["coefficient"] > 0, RED, BLUE)))
    lr_fig.update_layout(title="Logistic Regression: red raises churn, blue lowers",
                         xaxis_title="log-odds (numeric: per 1 std)",
                         height=520, margin=dict(l=10))
    rf = D["rf_importances"].head(12).iloc[::-1]
    rf_fig = go.Figure(go.Bar(x=rf["importance"], y=rf["feature"], orientation="h", marker_color=GREY))
    rf_fig.update_layout(title="Random Forest importances (impurity-based, no direction)",
                         xaxis_title="importance", height=520, margin=dict(l=10))
    col_a, col_b = st.columns(2)
    col_a.plotly_chart(lr_fig, width="stretch")
    col_b.plotly_chart(rf_fig, width="stretch")
    st.caption("Coefficients are conditional on the other features: correlated inputs "
               "(tenure, tenure_bucket, TotalCharges) share credit, so read them together.")

    st.subheader("Profit curve: default 0.50 vs ROI-optimized threshold")
    model_key = st.radio("Model", list(MODEL_LABELS), format_func=MODEL_LABELS.get,
                         index=list(MODEL_LABELS).index(best), horizontal=True)
    sw = D["roi_sweep"][D["roi_sweep"]["model"] == model_key]
    t_opt = M["models"][model_key]["roi_threshold"]
    pc = go.Figure()
    for split, name, color in [("oof_train", "Train (out-of-fold) — used to pick threshold", GREY),
                               ("test", "Test — held-out evaluation", BLUE)]:
        s = sw[sw["split"] == split]
        n = M["n_train"] if split == "oof_train" else M["n_test"]
        pc.add_scatter(x=s["threshold"], y=s["net_profit"] / n * 1000, name=name, line_color=color)
    pc.add_vline(x=0.5, line_dash="dash", line_color=RED, annotation_text="default 0.50",
                 annotation_position="bottom right")
    pc.add_vline(x=t_opt, line_dash="dot", line_color="green", annotation_text=f"ROI-opt {t_opt:.2f}",
                 annotation_position="top left")
    pc.add_hline(y=0, line_color=GREY, line_width=1)
    pc.update_layout(xaxis_title="Probability threshold (send offer if score ≥ threshold)",
                     yaxis_title="Net profit per 1,000 customers ($)", height=420)
    st.plotly_chart(pc, width="stretch")

    a = M["assumptions"]
    st.markdown(f"**Assumptions:** ${a['offer_cost']:.0f} offer · ${a['saved_ltv']:.0f} LTV saved · "
                f"{a['acceptance_rate']:.0%} of targeted churners accept → break-even precision "
                f"**{a['break_even_precision']:.1%}**.")
    def usd(v, sign=False):
        s = f"${abs(v):,.0f}"
        return f"-{s}" if v < 0 else (f"+{s}" if sign else s)

    strat = D["roi_strategies"][D["roi_strategies"]["model"] == model_key].drop(columns="model")
    st.dataframe(strat.set_index("strategy").style.format({
        "recall": "{:.1%}", "precision": "{:.1%}", "offer_cost": usd, "value_saved": usd,
        "net_profit": usd, "lift_vs_default_pct": "{:+.1f}%"}), width="stretch")

    st.markdown("**Sensitivity:** the more an offer costs, the more the tuned threshold beats 0.50.")
    sens = D["roi_sensitivity"][D["roi_sensitivity"]["model"] == model_key].drop(columns="model")
    st.dataframe(sens.set_index("offer_cost").style.format({
        "break_even_precision": "{:.1%}", "roi_threshold": "{:.2f}", "net_default_050": usd,
        "net_roi_optimized": usd, "gain_usd": lambda v: usd(v, sign=True), "lift_pct": "{:+.1f}%"}),
        width="stretch")

# =========================================================================== TAB 2
with tab2:
    st.subheader("Customer Risk & Offer Calculator")
    st.caption("Uses the Logistic Regression pipeline: its contributions add up exactly, so the "
               "risk factors below are faithful. Other inputs are set to a typical customer.")
    lr_model = load_model("logistic_regression")
    lr_threshold = M["models"]["logistic_regression"]["roi_threshold"]

    left, right = st.columns([1, 1.3])
    with left:
        contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
        tenure = st.slider("Tenure (months)", 0, 72, 6)
        monthly = st.slider("Monthly charges ($)", 18.0, 120.0, 85.0, step=0.5)
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])

    row = dict(D["typical"])
    row.update({"Contract": contract, "tenure": tenure, "MonthlyCharges": monthly,
                "InternetService": internet,
                "TotalCharges": monthly * tenure if tenure > 0 else np.nan})
    for col in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                "StreamingTV", "StreamingMovies"]:
        if internet == "No":
            row[col] = "No internet service"
        elif row[col] == "No internet service":
            row[col] = "No"
    customer = add_features(pd.DataFrame([row]))
    risk = float(lr_model.predict_proba(customer)[:, 1][0])

    # Per-feature contribution to log-odds = coefficient x transformed value.
    prep, clf = lr_model.named_steps["prep"], lr_model.named_steps["clf"]
    x = prep.transform(customer)[0]
    names = prep.get_feature_names_out()
    contrib = pd.DataFrame({"raw": names, "value": x, "contribution": clf.coef_[0] * x})
    contrib = contrib[contrib["contribution"] > 0].nlargest(3, "contribution")

    def describe(raw, value):
        name = pretty_name(raw)
        if raw.startswith("num__") and name in NUMERIC_FEATURES:
            return f"{name} is {'high' if value > 0 else 'low'} ({customer[name].iloc[0]:,.1f})"
        return name

    with right:
        send = risk >= lr_threshold
        st.metric("Churn risk score", f"{risk:.1%}",
                  help="Model trained with class_weight='balanced', so scores run higher than "
                       "true probabilities; the decision uses the ROI-tuned threshold instead.")
        st.progress(min(risk, 1.0))
        if send:
            st.success(f"**Send $50 Offer: Profitable** — score {risk:.2%} ≥ ROI threshold "
                       f"{lr_threshold:.0%}")
        else:
            st.warning(f"**Skip** — score {risk:.2%} < ROI threshold {lr_threshold:.0%}; "
                       "the offer is expected to cost more than it saves.")
        st.markdown("**Top risk factors for this customer**")
        if contrib.empty:
            st.write("No factor pushes this customer's risk above average.")
        for _, r in contrib.iterrows():
            st.markdown(f"- {describe(r['raw'], r['value'])}  ·  +{r['contribution']:.2f} log-odds")
