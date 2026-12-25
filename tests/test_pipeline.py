"""Pipeline checks: data quality, leakage safety, model sanity, reproducibility and ROI logic."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data import EXPECTED_COLUMNS, clean, generate_synthetic, validate_schema
from src.features import FEATURES, add_features, build_preprocessor
from src.roi import Assumptions, best_threshold, campaign_outcome, compare_strategies, threshold_sweep
from src.train import cross_validate_oof, logistic_coefficients, make_forest, make_logistic


# --------------------------------------------------------------------------- data & cleaning
def test_synthetic_schema_matches_kaggle():
    assert list(generate_synthetic(500).columns) == EXPECTED_COLUMNS


def test_synthetic_churn_rate_is_realistic():
    rate = (generate_synthetic(10_000)["Churn"] == "Yes").mean()
    assert 0.24 <= rate <= 0.30


def test_synthetic_contains_dirty_totalcharges():
    df = generate_synthetic(10_000)
    assert (df["TotalCharges"].str.strip() == "").sum() > 0


def test_synthetic_is_deterministic():
    pd.testing.assert_frame_equal(generate_synthetic(300, seed=7), generate_synthetic(300, seed=7))


def test_clean_converts_blank_totalcharges_to_nan():
    df = generate_synthetic(50)
    df.loc[[0, 1], "TotalCharges"] = [" ", "   "]
    df.loc[2, "TotalCharges"] = "12.50"
    out, report = clean(df)
    assert out["TotalCharges"].dtype == float
    assert out.loc[[0, 1], "TotalCharges"].isna().all()
    assert out.loc[2, "TotalCharges"] == 12.5
    assert report["totalcharges_blank_to_nan"] >= 2


def test_clean_maps_target_to_binary(clean_df):
    assert set(clean_df[0]["Churn"].unique()) == {0, 1}


def test_validate_schema_rejects_missing_column():
    with pytest.raises(ValueError, match="Missing expected columns"):
        validate_schema(generate_synthetic(20).drop(columns=["Contract"]))


def test_validate_schema_rejects_bad_labels():
    df = generate_synthetic(20)
    df.loc[0, "Churn"] = "Maybe"
    with pytest.raises(ValueError):
        validate_schema(df)


# --------------------------------------------------------------------------- features
def test_engineered_features():
    df, _ = clean(generate_synthetic(2_000))
    out = add_features(df)
    assert np.isfinite(out["avg_monthly_spend"].dropna()).all()
    assert out["active_service_count"].between(0, 9).all()
    assert set(out["tenure_bucket"]) <= {"0-12m", "13-24m", "25-48m", "49m+"}
    new = out[out["tenure"] == 0]
    assert (new["avg_monthly_spend"].fillna(-1) == new["MonthlyCharges"].fillna(-1)).all()


def test_tenure_bucket_edges():
    df, _ = clean(generate_synthetic(20))
    df["tenure"] = [0, 12, 13, 24, 25, 48, 49, 72] + [1] * 12
    b = add_features(df)["tenure_bucket"].tolist()[:8]
    assert b == ["0-12m", "0-12m", "13-24m", "13-24m", "25-48m", "25-48m", "49m+", "49m+"]


# --------------------------------------------------------------------------- split & leakage
def test_train_test_no_index_overlap(splits):
    X_train, X_test, _, _ = splits
    assert set(X_train.index).isdisjoint(X_test.index)


def test_split_is_80_20_and_stratified(splits):
    X_train, X_test, y_train, y_test = splits
    assert abs(len(X_test) / (len(X_train) + len(X_test)) - 0.20) < 0.001
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_target_not_in_features(splits):
    assert "Churn" not in splits[0].columns and "customerID" not in splits[0].columns


def test_no_nans_after_preprocessing(splits, models):
    X_train, X_test, _, _ = splits
    prep = models["lr"].named_steps["prep"]
    assert X_train.isna().any().any(), "fixture should contain raw NaNs to make this meaningful"
    assert not np.isnan(prep.transform(X_train)).any()
    assert not np.isnan(prep.transform(X_test)).any()


def test_preprocessor_fitted_on_train_only(splits, models):
    X_train, _, _, _ = splits
    num = models["lr"].named_steps["prep"].named_transformers_["num"]
    np.testing.assert_allclose(num.named_steps["impute"].statistics_,
                               X_train[num.feature_names_in_].median().to_numpy())


def test_unknown_category_does_not_crash(splits, models):
    X_test = splits[1].head(5).copy()
    X_test["PaymentMethod"] = "Crypto wallet"
    p = models["lr"].predict_proba(X_test)[:, 1]
    assert np.isfinite(p).all()


# --------------------------------------------------------------------------- models
@pytest.mark.parametrize("key", ["lr", "rf"])
def test_probabilities_in_unit_interval(splits, models, key):
    p = models[key].predict_proba(splits[1])[:, 1]
    assert ((p >= 0) & (p <= 1)).all()


@pytest.mark.parametrize("key", ["lr", "rf"])
def test_model_beats_random_baseline(splits, models, key):
    _, X_test, _, y_test = splits
    p = models[key].predict_proba(X_test)[:, 1]
    assert roc_auc_score(y_test, p) > 0.75
    assert average_precision_score(y_test, p) > 1.5 * y_test.mean()  # random PR-AUC = base rate


def test_forest_not_badly_overfit(splits, models):
    X_train, X_test, y_train, y_test = splits
    m = models["rf"]
    gap = roc_auc_score(y_train, m.predict_proba(X_train)[:, 1]) - \
        roc_auc_score(y_test, m.predict_proba(X_test)[:, 1])
    assert gap < 0.08


def test_training_is_reproducible(splits):
    X_train, X_test, y_train, _ = splits
    for build in (make_logistic, lambda: make_forest(n_estimators=50)):
        p1 = build().fit(X_train, y_train).predict_proba(X_test)[:, 1]
        p2 = build().fit(X_train, y_train).predict_proba(X_test)[:, 1]
        np.testing.assert_allclose(p1, p2, rtol=0, atol=1e-12)  # only float round-off allowed


def test_logistic_coefficients_are_interpretable(models):
    coefs = logistic_coefficients(models["lr"]).set_index("feature")["coefficient"]
    assert len(coefs) == len(models["lr"].named_steps["prep"].get_feature_names_out())
    assert coefs["Contract = Month-to-month"] > coefs["Contract = Two year"]


# --------------------------------------------------------------------------- ROI
def test_campaign_outcome_hand_calculation():
    y = np.array([1, 1, 0, 0])
    out = campaign_outcome(y, np.array([True, False, True, False]))
    # 1 churner caught * 0.4 * 450 = 180 saved; 2 offers * 50 = 100 cost
    assert out["value_saved"] == 180 and out["offer_cost"] == 100 and out["net_profit"] == 80
    assert campaign_outcome(y, np.zeros(4, bool))["net_profit"] == 0


def test_break_even_precision():
    assert Assumptions().break_even_precision == pytest.approx(50 / 180)


def test_roi_threshold_from_oof_beats_naive_targeting(splits):
    X_train, X_test, y_train, y_test = splits
    _, oof = cross_validate_oof(make_logistic(), X_train, y_train)
    t_opt = best_threshold(threshold_sweep(y_train, oof))  # chosen without seeing test
    assert 0.10 <= t_opt <= 0.90
    p_test = make_logistic().fit(X_train, y_train).predict_proba(X_test)[:, 1]
    s = compare_strategies(y_test, p_test, t_opt).set_index("strategy")["net_profit"]
    optimized = s.filter(like="ROI-Optimized").iloc[0]
    assert optimized > s["No Targeting"]                  # positive net profit
    assert optimized > s["Target Everyone (reference)"]   # beats naive blanket targeting
    # Never materially worse than the 0.50 default (small slack: threshold is tuned on OOF, not test).
    assert optimized >= 0.97 * s["Default 0.50 Threshold"]


def test_roi_threshold_moves_with_offer_cost(splits, models):
    X_train, _, y_train, _ = splits
    p = models["lr"].predict_proba(X_train)[:, 1]
    cheap = best_threshold(threshold_sweep(y_train, p, a=Assumptions(offer_cost=20)))
    pricey = best_threshold(threshold_sweep(y_train, p, a=Assumptions(offer_cost=120)))
    assert cheap < pricey  # costlier offers -> be pickier about who gets one
