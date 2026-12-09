import os
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from dotenv import load_dotenv
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import create_engine

load_dotenv()

CAT_COLS = ["country", "os", "device_category"]
NUM_COLS = [
    "total_events_d3",
    "active_days_d3",
    "session_count_d3",
    "avg_inter_session_hours_d3",
    "hours_since_last_event_d3",
    "active_span_hours_d3",
    "engagement_sec_d3",
    "levels_started_d3",
    "levels_completed_d3",
    "levels_failed_d3",
    "levels_reset_d3",
    "fail_rate_d3",
    "complete_rate_d3",
    "reset_rate_d3",
    "score_events_d3",
    "max_score_d3",
    "distinct_boards_d3",
    "events_day0",
    "events_day1_2",
    "activity_decay_ratio",
]


def load_features() -> pd.DataFrame:
    url = (
        f"postgresql+psycopg2://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}"
        f"@{os.getenv('POSTGRES_HOST', 'localhost')}:{os.getenv('POSTGRES_PORT', '5432')}"
        f"/{os.getenv('POSTGRES_DB')}"
    )
    engine = create_engine(url)
    query = "SELECT * FROM features.user_d3_signals ORDER BY install_ts ASC"
    return pd.read_sql(query, engine)


def eval_clf(name: str, y_true: pd.Series, probs: np.ndarray) -> dict:
    res = {
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
    }
    print(f"{name:<24} | PR-AUC: {res['pr_auc']:.4f} | ROC-AUC: {res['roc_auc']:.4f} | Brier: {res['brier']:.4f}")
    return res


def main():
    df = load_features()
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    X_train = train_df[NUM_COLS + CAT_COLS]
    y_train = train_df["is_churned"]
    X_test = test_df[NUM_COLS + CAT_COLS]
    y_test = test_df["is_churned"]

    print(f"Zaman bazlı bölme | Train: {len(train_df)} (churn: {y_train.mean():.3f}) | Test: {len(test_df)} (churn: {y_test.mean():.3f})")
    print("-" * 78)

    # 1. İstatistiksel Referans Model (Logistic Regression)
    lr_pipe = Pipeline(
        steps=[
            (
                "prep",
                ColumnTransformer(
                    [
                        ("num", StandardScaler(), NUM_COLS),
                        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=15), CAT_COLS),
                    ]
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000, C=0.5, random_state=42)),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    lr_metrics = eval_clf("Baseline (LogReg)", y_train=None, probs=None) if False else eval_clf(
        "Baseline (LogReg)", y_test, lr_pipe.predict_proba(X_test)[:, 1]
    )

    # 2. Ağaç Bazlı Ön İşleme (LightGBM + SHAP uyumlu)
    tree_prep = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUM_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=15, sparse_output=False),
                CAT_COLS,
            ),
        ],
        verbose_feature_names_out=False,
    )
    X_train_t = pd.DataFrame(tree_prep.fit_transform(X_train), columns=tree_prep.get_feature_names_out())
    X_test_t = pd.DataFrame(tree_prep.transform(X_test), columns=tree_prep.get_feature_names_out())

    lgb_params = dict(
        n_estimators=80,
        learning_rate=0.05,
        max_depth=3,
        num_leaves=7,
        min_child_samples=15,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=1.0,
        random_state=42,
        verbose=-1,
    )

    # Ham LightGBM (SHAP açıklaması ve kıyaslama için)
    raw_lgbm = lgb.LGBMClassifier(**lgb_params)
    raw_lgbm.fit(X_train_t, y_train)
    raw_metrics = eval_clf("LightGBM (Raw)", y_test, raw_lgbm.predict_proba(X_test_t)[:, 1])

    # Kalibre Edilmiş LightGBM (Platt Scaling / Sigmoid)
    cal_lgbm = CalibratedClassifierCV(
        estimator=lgb.LGBMClassifier(**lgb_params),
        method="sigmoid",
        cv=5,
    )
    cal_lgbm.fit(X_train_t, y_train)
    cal_metrics = eval_clf("LightGBM (Calibrated)", y_test, cal_lgbm.predict_proba(X_test_t)[:, 1])

    # 3. SHAP En Etkili Özellikler
    explainer = shap.TreeExplainer(raw_lgbm)
    shap_vals = explainer.shap_values(X_test_t)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    mean_abs_shap = pd.Series(np.abs(shap_vals).mean(axis=0), index=X_test_t.columns).sort_values(ascending=False)
    print("\nEn etkili 5 SHAP özelliği (ortalama |SHAP|):")
    for feat, val in mean_abs_shap.head(5).items():
        print(f"  {feat:<30}: {val:.4f}")

    # 4. İkinci Model: Kalan Oyuncular İçin Etkileşim Süresi (LTV Proxy, log1p dönüşümlü)
    ret_train_mask = (y_train == 0).values
    ret_test_mask = (y_test == 0).values
    eng_model = lgb.LGBMRegressor(
        n_estimators=60,
        learning_rate=0.05,
        max_depth=3,
        num_leaves=7,
        min_child_samples=10,
        random_state=42,
        verbose=-1,
    )
    eng_model.fit(X_train_t.iloc[ret_train_mask], np.log1p(train_df.loc[y_train == 0, "future_engagement_sec"]))
    eng_preds = np.expm1(eng_model.predict(X_test_t.iloc[ret_test_mask]))
    eng_true = test_df.loc[y_test == 0, "future_engagement_sec"].values
    eng_mae = float(mean_absolute_error(eng_true, eng_preds))
    print(f"\nEtkileşim Süresi Regresyonu (Retained Test MAE): {eng_mae:.1f} saniye (Test n={len(eng_true)})")

    # 5. Model Artefaktlarını Kaydet (5. adım FastAPI buradan okuyacak)
    Path("models").mkdir(exist_ok=True)
    artifacts = {
        "preprocessor": tree_prep,
        "feature_names": list(X_test_t.columns),
        "calibrated_model": cal_lgbm,
        "shap_model": raw_lgbm,
        "engagement_model": eng_model,
        "num_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "metrics": {
            "baseline_logreg": lr_metrics,
            "lgbm_raw": raw_metrics,
            "lgbm_calibrated": cal_metrics,
            "engagement_mae_sec": round(eng_mae, 1),
        },
    }
    joblib.dump(artifacts, "models/churn_artifacts.joblib")
    print("\nArtefaktlar kaydedildi: models/churn_artifacts.joblib")


if __name__ == "__main__":
    main()
