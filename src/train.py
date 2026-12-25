"""Local training, hyperparameter tuning, evaluation, and XAI pipeline for Airbnb Price Prediction."""

import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import torch
import torch.nn as nn
from pytorch_tabnet.tab_model import TabNetRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.features import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COL,
    TOP_AMENITIES,
    engineer_features,
)
from src.models import AirbnbMLP, MLPShapWrapper, transform_for_tabnet

warnings.filterwarnings("ignore")

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "train.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_regression(y_true_log: np.ndarray, y_pred_log: np.ndarray, model_name: str) -> dict:
    """Compute regression metrics on both log_price and actual USD scales."""
    rmse_log = float(np.sqrt(mean_squared_error(y_true_log, y_pred_log)))
    mae_log = float(mean_absolute_error(y_true_log, y_pred_log))
    r2_log = float(r2_score(y_true_log, y_pred_log))

    y_true_usd = np.exp(y_true_log)
    y_pred_usd = np.exp(np.clip(y_pred_log, 0, 10))
    rmse_usd = float(np.sqrt(mean_squared_error(y_true_usd, y_pred_usd)))
    mae_usd = float(mean_absolute_error(y_true_usd, y_pred_usd))
    mape_usd = float(mean_absolute_percentage_error(y_true_usd, y_pred_usd) * 100)
    r2_usd = float(r2_score(y_true_usd, y_pred_usd))

    return {
        "Model": model_name,
        "RMSE (log)": round(rmse_log, 4),
        "MAE (log)": round(mae_log, 4),
        "R2 (log)": round(r2_log, 4),
        "RMSE (USD)": round(rmse_usd, 2),
        "MAE (USD)": round(mae_usd, 2),
        "MAPE (%)": round(mape_usd, 2),
        "R2 (USD)": round(r2_usd, 4),
    }


def train_mlp_config(
    X_train_mlp: np.ndarray,
    y_train: np.ndarray,
    X_val_mlp: np.ndarray,
    y_val: np.ndarray,
    hidden_dims: list[int],
    dropout: float,
    lr: float,
    device: str,
    weight_decay: float = 1e-4,
    batch_size: int = 1024,
    max_epochs: int = 45,
    patience: int = 8,
) -> tuple[AirbnbMLP, float, dict]:
    """Train one PyTorch MLP configuration with early stopping on validation RMSE."""
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train_mlp), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_x_t = torch.from_numpy(X_val_mlp).to(device)

    model = AirbnbMLP(X_train_mlp.shape[1], hidden_dims=hidden_dims, dropout=dropout).to(device)
    criterion = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_val_rmse = float("inf")
    best_state = None
    no_improve = 0
    history = {"train_rmse": [], "val_rmse": []}

    for _epoch in range(1, max_epochs + 1):
        model.train()
        sq_err_sum = 0.0
        n_samples = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            preds = model(bx)
            loss = criterion(preds, by)
            loss.backward()
            optimizer.step()
            sq_err_sum += torch.sum((preds.detach() - by) ** 2).item()
            n_samples += len(by)

        train_rmse = float(np.sqrt(sq_err_sum / n_samples))

        model.eval()
        with torch.no_grad():
            val_preds = model(val_x_t).cpu().numpy()
        val_rmse = float(np.sqrt(mean_squared_error(y_val, val_preds)))
        scheduler.step(val_rmse)

        history["train_rmse"].append(train_rmse)
        history["val_rmse"].append(val_rmse)

        if val_rmse < best_val_rmse - 1e-5:
            best_val_rmse = val_rmse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_val_rmse, history


def save_eda_plots(df_raw: pd.DataFrame) -> None:
    """Save exploratory data analysis plots."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))

    sns.histplot(df_raw["log_price"], bins=50, kde=True, ax=axes[0], color="#2563eb")
    axes[0].set_title("Distribusi Target (log_price)")
    axes[0].set_xlabel("log_price")

    actual_price = np.exp(df_raw["log_price"])
    sns.histplot(actual_price[actual_price <= 1000], bins=50, kde=True, ax=axes[1], color="#059669")
    axes[1].set_title("Distribusi Harga Asli (USD <= $1000)")
    axes[1].set_xlabel("Harga per Malam (USD)")

    city_order = df_raw.groupby("city")["log_price"].median().sort_values(ascending=False).index
    sns.boxplot(data=df_raw, x="city", y="log_price", order=city_order, ax=axes[2], palette="Set2")
    axes[2].set_title("Distribusi log_price per Kota")
    axes[2].set_xlabel("Kota")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "eda_target_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    set_seed(SEED)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[1/7] Device: {device}")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan di {DATA_PATH}")

    df_raw = pd.read_csv(DATA_PATH)
    print(f"[2/7] Loaded raw dataset: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} cols")
    assert df_raw.shape[0] >= 50_000, "Dataset rows < 50,000"
    assert df_raw.shape[1] >= 12, "Dataset cols < 12"

    save_eda_plots(df_raw)

    top_property_types = df_raw["property_type"].value_counts().head(12).index.tolist()
    df_feat = engineer_features(df_raw, top_property_types)
    print(f"[3/7] Engineered dataset: {df_feat.shape[0]:,} rows x {len(ALL_FEATURES)} features")
    assert len(df_feat) >= 50_000
    assert len(ALL_FEATURES) >= 12

    X = df_feat[ALL_FEATURES].copy()
    y = df_feat[TARGET_COL].values.astype(np.float32)

    price_bins = pd.qcut(y, q=10, labels=False, duplicates="drop")
    X_train, X_temp, y_train, y_temp, _bins_tr, bins_temp = train_test_split(
        X, y, price_bins, test_size=0.30, random_state=SEED, stratify=price_bins
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=bins_temp
    )
    print(f"      Split -> Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")

    # MLP Preprocessor
    mlp_preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )
    X_train_mlp = mlp_preprocessor.fit_transform(X_train).astype(np.float32)
    X_val_mlp = mlp_preprocessor.transform(X_val).astype(np.float32)
    X_test_mlp = mlp_preprocessor.transform(X_test).astype(np.float32)
    mlp_feature_names = mlp_preprocessor.get_feature_names_out().tolist()

    # TabNet Preprocessor
    tabnet_num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    tabnet_cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    tabnet_num_pipe.fit(X_train[NUMERIC_FEATURES])
    tabnet_cat_pipe.fit(X_train[CATEGORICAL_FEATURES])

    X_train_tab = transform_for_tabnet(X_train, tabnet_num_pipe, tabnet_cat_pipe, NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_val_tab = transform_for_tabnet(X_val, tabnet_num_pipe, tabnet_cat_pipe, NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_test_tab = transform_for_tabnet(X_test, tabnet_num_pipe, tabnet_cat_pipe, NUMERIC_FEATURES, CATEGORICAL_FEATURES)

    num_count = len(NUMERIC_FEATURES)
    cat_idxs = list(range(num_count, num_count + len(CATEGORICAL_FEATURES)))
    cat_dims = [len(cats) + 1 for cats in tabnet_cat_pipe.named_steps["ord"].categories_]
    tabnet_feature_names = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    # Train & tune MLP
    print("[4/7] Training & tuning MLP (Feedforward Neural Network)...")
    mlp_configs = [
        {"name": "MLP-Compact [128, 64]", "hidden_dims": [128, 64], "dropout": 0.15, "lr": 1e-3},
        {"name": "MLP-Deep [256, 128, 64, 32]", "hidden_dims": [256, 128, 64, 32], "dropout": 0.20, "lr": 1e-3},
        {"name": "MLP-Wide [512, 256, 128]", "hidden_dims": [512, 256, 128], "dropout": 0.25, "lr": 8e-4},
    ]
    mlp_tuning_results = []
    best_mlp_model = None
    best_mlp_cfg = None
    best_mlp_hist = None
    best_mlp_val_rmse = float("inf")

    for cfg in mlp_configs:
        t_m = time.time()
        model, val_rmse, hist = train_mlp_config(
            X_train_mlp, y_train, X_val_mlp, y_val,
            hidden_dims=cfg["hidden_dims"], dropout=cfg["dropout"], lr=cfg["lr"], device=device,
        )
        mlp_tuning_results.append({
            "config": cfg["name"],
            "val_rmse": round(val_rmse, 5),
            "epochs": len(hist["val_rmse"]),
            "seconds": round(time.time() - t_m, 1),
        })
        print(f"      {cfg['name']} -> Val RMSE={val_rmse:.5f} ({len(hist['val_rmse'])} epochs, {time.time()-t_m:.1f}s)")
        if val_rmse < best_mlp_val_rmse:
            best_mlp_val_rmse = val_rmse
            best_mlp_model = model
            best_mlp_cfg = cfg
            best_mlp_hist = hist

    fig = plt.figure(figsize=(8, 4))
    plt.plot(best_mlp_hist["train_rmse"], label="Train RMSE")
    plt.plot(best_mlp_hist["val_rmse"], label="Validation RMSE")
    plt.title(f"Learning Curve — {best_mlp_cfg['name']}")
    plt.xlabel("Epoch")
    plt.ylabel("RMSE (log_price)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "mlp_loss_curve.png", dpi=150)
    plt.close(fig)

    # Train & tune TabNet
    print("[5/7] Training & tuning TabNet...")
    tabnet_configs = [
        {"name": "TabNet-Balanced (nd=16, steps=4)", "n_d": 16, "n_a": 16, "n_steps": 4, "gamma": 1.3, "lr": 2e-2},
        {"name": "TabNet-Rich (nd=24, steps=5)", "n_d": 24, "n_a": 24, "n_steps": 5, "gamma": 1.5, "lr": 2e-2},
    ]
    tabnet_tuning_results = []
    best_tabnet = None
    best_tabnet_cfg = None
    best_tabnet_val_rmse = float("inf")

    for cfg in tabnet_configs:
        t_t = time.time()
        tabnet = TabNetRegressor(
            n_d=cfg["n_d"],
            n_a=cfg["n_a"],
            n_steps=cfg["n_steps"],
            gamma=cfg["gamma"],
            cat_idxs=cat_idxs,
            cat_dims=cat_dims,
            cat_emb_dim=4,
            lambda_sparse=1e-4,
            optimizer_fn=torch.optim.Adam,
            optimizer_params=dict(lr=cfg["lr"], weight_decay=1e-5),
            scheduler_fn=torch.optim.lr_scheduler.ReduceLROnPlateau,
            scheduler_params={"mode": "min", "patience": 3, "factor": 0.5},
            mask_type="entmax",
            seed=SEED,
            verbose=5,
            device_name=device,
        )
        tabnet.fit(
            X_train=X_train_tab,
            y_train=y_train.reshape(-1, 1),
            eval_set=[(X_train_tab, y_train.reshape(-1, 1)), (X_val_tab, y_val.reshape(-1, 1))],
            eval_name=["train", "val"],
            eval_metric=["rmse"],
            max_epochs=40,
            patience=8,
            batch_size=2048,
            virtual_batch_size=256,
            num_workers=0,
            drop_last=False,
        )
        val_pred = tabnet.predict(X_val_tab).squeeze(-1)
        val_rmse = float(np.sqrt(mean_squared_error(y_val, val_pred)))
        tabnet_tuning_results.append({
            "config": cfg["name"],
            "val_rmse": round(val_rmse, 5),
            "epochs": len(tabnet.history["val_rmse"]),
            "seconds": round(time.time() - t_t, 1),
        })
        print(f"      {cfg['name']} -> Val RMSE={val_rmse:.5f} ({time.time()-t_t:.1f}s)")
        if val_rmse < best_tabnet_val_rmse:
            best_tabnet_val_rmse = val_rmse
            best_tabnet = tabnet
            best_tabnet_cfg = cfg

    fig = plt.figure(figsize=(8, 4))
    plt.plot(best_tabnet.history["train_rmse"], label="Train RMSE")
    plt.plot(best_tabnet.history["val_rmse"], label="Validation RMSE")
    plt.title(f"Learning Curve — {best_tabnet_cfg['name']}")
    plt.xlabel("Epoch")
    plt.ylabel("RMSE (log_price)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "tabnet_loss_curve.png", dpi=150)
    plt.close(fig)

    # Test evaluation
    print("[6/7] Evaluating models on Test Set & generating XAI...")
    best_mlp_model.eval()
    with torch.no_grad():
        y_pred_mlp_test = best_mlp_model(torch.from_numpy(X_test_mlp).to(device)).cpu().numpy()
    y_pred_tabnet_test = best_tabnet.predict(X_test_tab).squeeze(-1)
    y_pred_ens_test = 0.5 * y_pred_mlp_test + 0.5 * y_pred_tabnet_test

    metrics_rows = [
        evaluate_regression(y_test, y_pred_mlp_test, "MLP (FNN)"),
        evaluate_regression(y_test, y_pred_tabnet_test, "TabNet"),
        evaluate_regression(y_test, y_pred_ens_test, "Ensemble (MLP + TabNet)"),
    ]
    metrics_df = pd.DataFrame(metrics_rows)
    print(metrics_df.to_string(index=False))
    metrics_df.to_csv(ARTIFACTS_DIR / "metrics_comparison.csv", index=False)

    # Actual vs Predicted plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sample_idx = np.random.choice(len(y_test), size=min(2500, len(y_test)), replace=False)
    for ax, preds, title, color in [
        (axes[0], y_pred_mlp_test, "MLP: Actual vs Predicted (log_price)", "#2563eb"),
        (axes[1], y_pred_tabnet_test, "TabNet: Actual vs Predicted (log_price)", "#059669"),
    ]:
        ax.scatter(y_test[sample_idx], preds[sample_idx], alpha=0.25, s=12, color=color)
        lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
        ax.plot(lims, lims, "r--", lw=1.5, label="Ideal y = x")
        ax.set_title(title)
        ax.set_xlabel("Actual log_price")
        ax.set_ylabel("Predicted log_price")
        ax.legend()
        ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "actual_vs_predicted.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # TabNet Global Feature Importance
    tab_imp = pd.DataFrame({
        "feature": tabnet_feature_names,
        "importance": best_tabnet.feature_importances_,
    }).sort_values("importance", ascending=False)

    fig = plt.figure(figsize=(9, 6))
    sns.barplot(data=tab_imp.head(15), x="importance", y="feature", palette="viridis")
    plt.title("TabNet — Top 15 Global Feature Importance")
    plt.xlabel("Importance Score")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "tabnet_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # SHAP for MLP (lightweight background sample for fast local CPU execution)
    bg_idx = np.random.choice(len(X_train_mlp), size=120, replace=False)
    test_idx = np.random.choice(len(X_test_mlp), size=200, replace=False)
    bg_tensor = torch.from_numpy(X_train_mlp[bg_idx]).to(device)
    test_tensor = torch.from_numpy(X_test_mlp[test_idx]).to(device)

    explainer = shap.GradientExplainer(MLPShapWrapper(best_mlp_model), bg_tensor)
    shap_values = explainer.shap_values(test_tensor)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    if shap_values.ndim == 3 and shap_values.shape[-1] == 1:
        shap_values = np.squeeze(shap_values, axis=-1)

    fig = plt.figure(figsize=(9, 6))
    shap.summary_plot(
        shap_values,
        X_test_mlp[test_idx],
        feature_names=mlp_feature_names,
        max_display=15,
        show=False,
    )
    plt.title("MLP — SHAP Summary Plot (Top 15 Fitur)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shap_summary_mlp.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    # Save artifacts
    print("[7/7] Saving models, preprocessors, and metadata...")
    torch.save(best_mlp_model.state_dict(), ARTIFACTS_DIR / "mlp_model.pt")
    with open(ARTIFACTS_DIR / "mlp_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "input_dim": int(X_train_mlp.shape[1]),
            "hidden_dims": best_mlp_cfg["hidden_dims"],
            "dropout": best_mlp_cfg["dropout"],
            "name": best_mlp_cfg["name"],
        }, f, indent=2)
    joblib.dump(mlp_preprocessor, ARTIFACTS_DIR / "mlp_preprocessor.joblib")

    best_tabnet.save_model(str(ARTIFACTS_DIR / "tabnet_model"))
    joblib.dump(tabnet_num_pipe, ARTIFACTS_DIR / "tabnet_num_pipe.joblib")
    joblib.dump(tabnet_cat_pipe, ARTIFACTS_DIR / "tabnet_cat_pipe.joblib")

    city_centroids = (
        df_feat.groupby("city_clean")[["latitude", "longitude"]]
        .median()
        .round(5)
        .to_dict(orient="index")
    )
    numeric_medians = df_feat[NUMERIC_FEATURES].median().round(4).to_dict()
    categorical_options = {
        col: sorted(df_feat[col].dropna().unique().tolist())
        for col in CATEGORICAL_FEATURES
    }

    feature_metadata = {
        "top_property_types": top_property_types,
        "top_amenities": TOP_AMENITIES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_medians": {k: float(v) for k, v in numeric_medians.items()},
        "categorical_options": categorical_options,
        "city_centroids": city_centroids,
        "dataset_stats": {
            "raw_rows": int(df_raw.shape[0]),
            "raw_cols": int(df_raw.shape[1]),
            "clean_rows": int(df_feat.shape[0]),
            "model_features": int(len(ALL_FEATURES)),
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
        },
        "tabnet_global_importance": [
            {"feature": row["feature"], "importance": round(float(row["importance"]), 6)}
            for _, row in tab_imp.head(15).iterrows()
        ],
    }

    with open(ARTIFACTS_DIR / "feature_metadata.json", "w", encoding="utf-8") as f:
        json.dump(feature_metadata, f, indent=2)

    with open(ARTIFACTS_DIR / "metrics_comparison.json", "w", encoding="utf-8") as f:
        json.dump({
            "test_metrics": metrics_rows,
            "mlp_tuning": mlp_tuning_results,
            "tabnet_tuning": tabnet_tuning_results,
            "best_mlp": best_mlp_cfg["name"],
            "best_tabnet": best_tabnet_cfg["name"],
        }, f, indent=2)

    print(f"Done in {time.time() - t0:.1f}s! Artifacts saved to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
