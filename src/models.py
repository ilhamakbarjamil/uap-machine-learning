"""Model architectures and artifact loading helpers for MLP and TabNet."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn as nn
from pytorch_tabnet.tab_model import TabNetRegressor


class AirbnbMLP(nn.Module):
    """PyTorch Multilayer Perceptron (Feedforward Neural Network) for tabular regression."""

    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float = 0.2):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h),
                nn.BatchNorm1d(h),
                nn.SiLU(),
                nn.Dropout(dropout),
            ])
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MLPShapWrapper(nn.Module):
    """Wrapper ensuring output shape (N, 1) for SHAP GradientExplainer."""

    def __init__(self, base_model: AirbnbMLP):
        super().__init__()
        self.base_model = base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_model(x).unsqueeze(-1)


def load_artifacts(artifacts_dir: str | Path) -> dict[str, Any]:
    """Load trained MLP, TabNet, preprocessors, and metadata on CPU for inference."""
    art_dir = Path(artifacts_dir)

    with open(art_dir / "mlp_config.json", encoding="utf-8") as f:
        mlp_config = json.load(f)
    with open(art_dir / "feature_metadata.json", encoding="utf-8") as f:
        feature_metadata = json.load(f)
    with open(art_dir / "metrics_comparison.json", encoding="utf-8") as f:
        metrics_comparison = json.load(f)

    mlp_model = AirbnbMLP(
        input_dim=mlp_config["input_dim"],
        hidden_dims=mlp_config["hidden_dims"],
        dropout=mlp_config["dropout"],
    )
    mlp_model.load_state_dict(torch.load(art_dir / "mlp_model.pt", map_location="cpu", weights_only=True))
    mlp_model.eval()

    mlp_preprocessor = joblib.load(art_dir / "mlp_preprocessor.joblib")
    tabnet_num_pipe = joblib.load(art_dir / "tabnet_num_pipe.joblib")
    tabnet_cat_pipe = joblib.load(art_dir / "tabnet_cat_pipe.joblib")

    tabnet_model = TabNetRegressor()
    tabnet_model.load_model(str(art_dir / "tabnet_model.zip"))

    return {
        "mlp_model": mlp_model,
        "mlp_config": mlp_config,
        "mlp_preprocessor": mlp_preprocessor,
        "tabnet_model": tabnet_model,
        "tabnet_num_pipe": tabnet_num_pipe,
        "tabnet_cat_pipe": tabnet_cat_pipe,
        "feature_metadata": feature_metadata,
        "metrics_comparison": metrics_comparison,
    }


def transform_for_tabnet(
    df_features: Any,
    num_pipe: Any,
    cat_pipe: Any,
    numeric_features: list[str],
    categorical_features: list[str],
) -> np.ndarray:
    """Transform clean feature DataFrame into TabNet input matrix (with +1 unknown shift)."""
    num_arr = num_pipe.transform(df_features[numeric_features]).astype(np.float32)
    cat_arr = (cat_pipe.transform(df_features[categorical_features]) + 1).astype(np.float32)
    return np.hstack([num_arr, cat_arr]).astype(np.float32)
