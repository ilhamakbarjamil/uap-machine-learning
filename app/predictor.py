"""Inference and real-time Local XAI engine for MLP and TabNet."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.features import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TOP_AMENITIES,
    engineer_features,
)
from src.models import load_artifacts, transform_for_tabnet

USD_TO_IDR = 16_000

FRIENDLY_LABELS: dict[str, str] = {
    "accommodates": "Max Guests (Accommodates)",
    "bathrooms": "Bathrooms",
    "bedrooms": "Bedrooms",
    "beds": "Beds",
    "latitude": "Latitude (Location)",
    "longitude": "Longitude (Location)",
    "number_of_reviews": "Number of Reviews",
    "review_scores_rating": "Review Rating (/100)",
    "host_response_rate_num": "Host Response Rate (%)",
    "host_tenure_years": "Host Experience (Years)",
    "amenities_count": "Total Amenities Count",
    "guests_per_bedroom": "Guests per Bedroom",
    "beds_per_bedroom": "Beds per Bedroom",
    "description_len": "Description Length",
    "cleaning_fee_bin": "Cleaning Fee Included",
    "host_has_profile_pic_bin": "Host Profile Photo",
    "host_identity_verified_bin": "Host Identity Verified",
    "instant_bookable_bin": "Instant Bookable",
    "has_reviews": "Has Existing Reviews",
    "has_wifi": "Wi-Fi",
    "has_ac": "Air Conditioning",
    "has_kitchen": "Kitchen",
    "has_parking": "Free Parking",
    "has_tv": "TV / Cable TV",
    "has_washer": "Washer",
    "has_dryer": "Dryer",
    "has_pool": "Swimming Pool",
    "has_elevator": "Elevator",
    "has_gym": "Gym / Fitness",
    "city_clean": "City",
    "room_type_clean": "Room Type",
    "property_type_clean": "Property Type",
    "bed_type_clean": "Bed Type",
    "cancellation_policy_clean": "Cancellation Policy",
}

PRESET_LISTINGS: list[dict[str, Any]] = [
    {
        "id": "nyc_apt",
        "label": "Cozy Manhattan Loft (NYC)",
        "city": "NYC",
        "latitude": 40.7282,
        "longitude": -73.9942,
        "property_type": "Loft",
        "room_type": "Entire home/apt",
        "bed_type": "Real Bed",
        "cancellation_policy": "moderate",
        "accommodates": 4,
        "bedrooms": 2,
        "beds": 2,
        "bathrooms": 1.5,
        "review_scores_rating": 97,
        "number_of_reviews": 42,
        "host_response_rate": 100,
        "host_tenure_years": 4.5,
        "description_len": 1200,
        "cleaning_fee": True,
        "instant_bookable": True,
        "host_identity_verified": True,
        "host_has_profile_pic": True,
        "amenities": ["has_wifi", "has_ac", "has_kitchen", "has_tv", "has_washer", "has_dryer", "has_elevator"],
        "amenities_count": 22,
    },
    {
        "id": "sf_luxury",
        "label": "Pacific Heights Condo (SF)",
        "city": "SF",
        "latitude": 37.7925,
        "longitude": -122.4382,
        "property_type": "Condominium",
        "room_type": "Entire home/apt",
        "bed_type": "Real Bed",
        "cancellation_policy": "strict",
        "accommodates": 6,
        "bedrooms": 3,
        "beds": 3,
        "bathrooms": 2.5,
        "review_scores_rating": 99,
        "number_of_reviews": 68,
        "host_response_rate": 100,
        "host_tenure_years": 6.0,
        "description_len": 1650,
        "cleaning_fee": True,
        "instant_bookable": False,
        "host_identity_verified": True,
        "host_has_profile_pic": True,
        "amenities": ["has_wifi", "has_kitchen", "has_parking", "has_tv", "has_washer", "has_dryer", "has_gym"],
        "amenities_count": 26,
    },
    {
        "id": "la_villa",
        "label": "Hollywood Hills Villa (LA)",
        "city": "LA",
        "latitude": 34.1184,
        "longitude": -118.3520,
        "property_type": "Villa",
        "room_type": "Entire home/apt",
        "bed_type": "Real Bed",
        "cancellation_policy": "strict",
        "accommodates": 8,
        "bedrooms": 4,
        "beds": 5,
        "bathrooms": 3.5,
        "review_scores_rating": 98,
        "number_of_reviews": 31,
        "host_response_rate": 98,
        "host_tenure_years": 5.0,
        "description_len": 1900,
        "cleaning_fee": True,
        "instant_bookable": False,
        "host_identity_verified": True,
        "host_has_profile_pic": True,
        "amenities": ["has_wifi", "has_ac", "has_kitchen", "has_parking", "has_tv", "has_washer", "has_dryer", "has_pool"],
        "amenities_count": 30,
    },
    {
        "id": "chi_budget",
        "label": "Budget Private Room (Chicago)",
        "city": "Chicago",
        "latitude": 41.9099,
        "longitude": -87.6628,
        "property_type": "Apartment",
        "room_type": "Private room",
        "bed_type": "Real Bed",
        "cancellation_policy": "flexible",
        "accommodates": 2,
        "bedrooms": 1,
        "beds": 1,
        "bathrooms": 1.0,
        "review_scores_rating": 91,
        "number_of_reviews": 12,
        "host_response_rate": 95,
        "host_tenure_years": 2.0,
        "description_len": 650,
        "cleaning_fee": False,
        "instant_bookable": True,
        "host_identity_verified": True,
        "host_has_profile_pic": True,
        "amenities": ["has_wifi", "has_ac", "has_kitchen"],
        "amenities_count": 11,
    },
]


class AirbnbPricePredictor:
    """Loads Colab-trained MLP and TabNet artifacts and serves predictions + local XAI."""

    def __init__(self, artifacts_dir: str | Path):
        self.artifacts_dir = Path(artifacts_dir)
        arts = load_artifacts(self.artifacts_dir)
        self.mlp_model = arts["mlp_model"]
        self.mlp_config = arts["mlp_config"]
        self.mlp_preprocessor = arts["mlp_preprocessor"]
        self.tabnet_model = arts["tabnet_model"]
        self.tabnet_num_pipe = arts["tabnet_num_pipe"]
        self.tabnet_cat_pipe = arts["tabnet_cat_pipe"]
        self.feature_metadata = arts["feature_metadata"]
        self.metrics_comparison = arts["metrics_comparison"]

        self.mlp_feature_names = list(self.mlp_preprocessor.get_feature_names_out())
        self.tabnet_feature_names = NUMERIC_FEATURES + CATEGORICAL_FEATURES
        self.top_property_types = self.feature_metadata["top_property_types"]

    def _build_raw_row(
        self,
        payload: dict[str, Any],
        room_type_override: str | None = None,
        city_override: str | None = None,
    ) -> dict[str, Any]:
        medians = self.feature_metadata["numeric_medians"]
        city = city_override or str(payload.get("city", "NYC"))
        centroid = self.feature_metadata["city_centroids"].get(city, {"latitude": 40.7239, "longitude": -73.9568})
        lat = centroid["latitude"] if city_override else float(payload.get("latitude", centroid["latitude"]))
        lon = centroid["longitude"] if city_override else float(payload.get("longitude", centroid["longitude"]))

        selected_amenities = set(payload.get("amenities", []))
        amenity_tokens = []
        for key, keywords in TOP_AMENITIES.items():
            if key in selected_amenities:
                amenity_tokens.append(f'"{keywords[0].title()}"')

        target_count = int(payload.get("amenities_count", max(len(amenity_tokens), 12)))
        while len(amenity_tokens) < target_count:
            amenity_tokens.append(f'"StandardFeature{len(amenity_tokens) + 1}"')
        amenities_str = "{" + ",".join(amenity_tokens) + "}"

        tenure_years = float(payload.get("host_tenure_years", medians.get("host_tenure_years", 3.3)))
        ref_date = datetime(2018, 1, 1)
        host_since_str = (ref_date - timedelta(days=int(round(max(0.0, tenure_years) * 365.25)))).strftime("%Y-%m-%d")

        desc_len = int(payload.get("description_len", medians.get("description_len", 1000)))
        desc_str = "x" * max(0, desc_len)

        return {
            "property_type": str(payload.get("property_type", "Apartment")),
            "room_type": room_type_override or str(payload.get("room_type", "Entire home/apt")),
            "amenities": amenities_str,
            "accommodates": float(payload.get("accommodates", 2)),
            "bathrooms": float(payload.get("bathrooms", 1.0)),
            "bed_type": str(payload.get("bed_type", "Real Bed")),
            "cancellation_policy": str(payload.get("cancellation_policy", "moderate")),
            "cleaning_fee": bool(payload.get("cleaning_fee", True)),
            "city": city,
            "description": desc_str,
            "host_has_profile_pic": "t" if payload.get("host_has_profile_pic", True) else "f",
            "host_identity_verified": "t" if payload.get("host_identity_verified", True) else "f",
            "host_response_rate": f"{float(payload.get('host_response_rate', 100))}%",
            "host_since": host_since_str,
            "instant_bookable": "t" if payload.get("instant_bookable", False) else "f",
            "latitude": lat,
            "longitude": lon,
            "number_of_reviews": float(payload.get("number_of_reviews", 6)),
            "review_scores_rating": float(payload.get("review_scores_rating", 96)),
            "bedrooms": float(payload.get("bedrooms", 1)),
            "beds": float(payload.get("beds", 1)),
        }

    def _compute_mlp_local_xai(self, X_mlp: np.ndarray) -> list[dict[str, Any]]:
        """Compute Gradient x Input attribution on standardized MLP features, grouped by parent feature."""
        x_t = torch.tensor(X_mlp, dtype=torch.float32, requires_grad=True)
        self.mlp_model.zero_grad()
        pred = self.mlp_model(x_t)
        pred.sum().backward()

        grad = x_t.grad.detach().numpy()[0]
        inp = x_t.detach().numpy()[0]
        raw_attr = grad * inp

        grouped: dict[str, float] = {}
        for feat_name, score in zip(self.mlp_feature_names, raw_attr):
            if feat_name.startswith("num__"):
                base = feat_name[len("num__"):]
            elif feat_name.startswith("cat__"):
                rest = feat_name[len("cat__"):]
                base = next((c for c in CATEGORICAL_FEATURES if rest.startswith(c + "_")), rest)
            else:
                base = feat_name
            grouped[base] = grouped.get(base, 0.0) + float(score)

        items = [
            {
                "feature": k,
                "label": FRIENDLY_LABELS.get(k, k),
                "impact": round(v, 4),
                "abs_impact": round(abs(v), 4),
                "direction": "up" if v >= 0 else "down",
            }
            for k, v in grouped.items()
        ]
        items.sort(key=lambda d: d["abs_impact"], reverse=True)
        return items[:10]

    def _compute_tabnet_local_xai(self, X_tab: np.ndarray) -> list[dict[str, Any]]:
        """Extract local attention explanation mask from TabNet for the current listing."""
        m_explain, _masks = self.tabnet_model.explain(X_tab)
        scores = np.asarray(m_explain[0], dtype=np.float64)
        total = float(scores.sum()) or 1.0
        norm_pct = (scores / total) * 100.0

        items = [
            {
                "feature": feat,
                "label": FRIENDLY_LABELS.get(feat, feat),
                "attention_pct": round(float(pct), 2),
            }
            for feat, pct in zip(self.tabnet_feature_names, norm_pct)
        ]
        items.sort(key=lambda d: d["attention_pct"], reverse=True)
        return items[:10]

    def _batch_predict(self, raw_rows: list[dict[str, Any]]) -> list[dict[str, float]]:
        """Predict MLP, TabNet and Ensemble USD prices for many raw rows in one pass."""
        feat = engineer_features(pd.DataFrame(raw_rows), self.top_property_types)[ALL_FEATURES]
        X_mlp_b = self.mlp_preprocessor.transform(feat).astype(np.float32)
        with torch.no_grad():
            mlp_logs = self.mlp_model(torch.from_numpy(X_mlp_b)).numpy().reshape(-1)
        X_tab_b = transform_for_tabnet(
            feat, self.tabnet_num_pipe, self.tabnet_cat_pipe, NUMERIC_FEATURES, CATEGORICAL_FEATURES
        )
        tab_logs = self.tabnet_model.predict(X_tab_b).reshape(-1)
        out = []
        for m_l, t_l in zip(mlp_logs, tab_logs):
            e_l = 0.5 * float(m_l) + 0.5 * float(t_l)
            out.append({
                "mlp_usd": round(float(np.exp(np.clip(m_l, 0, 10))), 2),
                "tabnet_usd": round(float(np.exp(np.clip(t_l, 0, 10))), 2),
                "ensemble_usd": round(float(np.exp(np.clip(e_l, 0, 10))), 2),
            })
        return out

    def predict_and_explain(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run MLP, TabNet, Ensemble predictions, local XAI, and room-type what-if analysis."""
        raw_df = pd.DataFrame([self._build_raw_row(payload)])
        df_feat = engineer_features(raw_df, self.top_property_types)
        X_in = df_feat[ALL_FEATURES]

        X_mlp = self.mlp_preprocessor.transform(X_in).astype(np.float32)
        with torch.no_grad():
            mlp_log = float(self.mlp_model(torch.from_numpy(X_mlp)).item())

        X_tab = transform_for_tabnet(
            X_in,
            self.tabnet_num_pipe,
            self.tabnet_cat_pipe,
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
        )
        tabnet_log = float(self.tabnet_model.predict(X_tab).squeeze())
        ensemble_log = 0.5 * mlp_log + 0.5 * tabnet_log

        mlp_usd = float(np.exp(np.clip(mlp_log, 0, 10)))
        tabnet_usd = float(np.exp(np.clip(tabnet_log, 0, 10)))
        ensemble_usd = float(np.exp(np.clip(ensemble_log, 0, 10)))

        # What-if analysis across all 3 room types
        room_types = self.feature_metadata["categorical_options"]["room_type_clean"]
        whatif_raw = pd.DataFrame([self._build_raw_row(payload, room_type_override=rt) for rt in room_types])
        whatif_feat = engineer_features(whatif_raw, self.top_property_types)[ALL_FEATURES]
        X_whatif_mlp = self.mlp_preprocessor.transform(whatif_feat).astype(np.float32)
        with torch.no_grad():
            whatif_mlp_logs = self.mlp_model(torch.from_numpy(X_whatif_mlp)).numpy()
        X_whatif_tab = transform_for_tabnet(
            whatif_feat, self.tabnet_num_pipe, self.tabnet_cat_pipe, NUMERIC_FEATURES, CATEGORICAL_FEATURES
        )
        whatif_tab_logs = self.tabnet_model.predict(X_whatif_tab).squeeze(-1)

        whatif_room_types = []
        for idx, rt in enumerate(room_types):
            ens_l = 0.5 * float(whatif_mlp_logs[idx]) + 0.5 * float(whatif_tab_logs[idx])
            whatif_room_types.append({
                "room_type": rt,
                "mlp_usd": round(float(np.exp(whatif_mlp_logs[idx])), 2),
                "tabnet_usd": round(float(np.exp(whatif_tab_logs[idx])), 2),
                "ensemble_usd": round(float(np.exp(ens_l)), 2),
            })

        # Live benchmark across major cities (NYC, SF, LA) for current property
        bench_cities = ["NYC", "SF", "LA"]
        bench_raw = pd.DataFrame([self._build_raw_row(payload, city_override=c) for c in bench_cities])
        bench_feat = engineer_features(bench_raw, self.top_property_types)[ALL_FEATURES]
        X_bench_mlp = self.mlp_preprocessor.transform(bench_feat).astype(np.float32)
        with torch.no_grad():
            bench_mlp_logs = self.mlp_model(torch.from_numpy(X_bench_mlp)).numpy()
        X_bench_tab = transform_for_tabnet(
            bench_feat, self.tabnet_num_pipe, self.tabnet_cat_pipe, NUMERIC_FEATURES, CATEGORICAL_FEATURES
        )
        bench_tab_logs = self.tabnet_model.predict(X_bench_tab).squeeze(-1)

        city_benchmarks = []
        for idx, c in enumerate(bench_cities):
            ens_l = 0.5 * float(bench_mlp_logs[idx]) + 0.5 * float(bench_tab_logs[idx])
            city_benchmarks.append({
                "city": c,
                "mlp_usd": round(float(np.exp(bench_mlp_logs[idx])), 2),
                "tabnet_usd": round(float(np.exp(bench_tab_logs[idx])), 2),
                "ensemble_usd": round(float(np.exp(ens_l)), 2),
            })

        # City x Room-type matrix (all 6 cities, 3 room types) for the dashboard table
        all_cities = self.feature_metadata["categorical_options"]["city_clean"]
        matrix_rows, matrix_keys = [], []
        for c in all_cities:
            for rt in room_types:
                matrix_rows.append(self._build_raw_row(payload, room_type_override=rt, city_override=c))
                matrix_keys.append((c, rt))
        matrix_preds = self._batch_predict(matrix_rows)
        city_room_matrix: dict[str, dict[str, dict[str, float]]] = {}
        for (c, rt), pred in zip(matrix_keys, matrix_preds):
            city_room_matrix.setdefault(c, {})[rt] = pred

        # Guest-capacity sensitivity (1..12 guests) keeping all other inputs fixed
        guest_range = list(range(1, 13))
        sens_rows = [self._build_raw_row({**payload, "accommodates": g}) for g in guest_range]
        sens_preds = self._batch_predict(sens_rows)
        guest_sensitivity = [{"guests": g, **p} for g, p in zip(guest_range, sens_preds)]

        mlp_xai = self._compute_mlp_local_xai(X_mlp)
        tabnet_xai = self._compute_tabnet_local_xai(X_tab)

        return {
            "city_room_matrix": city_room_matrix,
            "guest_sensitivity": guest_sensitivity,
            "predictions": {
                "mlp": {
                    "log_price": round(mlp_log, 4),
                    "usd": round(mlp_usd, 2),
                    "idr": int(round(mlp_usd * USD_TO_IDR)),
                },
                "tabnet": {
                    "log_price": round(tabnet_log, 4),
                    "usd": round(tabnet_usd, 2),
                    "idr": int(round(tabnet_usd * USD_TO_IDR)),
                },
                "ensemble": {
                    "log_price": round(ensemble_log, 4),
                    "usd": round(ensemble_usd, 2),
                    "idr": int(round(ensemble_usd * USD_TO_IDR)),
                },
                "delta_usd": round(abs(mlp_usd - tabnet_usd), 2),
            },
            "xai": {
                "mlp_local": mlp_xai,
                "tabnet_local": tabnet_xai,
            },
            "what_if_room_types": whatif_room_types,
            "city_benchmarks": city_benchmarks,
            "engineered_summary": {
                "amenities_count": int(df_feat["amenities_count"].iloc[0]),
                "guests_per_bedroom": round(float(df_feat["guests_per_bedroom"].iloc[0]), 2),
                "beds_per_bedroom": round(float(df_feat["beds_per_bedroom"].iloc[0]), 2),
            },
        }
