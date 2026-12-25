"""Shared feature engineering definitions and transformations for training and inference."""

import re
import numpy as np
import pandas as pd

TOP_AMENITIES: dict[str, list[str]] = {
    "has_wifi": ["wireless internet", "wifi"],
    "has_ac": ["air conditioning"],
    "has_kitchen": ["kitchen"],
    "has_parking": ["free parking on premises", "parking"],
    "has_tv": ["tv", "cable tv"],
    "has_washer": ["washer"],
    "has_dryer": ["dryer"],
    "has_pool": ["pool"],
    "has_elevator": ["elevator", "elevator in building"],
    "has_gym": ["gym"],
}

NUMERIC_FEATURES: list[str] = [
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "latitude",
    "longitude",
    "number_of_reviews",
    "review_scores_rating",
    "host_response_rate_num",
    "host_tenure_years",
    "amenities_count",
    "guests_per_bedroom",
    "beds_per_bedroom",
    "description_len",
    "cleaning_fee_bin",
    "host_has_profile_pic_bin",
    "host_identity_verified_bin",
    "instant_bookable_bin",
    "has_reviews",
] + list(TOP_AMENITIES.keys())

CATEGORICAL_FEATURES: list[str] = [
    "city_clean",
    "room_type_clean",
    "property_type_clean",
    "bed_type_clean",
    "cancellation_policy_clean",
]

ALL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL: str = "log_price"


def _to_binary(series: pd.Series) -> pd.Series:
    """Convert boolean-like string/bool series ('t'/'f', 'True'/'False', '1'/'0') to 1.0/0.0."""
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"t": 1.0, "true": 1.0, "1": 1.0, "f": 0.0, "false": 0.0, "0": 0.0})
    )


def engineer_features(df_in: pd.DataFrame, top_property_types: list[str]) -> pd.DataFrame:
    """Apply deterministic feature engineering to raw Airbnb listing data."""
    df = df_in.copy()

    if TARGET_COL in df.columns:
        df = df[df[TARGET_COL].notna() & (df[TARGET_COL] > 0)].copy()

    df["cleaning_fee_bin"] = _to_binary(df["cleaning_fee"])
    df["host_has_profile_pic_bin"] = _to_binary(df["host_has_profile_pic"])
    df["host_identity_verified_bin"] = _to_binary(df["host_identity_verified"])
    df["instant_bookable_bin"] = _to_binary(df["instant_bookable"])

    df["host_response_rate_num"] = (
        df["host_response_rate"]
        .astype(str)
        .str.replace("%", "", regex=False)
        .replace("nan", np.nan)
    )
    df["host_response_rate_num"] = pd.to_numeric(df["host_response_rate_num"], errors="coerce")

    amenities_str = df["amenities"].fillna("").astype(str)
    amenities_lower = amenities_str.str.lower()
    df["amenities_count"] = amenities_str.apply(
        lambda s: 0 if s in ("", "{}") else len([x for x in s.strip("{}").split(",") if x.strip()])
    )
    for col_name, keywords in TOP_AMENITIES.items():
        pattern = "|".join(re.escape(k) for k in keywords)
        df[col_name] = amenities_lower.str.contains(pattern, regex=True).astype(float)

    ref_date = pd.Timestamp("2018-01-01")
    host_since_dt = pd.to_datetime(df["host_since"], errors="coerce")
    df["host_tenure_years"] = ((ref_date - host_since_dt).dt.days / 365.25).clip(lower=0)
    df["has_reviews"] = (df["number_of_reviews"].fillna(0) > 0).astype(float)

    bedrooms_safe = df["bedrooms"].fillna(1).replace(0, 0.5)
    df["guests_per_bedroom"] = df["accommodates"].fillna(1) / bedrooms_safe
    df["beds_per_bedroom"] = df["beds"].fillna(1) / bedrooms_safe
    df["description_len"] = df["description"].fillna("").astype(str).str.len().astype(float)

    df["property_type_clean"] = np.where(
        df["property_type"].isin(top_property_types),
        df["property_type"],
        "Other",
    )
    df["room_type_clean"] = df["room_type"].fillna("Entire home/apt").astype(str)
    df["bed_type_clean"] = df["bed_type"].fillna("Real Bed").astype(str)
    df["cancellation_policy_clean"] = df["cancellation_policy"].fillna("moderate").astype(str)
    df["city_clean"] = df["city"].fillna("NYC").astype(str)

    return df
