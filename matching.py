"""Pure matching logic for PersonaMatch, kept separate from the Streamlit UI so it can be tested."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity, pairwise_distances

LIFESTYLE_COLS = [
    "body_type",
    "diet_type",
    "drink_frequency",
    "drugs",
    "smokes",
    "sign_seriousness",
    "religious_seriousness",
]
WEIGHTS = {"personality": 0.50, "lifestyle": 0.30, "demographics": 0.20}
LIKE_BOOST = 0.15
DISLIKE_PENALTY = 0.20

# Display labels for the categories that occur in the data; anything unlisted
# falls back to a title-cased version of the raw value.
DISPLAY_LABELS = {
    "unknown": "Prefer not to say",
    "uses_drugs": "Yes",
    "smoker": "Yes",
    "laughing": "Not religious / laughing about it",
    "a little extra": "A little extra",
}


def category_options(df: pd.DataFrame, col: str) -> dict[str, str]:
    """Map every value of ``col`` that occurs in the data to a display label.

    Form choices must be exactly the categories the candidates were encoded with;
    a value the data never contains has no one-hot column and is silently ignored
    by the lifestyle score.
    """
    values = df[col].dropna().astype(str).value_counts().index
    return {v: DISPLAY_LABELS.get(v, v.replace("_", " ").capitalize()) for v in values}


def encode_candidates(df: pd.DataFrame) -> tuple[np.ndarray, pd.Index]:
    """One-hot encode candidate lifestyle fields; the first category of each field is the baseline."""
    encoded = pd.get_dummies(df[LIFESTYLE_COLS], drop_first=True, dtype=bool)
    return encoded.to_numpy(), encoded.columns


def encode_user(user: dict, columns: pd.Index) -> np.ndarray:
    """Encode one user with exactly the candidate columns.

    Calling ``pd.get_dummies(..., drop_first=True)`` on a single row drops every
    column (each field has only one observed value), which made the user's
    lifestyle vector all zeros. Build the indicator directly instead; a value
    equal to a field's baseline category correctly maps to all zeros for that field.
    """
    present = {f"{col}_{user[col]}" for col in LIFESTYLE_COLS if col in user}
    return np.array([[name in present for name in columns]], dtype=bool)


def compatible(user_sex: str, user_orientation: str, sex: pd.Series, orientation: pd.Series) -> pd.Series:
    """Mutual sex/orientation compatibility between the user and each candidate."""
    same_sex = sex == user_sex
    # The user must be interested in the candidate's sex ...
    if user_orientation == "straight":
        user_ok = ~same_sex
    elif user_orientation == "gay":
        user_ok = same_sex
    else:  # bisexual
        user_ok = pd.Series(True, index=sex.index)
    # ... and the candidate must be interested in the user's sex.
    cand_ok = np.where(same_sex, orientation.isin(["gay", "bisexual"]), orientation.isin(["straight", "bisexual"]))
    return user_ok & cand_ok


def get_eligible_candidates(user_sex: str, user_orientation: str, df: pd.DataFrame) -> pd.DataFrame:
    return df[compatible(user_sex, user_orientation, df["sex"], df["orientation"])]


def recommend_for_new_user(
    user: dict,
    model,
    df: pd.DataFrame,
    essay_embeddings: np.ndarray,
    lifestyle_matrix: np.ndarray,
    lifestyle_columns: pd.Index,
    num_recs: int = 200,
) -> pd.DataFrame:
    """Rank eligible candidates by weighted personality, lifestyle and age similarity.

    ``df`` must keep its default RangeIndex so that index labels address rows of
    ``essay_embeddings`` and ``lifestyle_matrix``.
    """
    candidates = get_eligible_candidates(user["sex"], user["orientation"], df).copy()
    if candidates.empty:
        return candidates.assign(score=pd.Series(dtype=float))
    rows = candidates.index.to_numpy()
    target_embedding = np.asarray(model.encode([user["essays"]])).reshape(1, -1)
    personality = cosine_similarity(target_embedding, essay_embeddings[rows]).ravel()
    target_lifestyle = encode_user(user, lifestyle_columns)
    candidate_lifestyle = lifestyle_matrix[rows].astype(bool)
    if target_lifestyle.any():
        lifestyle = 1 - pairwise_distances(target_lifestyle, candidate_lifestyle, metric="jaccard").ravel()
    else:
        # All-baseline user: Jaccard is undefined, so score agreement on baselines.
        lifestyle = (~candidate_lifestyle.any(axis=1)).astype(float)
    demographics = np.exp(-0.1 * np.abs(user["age"] - candidates["age"].to_numpy()))
    candidates["score"] = (
        WEIGHTS["personality"] * personality
        + WEIGHTS["lifestyle"] * lifestyle
        + WEIGHTS["demographics"] * demographics
    )
    return candidates.sort_values("score", ascending=False).head(num_recs)


def rerank_recommendations(recs: pd.DataFrame, likes: list, dislikes: list, df: pd.DataFrame) -> pd.DataFrame:
    """Shift scores toward liked personas and away from disliked ones."""
    if not likes and not dislikes:
        return recs
    recs = recs.copy()
    adjust = np.zeros(len(recs))
    if likes:
        adjust += np.where(recs["persona_name"].isin(df.loc[likes, "persona_name"].unique()), LIKE_BOOST, 0)
    if dislikes:
        adjust -= np.where(recs["persona_name"].isin(df.loc[dislikes, "persona_name"].unique()), DISLIKE_PENALTY, 0)
    recs["score"] += adjust
    return recs.sort_values("score", ascending=False)
