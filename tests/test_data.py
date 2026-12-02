"""Checks on the committed data files that the app loads at startup."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from matching import LIFESTYLE_COLS, category_options, encode_candidates, encode_user

DATA = Path(__file__).resolve().parent.parent / "data"
CSV = DATA / "okcupid_cleaned.csv"
EMBEDDINGS = DATA / "okcupid_essay_embeddings_v2.npy"
REQUIRED = ["sex", "orientation", "age", "job_grouped", "persona_name", *LIFESTYLE_COLS]


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(CSV)


def test_schema_and_no_free_text(df):
    assert list(df.columns) == REQUIRED[:3] + ["job_grouped"] + LIFESTYLE_COLS + ["persona_name"]
    assert not any(col.startswith("essay") for col in df.columns), "raw essays must not be shipped"
    assert df[REQUIRED].notna().all().all()
    assert set(df["sex"]) <= {"m", "f"}
    assert set(df["orientation"]) <= {"straight", "gay", "bisexual"}
    assert df["age"].between(18, 100).all()


def test_every_form_choice_is_encodable(df):
    """Each choice the UI offers must either hit a one-hot column or be the field's baseline."""
    _, columns = encode_candidates(df)
    for col in LIFESTYLE_COLS:
        baseline = sorted(df[col].astype(str).unique())[0]
        for value in category_options(df, col):
            vec = encode_user({col: value}, columns)
            assert vec.any() or value == baseline, f"{col}={value!r} is silently ignored"


def test_embeddings_align_with_rows(df):
    if EMBEDDINGS.stat().st_size < 1024:
        pytest.skip("embeddings are a Git LFS pointer; run `git lfs pull`")
    emb = np.load(EMBEDDINGS, mmap_mode="r")
    assert emb.shape == (len(df), 384)
