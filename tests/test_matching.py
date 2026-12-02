import numpy as np
import pandas as pd

from matching import category_options, encode_candidates, encode_user, get_eligible_candidates, recommend_for_new_user, rerank_recommendations

COLS = ["body_type", "diet_type", "drink_frequency", "drugs", "smokes", "sign_seriousness", "religious_seriousness"]


def frame():
    rows = [
        ("m", "straight", 30, "fit", "anything", "often", "never", "no", "x", "y", "A"),
        ("f", "straight", 31, "fit", "anything", "often", "never", "no", "x", "y", "A"),
        ("f", "gay", 29, "thin", "vegan", "rarely", "sometimes", "yes", "x", "y", "B"),
        ("m", "gay", 40, "thin", "vegan", "rarely", "sometimes", "yes", "x", "y", "B"),
        ("m", "bisexual", 33, "fit", "vegan", "often", "never", "no", "x", "y", "C"),
        ("f", "bisexual", 27, "average", "anything", "rarely", "never", "no", "x", "y", "C"),
    ]
    return pd.DataFrame(rows, columns=["sex", "orientation", "age", *COLS, "persona_name"])


class FakeModel:
    def encode(self, texts):
        return np.ones((len(texts), 4))


def test_user_encoding_matches_candidate_columns():
    df = frame()
    matrix, columns = encode_candidates(df)
    user = df.iloc[2].to_dict()
    np.testing.assert_array_equal(encode_user(user, columns)[0], matrix[2])
    assert encode_user(user, columns).any(), "single-row encoding must not be all zeros"


def test_orientation_filter_is_mutual():
    df = frame()
    assert set(get_eligible_candidates("m", "straight", df).index) == {1, 5}
    assert set(get_eligible_candidates("m", "gay", df).index) == {3, 4}
    assert set(get_eligible_candidates("f", "gay", df).index) == {2, 5}
    assert set(get_eligible_candidates("f", "bisexual", df).index) == {0, 2, 4, 5}


def test_identical_lifestyle_scores_highest():
    df = frame()
    matrix, columns = encode_candidates(df)
    user = {"sex": "m", "orientation": "straight", "age": 30, "essays": "hi", **df.loc[1, COLS].to_dict()}
    recs = recommend_for_new_user(user, FakeModel(), df, np.ones((len(df), 4)), matrix, columns)
    assert recs.index[0] == 1


def test_rerank_does_not_mutate_input():
    df = frame()
    recs = df.assign(score=0.5)
    out = rerank_recommendations(recs, likes=[0], dislikes=[2], df=df)
    assert (recs["score"] == 0.5).all()
    assert out.loc[0, "score"] > out.loc[2, "score"]


def test_rerank_without_feedback_is_identity():
    df = frame()
    recs = df.assign(score=0.5)
    assert rerank_recommendations(recs, likes=[], dislikes=[], df=df) is recs


def test_no_compatible_candidates_returns_empty_frame_with_score():
    df = frame().iloc[:1]  # a single straight man
    matrix, columns = encode_candidates(df)
    user = {"sex": "m", "orientation": "straight", "age": 30, "essays": "hi", **df.loc[0, COLS].to_dict()}
    recs = recommend_for_new_user(user, FakeModel(), df, np.ones((1, 4)), matrix, columns)
    assert recs.empty and "score" in recs.columns


def test_scores_are_weighted_sum_in_unit_interval_and_sorted():
    df = frame()
    matrix, columns = encode_candidates(df)
    user = {"sex": "f", "orientation": "bisexual", "age": 30, "essays": "hi", **df.loc[5, COLS].to_dict()}
    recs = recommend_for_new_user(user, FakeModel(), df, np.ones((len(df), 4)), matrix, columns)
    assert recs["score"].between(0, 1).all()
    assert recs["score"].is_monotonic_decreasing
    # Identical lifestyle and an age gap of 3 gives 0.5 + 0.3 + 0.2 * exp(-0.3).
    assert np.isclose(recs.loc[5, "score"], 0.5 + 0.3 + 0.2 * np.exp(-0.3))


def test_category_options_cover_exactly_the_data_values():
    df = frame()
    options = category_options(df, "smokes")
    assert set(options) == {"no", "yes"}
    assert all(isinstance(label, str) and label for label in options.values())
