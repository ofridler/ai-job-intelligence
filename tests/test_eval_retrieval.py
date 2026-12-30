import pytest

from scripts.eval_retrieval import (
    first_hit_rank,
    in_expected_order,
    load_cases,
    mean_metrics,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


@pytest.mark.parametrize(
    ("expected", "got", "k", "recall", "precision"),
    [
        (["a"], ["a", "b", "c"], 1, 1.0, 1.0),
        (["a"], ["b", "a", "c"], 1, 0.0, 0.0),
        (["a"], ["b", "a", "c"], 3, 1.0, 1 / 3),
        (["a", "b"], ["a", "b", "c"], 1, 0.5, 1.0),
        (["a", "b"], ["c", "b", "d", "a"], 3, 0.5, 1 / 3),  # "a" is outside the top 3
        (["a"], ["a"], 3, 1.0, 1 / 3),  # short list: still divided by k
        (["a"], [], 3, 0.0, 0.0),
    ],
)
def test_recall_and_precision(expected, got, k, recall, precision):
    assert recall_at_k(expected, got, k) == pytest.approx(recall)
    assert precision_at_k(expected, got, k) == pytest.approx(precision)


@pytest.mark.parametrize(
    ("expected", "got", "rank", "reciprocal"),
    [
        (["a"], ["a", "b"], 1, 1.0),
        (["a"], ["b", "c", "a"], 3, 1 / 3),
        (["a", "b"], ["c", "b", "a"], 2, 0.5),  # any expected item counts
        (["a"], ["b"], None, 0.0),
        (["a"], [], None, 0.0),
    ],
)
def test_first_hit_and_reciprocal_rank(expected, got, rank, reciprocal):
    assert first_hit_rank(expected, got) == rank
    assert reciprocal_rank(expected, got) == pytest.approx(reciprocal)


def test_in_expected_order():
    assert in_expected_order(["a", "b"], ["a", "c", "b"])
    assert not in_expected_order(["a", "b"], ["b", "a"])
    assert not in_expected_order(["a", "b"], ["a"])


def test_mean_metrics_averages_over_cases():
    metrics = mean_metrics([(["a"], ["a", "b", "c"]), (["a", "b"], ["c", "a", "b"])])
    assert metrics == pytest.approx(
        {"recall@1": 0.5, "recall@3": 1.0, "precision@3": 0.5, "MRR": 0.75}
    )


def test_mean_metrics_rejects_no_cases():
    with pytest.raises(ValueError):
        mean_metrics([])


def test_case_file_is_valid_and_mixed():
    cases = load_cases()
    assert len(cases) == 10
    assert len({c.query for c in cases}) == 10
    hebrew = [c for c in cases if any("\u0590" <= ch <= "\u05ff" for ch in c.query)]
    assert 0 < len(hebrew) < 10
    used = {name for c in cases for name in c.filters}
    assert used == {"remote_policy", "skill", "max_years_experience"}
