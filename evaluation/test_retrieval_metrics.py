import math
import pytest
from evaluation.retrieval_metrics import score


def test_empty_results():
    assert all(value == 0 for value in score([], {"a": 1}).values())


def test_multiple_relevant_chunks():
    result = score(["x", "b", "a"], {"a": 1, "b": 1})
    assert result["Recall@1"] == result["Hit@1"] == 0
    assert result["Recall@3"] == result["Hit@5"] == 1
    assert result["MRR"] == .5
    assert result["nDCG@5"] == pytest.approx((1/math.log2(3) + .5)/(1 + 1/math.log2(3)))


def test_duplicate_id_rejected():
    with pytest.raises(ValueError, match="DUPLICATE"):
        score(["a", "a"], {"a": 1})


@pytest.mark.parametrize("label", [{}, {"a": 0}, {"a": True}, {"a": "1"}, {"": 1}, None])
def test_invalid_labels_rejected(label):
    with pytest.raises(ValueError):
        score([], label)


def test_rank_five_boundary():
    assert score(["a", "b", "c", "d", "x"], {"x": 1})["MRR"] == .2
    assert score(["a", "b", "c", "d", "e", "x"], {"x": 1})["MRR"] == 0
