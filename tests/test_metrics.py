from evalkit.metrics import ndcg_at_k, recall_at_k


def test_recall_perfect():
    assert recall_at_k(["a", "b", "c"], {"a", "b"}, 3) == 1.0


def test_recall_partial():
    assert recall_at_k(["a", "x", "y"], {"a", "b"}, 3) == 0.5


def test_recall_respects_k():
    assert recall_at_k(["x", "a"], {"a"}, 1) == 0.0


def test_recall_empty_relevant_is_zero():
    assert recall_at_k(["a", "b"], set(), 10) == 0.0


def test_ndcg_perfect_is_one():
    assert ndcg_at_k(["a", "b"], {"a", "b"}, 10) == 1.0


def test_ndcg_penalises_rank():
    good = ndcg_at_k(["a", "x"], {"a"}, 10)
    bad = ndcg_at_k(["x", "a"], {"a"}, 10)
    assert good > bad


def test_ndcg_no_hits_is_zero():
    assert ndcg_at_k(["x", "y"], {"a"}, 10) == 0.0


def test_ndcg_second_position_exact_value():
    # Single relevant doc at rank 2: DCG = 1/log2(3), IDCG = 1/log2(2) = 1.
    assert ndcg_at_k(["x", "a"], {"a"}, 10) == 1 / 1.584962500721156
