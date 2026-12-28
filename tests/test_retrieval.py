from brandads.retrieval import rrf_fuse


def test_rrf_rewards_agreement_between_rankings():
    dense = ["a", "b", "c"]
    keyword = ["b", "c", "a"]
    assert rrf_fuse([dense, keyword], k=1) == ["b"]