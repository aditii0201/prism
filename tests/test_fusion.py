"""Unit tests for hybrid fusion. Runs with no model weights — pure logic.

Also includes an end-to-end sanity check that wires REAL BM25 (rank_bm25) to a
tiny toy corpus, proving the sparse side + fusion behave sensibly together.
"""
import math

from rank_bm25 import BM25Okapi

from prism.fusion import Scored, reciprocal_rank_fusion, weighted_fusion


def test_rrf_rewards_agreement():
    # doc "a" is top of BOTH lists -> should win.
    dense = [Scored("a", 0.9), Scored("b", 0.8), Scored("c", 0.1)]
    sparse = [Scored("a", 5.0), Scored("c", 4.0), Scored("b", 1.0)]
    fused = reciprocal_rank_fusion(dense, sparse, k=60)
    assert fused[0].doc_id == "a"
    # RRF score for "a" = 1/61 + 1/61
    assert math.isclose(fused[0].score, 2 / 61, rel_tol=1e-9)


def test_rrf_handles_disjoint_lists():
    dense = [Scored("a", 0.9)]
    sparse = [Scored("z", 3.0)]
    fused = reciprocal_rank_fusion(dense, sparse)
    ids = {s.doc_id for s in fused}
    assert ids == {"a", "z"}
    # both were rank 1 in their only list -> equal scores
    assert math.isclose(fused[0].score, fused[1].score, rel_tol=1e-9)


def test_rrf_top_n_truncates():
    dense = [Scored(str(i), 1.0 / (i + 1)) for i in range(10)]
    sparse = [Scored(str(i), float(10 - i)) for i in range(10)]
    fused = reciprocal_rank_fusion(dense, sparse, top_n=3)
    assert len(fused) == 3


def test_weighted_alpha_extremes():
    dense = [Scored("a", 0.9), Scored("b", 0.1)]
    sparse = [Scored("b", 9.0), Scored("a", 1.0)]
    # alpha=1 -> dense only -> "a" wins; alpha=0 -> sparse only -> "b" wins
    assert weighted_fusion(dense, sparse, alpha=1.0)[0].doc_id == "a"
    assert weighted_fusion(dense, sparse, alpha=0.0)[0].doc_id == "b"


def test_weighted_rejects_bad_alpha():
    try:
        weighted_fusion([], [], alpha=1.5)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_end_to_end_with_real_bm25():
    """Prove the sparse leg works with a real BM25 impl, then fuse with a
    stand-in dense ranking. This mirrors what index.py/retrieve.py will do."""
    corpus = [
        "the revenue grew 12 percent in the fourth quarter",
        "operating costs fell due to supply chain improvements",
        "the board approved a new dividend policy",
        "quarterly revenue and profit margins by region",
    ]
    tokenized = [d.split() for d in corpus]
    bm25 = BM25Okapi(tokenized)

    query = "quarterly revenue"
    bm25_scores = bm25.get_scores(query.split())
    sparse = [Scored(str(i), float(s)) for i, s in enumerate(bm25_scores)]

    # Pretend the dense retriever liked doc 0 and doc 3 (both about revenue).
    dense = [Scored("0", 0.71), Scored("3", 0.69), Scored("1", 0.10)]

    fused = reciprocal_rank_fusion(dense, sparse, top_n=4)
    top_ids = [s.doc_id for s in fused[:2]]
    # The two revenue docs (0 and 3) should surface at the top.
    assert set(top_ids) == {"0", "3"}


if __name__ == "__main__":
    import sys
    import traceback

    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL  {t.__name__}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
