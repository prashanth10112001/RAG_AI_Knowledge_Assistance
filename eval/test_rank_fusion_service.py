import sys
import math
from copy import deepcopy
from pathlib import Path

import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.config import settings

from app.db.session import engine, SessionLocal

from app.repositories.chunk_repository import ChunkRepository

from app.repositories.retrieval_repository import RetrievalRepository

from app.services.rank_fusion_service import RankFusionService

from legacy.retrieval import reciprocal_rank_fusion as original_rrf


def get_chunk_ids(results):

    return [chunk["chunk_id"] for chunk in results]


def create_rank_lists():

    vector_results = [
        {"chunk_id": 20, "score": 0.789136},
        {"chunk_id": 22, "score": 0.768693},
        {"chunk_id": 19, "score": 0.739940},
    ]

    keyword_results = [
        {"chunk_id": 22, "keyword_score": 0.08},
        {"chunk_id": 34, "keyword_score": 0.06},
        {"chunk_id": 20, "keyword_score": 0.04},
    ]

    return vector_results, keyword_results


def test_configuration():

    print("\n1. RRF configuration")

    assert settings.rrf_k == 60

    print("RRF constant:", settings.rrf_k)

    print("Configuration: PASSED")


def test_fusion_ranking():

    print("\n2. Reciprocal Rank Fusion ranking")

    vector, keyword = create_rank_lists()

    fused = RankFusionService.reciprocal_rank_fusion([vector, keyword])

    expected_ids = [22, 20, 34, 19]

    assert get_chunk_ids(fused) == expected_ids

    for rank, chunk in enumerate(fused, start=1):
        print(
            f"Rank {rank} | Chunk {chunk['chunk_id']} | RRF: {chunk['rrf_score']:.8f}"
        )

    print("RRF ranking: PASSED")


def test_score_calculation():

    print("\n3. Exact RRF score calculation")

    vector, keyword = create_rank_lists()

    fused = RankFusionService.reciprocal_rank_fusion([vector, keyword])

    score_map = {chunk["chunk_id"]: chunk["rrf_score"] for chunk in fused}

    k = settings.rrf_k

    expected_scores = {
        20: 1 / (k + 1) + 1 / (k + 3),
        22: 1 / (k + 2) + 1 / (k + 1),
        19: 1 / (k + 3),
        34: 1 / (k + 2),
    }

    for chunk_id, expected in expected_scores.items():
        actual = score_map[chunk_id]

        assert math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12)

        print(f"Chunk {chunk_id} | Expected: {expected:.8f} | Actual: {actual:.8f}")

    print("RRF score calculation: PASSED")


def test_metadata_preservation():

    print("\n4. Metadata preservation")

    vector, keyword = create_rank_lists()

    original_vector = deepcopy(vector)

    original_keyword = deepcopy(keyword)

    fused = RankFusionService.reciprocal_rank_fusion([vector, keyword])

    chunk_map = {chunk["chunk_id"]: chunk for chunk in fused}

    assert chunk_map[22]["score"] == 0.768693

    assert chunk_map[22]["keyword_score"] == 0.08

    assert "rrf_score" in chunk_map[22]

    # Keyword-only result does not yet
    # contain a cosine similarity score.

    assert "score" not in chunk_map[34]

    assert "keyword_score" in chunk_map[34]

    assert vector == original_vector

    assert keyword == original_keyword

    print("Vector metadata preserved")

    print("Keyword metadata preserved")

    print("Input lists not modified")

    print("Metadata preservation: PASSED")


def test_duplicate_fusion():

    print("\n5. Cross-list deduplication")

    vector, keyword = create_rank_lists()

    fused = RankFusionService.reciprocal_rank_fusion([vector, keyword])

    chunk_ids = get_chunk_ids(fused)

    assert len(vector) + len(keyword) == 6

    assert len(fused) == 4

    assert len(chunk_ids) == len(set(chunk_ids))

    print("Input candidates: 6")

    print("Unique fused candidates: 4")

    print("Cross-list deduplication: PASSED")


def test_tie_breaking():

    print("\n6. Deterministic tie-breaking")

    fused = RankFusionService.reciprocal_rank_fusion(
        [[{"chunk_id": 30}], [{"chunk_id": 10}]]
    )

    assert fused[0]["rrf_score"] == (fused[1]["rrf_score"])

    assert get_chunk_ids(fused) == [10, 30]

    print("Equal RRF scores: VERIFIED")

    print("Ranked IDs:", get_chunk_ids(fused))

    print("Tie-breaking: PASSED")


def test_empty_rank_lists():

    print("\n7. Empty and single-list handling")

    vector, _ = create_rank_lists()

    assert RankFusionService.reciprocal_rank_fusion([]) == []

    assert RankFusionService.reciprocal_rank_fusion([[], []]) == []

    fused = RankFusionService.reciprocal_rank_fusion([vector, []])

    assert get_chunk_ids(fused) == (get_chunk_ids(vector))

    fused = RankFusionService.reciprocal_rank_fusion([[], vector])

    assert get_chunk_ids(fused) == (get_chunk_ids(vector))

    print("Empty ranked lists: PASSED")

    print("Single-list fallback: PASSED")


def test_invalid_configuration():

    print("\n8. Invalid RRF configuration")

    for invalid_k in [0, -1, -60]:
        try:
            RankFusionService.reciprocal_rank_fusion([], k=invalid_k)

        except ValueError as error:
            print(f"k={invalid_k} rejected:", error)

        else:
            raise AssertionError(f"Invalid RRF constant accepted: {invalid_k}")

    print("Invalid configuration: PASSED")


def test_original_parity():

    print("\n9. Original RRF behavior parity")

    vector, keyword = create_rank_lists()

    cases = [
        [vector, keyword],
        [keyword, vector],
        [vector, []],
        [[], keyword],
        [[], []],
        [[{"chunk_id": 30}], [{"chunk_id": 10}]],
    ]

    for index, rank_lists in enumerate(cases, start=1):
        old = original_rrf(deepcopy(rank_lists), k=settings.rrf_k)

        new = RankFusionService.reciprocal_rank_fusion(
            deepcopy(rank_lists), k=settings.rrf_k
        )

        assert old == new, f"RRF parity mismatch in case {index}"

        print(f"Case {index}: MATCH")

    print("Original RRF parity: PASSED")


def test_database_integration():

    print("\n10. Real database RRF integration")

    with SessionLocal() as session:
        chunks = ChunkRepository(session)

        repository = RetrievalRepository(session)

        source = chunks.get_by_id(20)

        assert source is not None

        query_vector = np.asarray(source.embedding, dtype=np.float32)

        document_id = source.document_id

        vector_results = repository.vector_search(
            query_vector, top_k=settings.candidate_k, document_id=document_id
        )

        keyword_results = repository.keyword_search(
            "encoder layers", top_k=settings.candidate_k, document_id=document_id
        )

        keyword_results = [
            chunk for chunk in keyword_results if chunk["keyword_score"] > 0
        ]

        assert vector_results

        assert keyword_results

        assert vector_results[0]["chunk_id"] == 20

        ranked_lists = [vector_results, keyword_results]

        old_fused = original_rrf(deepcopy(ranked_lists), k=settings.rrf_k)

        new_fused = RankFusionService.reciprocal_rank_fusion(
            deepcopy(ranked_lists), k=settings.rrf_k
        )

        assert old_fused == new_fused

        top_chunks = new_fused[: settings.top_k]

        top_chunks = repository.populate_missing_vector_scores(
            top_chunks, query_vector, document_id=document_id
        )

        assert len(top_chunks) == settings.top_k

        assert all("score" in chunk for chunk in top_chunks)

        assert all(chunk["document_id"] == document_id for chunk in top_chunks)

        print("Vector candidates:", len(vector_results))

        print("Keyword candidates:", len(keyword_results))

        print("Unique fused candidates:", len(new_fused))

        print("\nTop fused chunks:")

        for rank, chunk in enumerate(top_chunks, start=1):
            print(
                f"Rank {rank}"
                f" | Chunk {chunk['chunk_id']}"
                f" | Page {chunk['page']}"
                f" | RRF {chunk['rrf_score']:.8f}"
                f" | Cosine {chunk['score']:.6f}"
            )

        assert chunks.count_chunks() == 86

    assert engine.pool.checkedout() == 0

    print("Database RRF parity: PASSED")

    print("Missing vector scores: PASSED")

    print("Database integrity: PASSED")


def main():

    test_configuration()

    test_fusion_ranking()

    test_score_calculation()

    test_metadata_preservation()

    test_duplicate_fusion()

    test_tie_breaking()

    test_empty_rank_lists()

    test_invalid_configuration()

    test_original_parity()

    test_database_integration()

    print("\n" + "=" * 60)

    print("ALL RANK FUSION SERVICE TESTS PASSED")


if __name__ == "__main__":
    try:
        main()

    finally:
        engine.dispose()
