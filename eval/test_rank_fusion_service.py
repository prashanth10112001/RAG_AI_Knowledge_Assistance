import argparse
import sys
import math

from copy import deepcopy
from pathlib import Path
from uuid import UUID

import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.config import settings

from app.db.session import engine, SessionLocal

from app.repositories.document_repository import DocumentRepository

from app.repositories.chunk_repository import ChunkRepository

from app.repositories.workspace_repository import WorkspaceRepository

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

        assert math.isclose(
            actual,
            expected,
            rel_tol=0,
            abs_tol=1e-12,
        )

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
        [
            [{"chunk_id": 30}],
            [{"chunk_id": 10}],
        ]
    )

    assert fused[0]["rrf_score"] == fused[1]["rrf_score"]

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

    assert get_chunk_ids(fused) == get_chunk_ids(vector)

    fused = RankFusionService.reciprocal_rank_fusion([[], vector])

    assert get_chunk_ids(fused) == get_chunk_ids(vector)

    print("Empty ranked lists: PASSED")

    print("Single-list fallback: PASSED")


def test_invalid_configuration():

    print("\n8. Invalid RRF configuration")

    for invalid_k in [0, -1, -60]:
        try:
            RankFusionService.reciprocal_rank_fusion(
                [],
                k=invalid_k,
            )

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
        old = original_rrf(
            deepcopy(rank_lists),
            k=settings.rrf_k,
        )

        new = RankFusionService.reciprocal_rank_fusion(
            deepcopy(rank_lists),
            k=settings.rrf_k,
        )

        assert old == new, f"RRF parity mismatch in case {index}"

        print(f"Case {index}: MATCH")

    print("Original RRF parity: PASSED")


def test_database_integration(*, workspace_id: UUID):

    print("\n10. Real database RRF integration")

    with SessionLocal() as session:
        workspaces = WorkspaceRepository(session)

        documents = DocumentRepository(session)

        chunks = ChunkRepository(session)

        repository = RetrievalRepository(session)

        # Validate the selected research workspace.

        workspace = workspaces.get_by_id(workspace_id)

        assert workspace is not None

        document_count = documents.count_documents(
            workspace_id=workspace_id,
        )

        assert document_count == 1

        records = documents.list_documents(
            workspace_id=workspace_id,
        )

        assert len(records) == 1

        document = records[0]

        assert document.filename == "sample.pdf"

        assert document.workspace_id == workspace_id

        document_id = document.id

        initial_chunk_count = chunks.count_by_document(
            document_id,
            workspace_id=workspace_id,
        )

        assert initial_chunk_count == 86

        # Dynamically select a source chunk instead
        # of assuming that chunk ID 20 always exists.

        source_chunks = chunks.list_by_document(
            document_id,
            workspace_id=workspace_id,
            limit=1,
        )

        assert len(source_chunks) == 1

        source = source_chunks[0]

        assert source.document_id == document_id

        query_vector = np.asarray(
            source.embedding,
            dtype=np.float32,
        )

        assert query_vector.shape == (settings.embedding_dimensions,)

        assert np.all(np.isfinite(query_vector))

        assert np.any(query_vector)

        print("Workspace ID:", workspace_id)

        print("Document ID:", document_id)

        print("Source chunk ID:", source.id)

        # Workspace-scoped vector retrieval.

        vector_results = repository.vector_search(
            query_vector,
            top_k=settings.candidate_k,
            document_id=document_id,
            workspace_id=workspace_id,
        )

        # Workspace-scoped keyword retrieval.

        keyword_results = repository.keyword_search(
            "encoder layers",
            top_k=settings.candidate_k,
            document_id=document_id,
            workspace_id=workspace_id,
        )

        keyword_results = [
            chunk for chunk in keyword_results if chunk["keyword_score"] > 0
        ]

        assert vector_results

        assert keyword_results

        assert len(vector_results) == settings.candidate_k

        # The source embedding should have
        # approximately 1.0 cosine similarity.

        assert math.isclose(
            vector_results[0]["score"],
            1.0,
            rel_tol=0,
            abs_tol=1e-6,
        )

        assert source.id in get_chunk_ids(vector_results)

        # Validate candidate document scope
        # before passing results into RRF.

        assert all(chunk["document_id"] == document_id for chunk in vector_results)

        assert all(chunk["document_id"] == document_id for chunk in keyword_results)

        ranked_lists = [
            vector_results,
            keyword_results,
        ]

        original_ranked_lists = deepcopy(ranked_lists)

        # Compare the pure ranking implementations.

        old_fused = original_rrf(
            deepcopy(ranked_lists),
            k=settings.rrf_k,
        )

        new_fused = RankFusionService.reciprocal_rank_fusion(
            ranked_lists,
            k=settings.rrf_k,
        )

        assert old_fused == new_fused

        assert ranked_lists == original_ranked_lists

        fused_ids = get_chunk_ids(new_fused)

        assert len(fused_ids) == len(set(fused_ids))

        expected_ids = set(get_chunk_ids(vector_results)) | set(
            get_chunk_ids(keyword_results)
        )

        assert set(fused_ids) == expected_ids

        assert all(chunk["document_id"] == document_id for chunk in new_fused)

        # Select the final top-K candidates.

        top_chunks = new_fused[: settings.top_k]

        original_top_ids = get_chunk_ids(top_chunks)

        existing_scores = {
            chunk["chunk_id"]: chunk["score"]
            for chunk in top_chunks
            if "score" in chunk
        }

        # Workspace-scoped vector score enrichment.

        top_chunks = repository.populate_missing_vector_scores(
            top_chunks,
            query_vector,
            document_id=document_id,
            workspace_id=workspace_id,
        )

        assert len(top_chunks) == settings.top_k

        assert all("score" in chunk for chunk in top_chunks)

        assert all(math.isfinite(chunk["score"]) for chunk in top_chunks)

        assert all(chunk["document_id"] == document_id for chunk in top_chunks)

        # Score enrichment must not change RRF order.

        assert get_chunk_ids(top_chunks) == original_top_ids

        for chunk in top_chunks:
            chunk_id = chunk["chunk_id"]

            # Previously calculated vector scores
            # must remain unchanged.

            if chunk_id in existing_scores:
                assert chunk["score"] == existing_scores[chunk_id]

            # Independently verify persisted ownership.

            stored_chunk = chunks.get_by_id(
                chunk_id,
                workspace_id=workspace_id,
            )

            assert stored_chunk is not None

            assert stored_chunk.document_id == document_id

            assert stored_chunk.content == chunk["text"]

            assert stored_chunk.page_number == chunk["page"]

            assert stored_chunk.chunk_index == chunk["chunk_index"]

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

        # Verify the research collection is unchanged.

        assert (
            documents.count_documents(
                workspace_id=workspace_id,
            )
            == document_count
        )

        assert (
            chunks.count_by_document(
                document_id,
                workspace_id=workspace_id,
            )
            == initial_chunk_count
        )

        assert (
            chunks.count_chunks(
                workspace_id=workspace_id,
            )
            == 86
        )

    assert engine.pool.checkedout() == 0

    print("Database RRF parity: PASSED")

    print("Input metadata preservation: PASSED")

    print("Missing vector scores: PASSED")

    print("RRF ranking preservation: PASSED")

    print("Workspace ownership verification: PASSED")

    print("Database integrity: PASSED")


def main():

    parser = argparse.ArgumentParser(
        description="Workspace-scoped rank fusion regression"
    )

    parser.add_argument(
        "--workspace-id",
        type=UUID,
        required=True,
        help="UUID of the original research workspace",
    )

    args = parser.parse_args()

    workspace_id = args.workspace_id

    test_configuration()

    test_fusion_ranking()

    test_score_calculation()

    test_metadata_preservation()

    test_duplicate_fusion()

    test_tie_breaking()

    test_empty_rank_lists()

    test_invalid_configuration()

    test_original_parity()

    test_database_integration(
        workspace_id=workspace_id,
    )

    assert engine.pool.checkedout() == 0

    print("\nAll connections returned to pool")

    print("\n" + "=" * 60)

    print("ALL RANK FUSION SERVICE TESTS PASSED")


if __name__ == "__main__":
    try:
        main()

    finally:
        engine.dispose()
