from app.core.config import settings


class RankFusionService:
    @staticmethod
    def reciprocal_rank_fusion(
        rank_lists: list[list[dict]], k: int = settings.rrf_k
    ) -> list[dict]:

        if k <= 0:
            raise ValueError("RRF constant must be positive")

        scores = {}

        chunk_map = {}

        for ranked_chunks in rank_lists:
            for rank, chunk in enumerate(ranked_chunks, start=1):
                chunk_id = chunk["chunk_id"]

                contribution = 1 / (k + rank)

                scores[chunk_id] = scores.get(chunk_id, 0.0) + contribution

                chunk_map.setdefault(chunk_id, {}).update(chunk)

        # Sort by descending RRF score.
        # Use chunk ID for deterministic
        # ordering when scores are equal.

        ranked_ids = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))

        return [
            {**chunk_map[chunk_id], "rrf_score": scores[chunk_id]}
            for chunk_id in ranked_ids
        ]
