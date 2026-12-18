"""Hybrid Re-Ranker balancing Mood Relevance, Semantic Match, SVD/Music Taste, Novelty, and MMR Diversity.

Outputs transparent per-item `score_breakdown` percentages so the frontend can display
exactly how much each signal contributed to every recommendation.
"""
from typing import List, Dict, Any, Optional
import numpy as np
import pandas as pd


class HybridReranker:
    """Balances Content Mood Fit, Semantic Similarity, Personal Taste, Novelty, and MMR Diversity."""

    def rerank_movies(
        self,
        df_movies: pd.DataFrame,
        cf_scores: Dict[int, float],
        novelty_weight: float = 0.20,
        diversity_weight: float = 0.35,
        top_k: int = 6,
        has_personal_ratings: bool = False,
    ) -> List[Dict[str, Any]]:
        """Merges content/semantic scores, SVD collaborative ratings, novelty, and MMR diversity."""
        # When user/persona has ratings, give SVD stronger voice so personalization is palpable
        w_content = 0.50 if has_personal_ratings else 0.62
        w_cf = 0.50 if has_personal_ratings else 0.38

        candidates = []
        for _, row in df_movies.iterrows():
            m_id = int(row["movie_id"])
            content_sc = float(row.get("content_score", 0.5))
            mood_sc = float(row.get("mood_score", content_sc))
            sem_sc = float(row.get("semantic_score", 0.0))

            predicted_r = float(cf_scores.get(m_id, 3.7))
            norm_cf = float(np.clip(predicted_r / 5.0, 0.0, 1.0))

            vote_count = float(row.get("vote_count", 25000))
            novelty_score = 1.0 - (np.log1p(vote_count) / np.log1p(120000))
            novelty_score = float(np.clip(novelty_score, 0.05, 0.95))

            # Explicit additive decomposition for transparent UI score attribution bars
            base_scale = 1.0 - novelty_weight
            if sem_sc >= 0.35:
                mood_contrib = base_scale * w_content * (0.58 * mood_sc)
                sem_contrib = base_scale * w_content * (0.42 * sem_sc)
            elif sem_sc > 0.05:
                mood_contrib = base_scale * w_content * (0.75 * mood_sc)
                sem_contrib = base_scale * w_content * (0.25 * sem_sc)
            else:
                mood_contrib = base_scale * w_content * mood_sc
                sem_contrib = 0.0

            taste_contrib = base_scale * w_cf * norm_cf
            nov_contrib = novelty_weight * novelty_score
            blended_score = mood_contrib + sem_contrib + taste_contrib + nov_contrib

            total = max(blended_score, 1e-6)
            breakdown = {
                "mood_fit": round((mood_contrib / total) * 100, 1),
                "semantic_match": round((sem_contrib / total) * 100, 1),
                "taste_cf": round((taste_contrib / total) * 100, 1),
                "novelty": round((nov_contrib / total) * 100, 1),
            }

            candidates.append({
                "movie_id": m_id,
                "title": row["title"],
                "release_year": int(row["release_year"]),
                "genres": str(row["genres"]).split("|"),
                "overview": row["overview"],
                "director": row["director"],
                "vote_average": float(row["vote_average"]),
                "vote_count": int(vote_count),
                "poster_url": row["poster_url"],
                "mood_valence": float(row["mood_valence"]),
                "mood_energy": float(row["mood_energy"]),
                "mood_tags": str(row["mood_tags"]).split("|"),
                "mood_score": round(mood_sc, 3),
                "semantic_score": round(sem_sc, 3),
                "content_score": round(content_sc, 3),
                "cf_rating": round(predicted_r, 2),
                "novelty_score": round(novelty_score, 3),
                "relevance_score": round(blended_score, 4),
                "score_breakdown": breakdown,
            })

        return self._apply_mmr(
            candidates=candidates,
            sim_func=self._movie_similarity,
            diversity_lambda=1.0 - diversity_weight,
            top_k=top_k,
        )

    def rerank_music(
        self,
        df_tracks: pd.DataFrame,
        novelty_weight: float = 0.20,
        diversity_weight: float = 0.35,
        top_k: int = 6,
        taste_scores: Optional[Dict[str, float]] = None,
        has_track_feedback: bool = False,
    ) -> List[Dict[str, Any]]:
        """Re-ranks music tracks using Audio Fitness, Semantic Match, Rocchio Taste, Novelty, and MMR."""
        w_content = 0.68 if has_track_feedback else 0.85
        w_taste = 0.32 if has_track_feedback else 0.15

        candidates = []
        for _, row in df_tracks.iterrows():
            tid = str(row["track_id"])
            content_sc = float(row.get("content_score", 0.5))
            mood_sc = float(row.get("mood_score", content_sc))
            sem_sc = float(row.get("semantic_score", 0.0))

            pop = float(row.get("popularity", 80))
            norm_pop = pop / 100.0
            taste_sc = float(taste_scores.get(tid, norm_pop)) if (taste_scores and has_track_feedback) else norm_pop
            novelty_score = float(np.clip(1.0 - norm_pop, 0.04, 0.95))

            base_scale = 1.0 - novelty_weight
            if sem_sc > 0.05:
                mood_contrib = base_scale * w_content * (0.82 * mood_sc)
                sem_contrib = base_scale * w_content * (0.18 * sem_sc)
            else:
                mood_contrib = base_scale * w_content * mood_sc
                sem_contrib = 0.0

            taste_contrib = base_scale * w_taste * taste_sc
            nov_contrib = novelty_weight * novelty_score
            blended_score = mood_contrib + sem_contrib + taste_contrib + nov_contrib

            total = max(blended_score, 1e-6)
            breakdown = {
                "mood_fit": round((mood_contrib / total) * 100, 1),
                "semantic_match": round((sem_contrib / total) * 100, 1),
                "taste_cf": round((taste_contrib / total) * 100, 1),
                "novelty": round((nov_contrib / total) * 100, 1),
            }

            candidates.append({
                "track_id": tid,
                "track_name": row["track_name"],
                "artists": row["artists"],
                "album_name": row["album_name"],
                "track_genre": row["track_genre"],
                "valence": float(row["valence"]),
                "energy": float(row["energy"]),
                "tempo": float(row["tempo"]),
                "danceability": float(row["danceability"]),
                "acousticness": float(row["acousticness"]),
                "popularity": int(pop),
                "duration_ms": int(row["duration_ms"]),
                "cover_art": row["cover_art"],
                "preview_url": None,
                "mood_tags": str(row.get("mood_tags", "")).split("|"),
                "mood_score": round(mood_sc, 3),
                "semantic_score": round(sem_sc, 3),
                "content_score": round(content_sc, 3),
                "taste_score": round(taste_sc, 3),
                "novelty_score": round(novelty_score, 3),
                "relevance_score": round(blended_score, 4),
                "score_breakdown": breakdown,
            })

        return self._apply_mmr(
            candidates=candidates,
            sim_func=self._music_similarity,
            diversity_lambda=1.0 - diversity_weight,
            top_k=top_k,
        )

    def _apply_mmr(
        self,
        candidates: List[Dict[str, Any]],
        sim_func,
        diversity_lambda: float,
        top_k: int,
    ) -> List[Dict[str, Any]]:
        r"""Maximal Marginal Relevance (MMR) greedy selection:
        MMR = argmax_{d in C \ S} [ lambda * Rel(d) - (1 - lambda) * max_{s in S} Sim(d, s) ]
        """
        if not candidates:
            return []

        remaining = candidates.copy()
        remaining.sort(key=lambda x: x["relevance_score"], reverse=True)
        # Two-stage Retrieval -> MMR Re-Ranking: restrict diversity pool to top relevant candidates
        pool_limit = max(top_k * 3, 18)
        remaining = remaining[:pool_limit]
        selected: List[Dict[str, Any]] = [remaining.pop(0)]

        while len(selected) < top_k and remaining:
            best_mmr_score = -float("inf")
            best_idx = 0

            for i, cand in enumerate(remaining):
                rel = cand["relevance_score"]
                max_sim = max(sim_func(cand, sel) for sel in selected)
                mmr_val = (diversity_lambda * rel) - ((1.0 - diversity_lambda) * max_sim)
                if mmr_val > best_mmr_score:
                    best_mmr_score = mmr_val
                    best_idx = i

            selected.append(remaining.pop(best_idx))

        return selected

    @staticmethod
    def _movie_similarity(a: Dict[str, Any], b: Dict[str, Any]) -> float:
        """Calculates Jaccard genre similarity and director overlap between two movies."""
        genres_a = set(a.get("genres", []))
        genres_b = set(b.get("genres", []))
        jaccard = len(genres_a & genres_b) / max(1, len(genres_a | genres_b))
        same_director = 0.30 if a.get("director") == b.get("director") else 0.0
        return float(min(1.0, 0.70 * jaccard + same_director))

    @staticmethod
    def _music_similarity(a: Dict[str, Any], b: Dict[str, Any]) -> float:
        """Calculates artist, genre, and audio proximity similarity between two tracks."""
        same_artist = 0.55 if a.get("artists") == b.get("artists") else 0.0
        same_genre = 0.25 if a.get("track_genre") == b.get("track_genre") else 0.0
        v_diff = abs(a.get("valence", 0.5) - b.get("valence", 0.5))
        e_diff = abs(a.get("energy", 0.5) - b.get("energy", 0.5))
        audio_sim = max(0.0, 1.0 - np.hypot(v_diff, e_diff))
        return float(min(1.0, same_artist + same_genre + (0.20 * audio_sim)))
