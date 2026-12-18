"""Collaborative Filtering Engine (TruncatedSVD + Empirical Bayesian Priors)
and Music Active Learning Taste Model (Rocchio Audio-Genre Centroid).
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from typing import Dict, List


class CollaborativeFilteringModel:
    """Mean-centered Matrix Factorization model using TruncatedSVD on User-Item rating matrices."""

    def __init__(self, n_factors: int = 12, random_state: int = 42):
        self.n_factors = n_factors
        self.random_state = random_state
        self.svd = TruncatedSVD(n_components=n_factors, random_state=random_state)
        self.user_ids: List[int] = []
        self.movie_ids: List[int] = []
        self.user_id_to_idx: Dict[int, int] = {}
        self.movie_id_to_idx: Dict[int, int] = {}
        self.idx_to_movie_id: Dict[int, int] = {}
        self.user_means: Dict[int, float] = {}
        self.item_biases: Dict[int, float] = {}
        self.U = None
        self.Vt = None
        self.global_mean = 3.7
        self.movie_stats: Dict[int, Dict[str, float]] = {}
        self.is_fitted = False

    def fit(self, df_ratings: pd.DataFrame, df_movies: pd.DataFrame) -> "CollaborativeFilteringModel":
        """Fits mean-centered TruncatedSVD on the rating matrix and computes Bayesian cold-start priors."""
        self.global_mean = float(df_ratings["rating"].mean())
        self.movie_stats = {}
        self.item_biases = {}

        # Empirical Bayesian prior: WR = (v / (v + m)) * R + (m / (v + m)) * C
        m_threshold = 12.0
        grouped = df_ratings.groupby("movieId")["rating"].agg(["mean", "count"]).reset_index()
        for _, row in grouped.iterrows():
            m_id = int(row["movieId"])
            r_mean = float(row["mean"])
            r_count = float(row["count"])
            bayesian = (r_count / (r_count + m_threshold)) * r_mean + (m_threshold / (r_count + m_threshold)) * self.global_mean
            self.movie_stats[m_id] = {
                "mean_rating": r_mean,
                "count": r_count,
                "bayesian_score": bayesian,
            }
            self.item_biases[m_id] = bayesian - self.global_mean

        # Ensure every catalog movie has a prior even with 0 ratings
        for _, m_row in df_movies.iterrows():
            m_id = int(m_row["movie_id"])
            if m_id not in self.movie_stats:
                vote_avg_5 = float(m_row.get("vote_average", 7.5)) / 2.0
                bayesian = (5.0 / (5.0 + m_threshold)) * vote_avg_5 + (m_threshold / (5.0 + m_threshold)) * self.global_mean
                self.movie_stats[m_id] = {
                    "mean_rating": vote_avg_5,
                    "count": 5.0,
                    "bayesian_score": bayesian,
                }
                self.item_biases[m_id] = bayesian - self.global_mean

        # Pivot to User-Item Matrix
        pivot = df_ratings.pivot_table(index="userId", columns="movieId", values="rating", aggfunc="mean")
        self.user_ids = [int(u) for u in pivot.index]
        self.movie_ids = [int(m) for m in pivot.columns]
        self.user_id_to_idx = {uid: i for i, uid in enumerate(self.user_ids)}
        self.movie_id_to_idx = {mid: i for i, mid in enumerate(self.movie_ids)}
        self.idx_to_movie_id = {i: mid for mid, i in self.movie_id_to_idx.items()}

        # Subtract per-user mean before filling missing entries with 0 (true mean-centered SVD)
        user_mean_series = pivot.mean(axis=1)
        self.user_means = {int(uid): float(val) for uid, val in user_mean_series.items()}
        centered = pivot.sub(user_mean_series, axis=0).fillna(0.0).values

        actual_factors = max(2, min(self.n_factors, min(centered.shape) - 1))
        self.svd = TruncatedSVD(n_components=actual_factors, random_state=self.random_state)

        self.U = self.svd.fit_transform(centered)
        self.Vt = self.svd.components_
        self.is_fitted = True
        return self

    def predict_user_movie(self, user_id: int, movie_id: int) -> float:
        """Predicts rating in [1.0, 5.0] for an existing user and movie."""
        if not self.is_fitted:
            return self.global_mean

        if user_id in self.user_id_to_idx and movie_id in self.movie_id_to_idx:
            u_idx = self.user_id_to_idx[user_id]
            m_idx = self.movie_id_to_idx[movie_id]
            u_mean = self.user_means.get(user_id, self.global_mean)
            pred = u_mean + float(np.dot(self.U[u_idx], self.Vt[:, m_idx]))
            return float(np.clip(pred, 1.0, 5.0))

        if movie_id in self.movie_stats:
            return float(self.movie_stats[movie_id]["bayesian_score"])
        return self.global_mean

    def predict_session_user(self, session_ratings: Dict[int, float], movie_ids: List[int]) -> Dict[int, float]:
        """Projects in-session or persona ratings into latent SVD space for instant personalization.

        If `session_ratings` is empty (cold start), falls back cleanly to Empirical Bayesian Priors.
        """
        if not self.is_fitted:
            return {mid: self.global_mean for mid in movie_ids}

        if not session_ratings:
            return {
                mid: round(float(self.movie_stats.get(mid, {}).get("bayesian_score", self.global_mean)), 2)
                for mid in movie_ids
            }

        # Build zero-centered sparse interaction residual vector
        valid_ratings = [float(r) for mid, r in session_ratings.items() if mid in self.movie_id_to_idx]
        if not valid_ratings:
            return {
                mid: round(float(self.movie_stats.get(mid, {}).get("bayesian_score", self.global_mean)), 2)
                for mid in movie_ids
            }

        # Anchor baseline to global mean blended with user's rating tendency
        session_baseline = 0.55 * self.global_mean + 0.45 * float(np.mean(valid_ratings))
        residual_vec = np.zeros(len(self.movie_ids), dtype=float)
        for mid, r in session_ratings.items():
            if mid in self.movie_id_to_idx:
                residual_vec[self.movie_id_to_idx[mid]] = float(r) - self.global_mean

        # Fold-in projection: u_latent = residual * V^T, reconstructed = u_latent * V
        u_latent = np.dot(residual_vec, self.Vt.T)
        reconstructed_residuals = np.dot(u_latent, self.Vt)

        # Amplify sparse fold-in signal proportionally to feedback count (capped cleanly)
        signal_gain = min(2.2, 1.0 + 1.2 / max(1.0, np.sqrt(len(valid_ratings))))

        scores: Dict[int, float] = {}
        for mid in movie_ids:
            if mid in session_ratings:
                scores[mid] = round(float(np.clip(session_ratings[mid], 1.0, 5.0)), 2)
            elif mid in self.movie_id_to_idx:
                idx = self.movie_id_to_idx[mid]
                prior = float(self.movie_stats.get(mid, {}).get("bayesian_score", self.global_mean))
                svd_pred = session_baseline + signal_gain * float(reconstructed_residuals[idx])
                blended = 0.72 * svd_pred + 0.28 * prior
                scores[mid] = round(float(np.clip(blended, 1.0, 5.0)), 2)
            else:
                scores[mid] = round(float(self.movie_stats.get(mid, {}).get("bayesian_score", self.global_mean)), 2)

        return scores


class MusicTasteModel:
    """Rocchio-style Active Learning Personalizer for Spotify music tracks.

    Learns a per-profile preference vector from liked (+1) and disliked (-1) tracks in
    normalized audio feature space (valence, energy, tempo, danceability, acousticness)
    plus genre affinities, dynamically re-scoring all candidate tracks in real time.
    """

    AUDIO_COLS = ["valence", "energy", "danceability", "acousticness"]

    def __init__(self, df_tracks: pd.DataFrame):
        self.track_features: Dict[str, np.ndarray] = {}
        self.track_genres: Dict[str, str] = {}
        self.track_artists: Dict[str, str] = {}

        for _, row in df_tracks.iterrows():
            tid = str(row["track_id"])
            norm_tempo = float((np.clip(float(row.get("tempo", 110.0)), 60.0, 180.0) - 60.0) / 120.0)
            vec = np.array(
                [
                    float(row["valence"]),
                    float(row["energy"]),
                    float(row.get("danceability", 0.5)),
                    float(row.get("acousticness", 0.3)),
                    norm_tempo,
                ],
                dtype=float,
            )
            self.track_features[tid] = vec
            self.track_genres[tid] = str(row.get("track_genre", "")).lower()
            self.track_artists[tid] = str(row.get("artists", "")).lower()

    def predict_taste_scores(self, track_feedback: Dict[str, int], track_ids: List[str]) -> Dict[str, float]:
        """Returns personalized taste affinity scores in [0.0, 1.0] for each track."""
        if not track_feedback:
            return {tid: 0.50 for tid in track_ids}

        liked_vecs = [self.track_features[tid] for tid, s in track_feedback.items() if s > 0 and tid in self.track_features]
        disliked_vecs = [self.track_features[tid] for tid, s in track_feedback.items() if s < 0 and tid in self.track_features]
        liked_genres = {self.track_genres[tid] for tid, s in track_feedback.items() if s > 0 and tid in self.track_genres}
        disliked_genres = {self.track_genres[tid] for tid, s in track_feedback.items() if s < 0 and tid in self.track_genres}

        pos_centroid = np.mean(liked_vecs, axis=0) if liked_vecs else None
        neg_centroid = np.mean(disliked_vecs, axis=0) if disliked_vecs else None

        scores: Dict[str, float] = {}
        for tid in track_ids:
            explicit = track_feedback.get(tid)
            if explicit == 1:
                scores[tid] = 0.96
                continue
            if explicit == -1:
                scores[tid] = 0.08
                continue

            vec = self.track_features.get(tid)
            if vec is None:
                scores[tid] = 0.50
                continue

            score = 0.50
            if pos_centroid is not None:
                dist_pos = float(np.linalg.norm(vec - pos_centroid) / np.sqrt(len(vec)))
                score += 0.38 * (1.0 - dist_pos) - 0.12
            if neg_centroid is not None:
                dist_neg = float(np.linalg.norm(vec - neg_centroid) / np.sqrt(len(vec)))
                score -= 0.30 * max(0.0, 1.0 - dist_neg)

            genre = self.track_genres.get(tid, "")
            if genre in liked_genres:
                score += 0.14
            if genre in disliked_genres and genre not in liked_genres:
                score -= 0.16

            scores[tid] = round(float(np.clip(score, 0.05, 0.98)), 3)

        return scores
