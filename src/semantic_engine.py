"""Semantic Content Embedding Engine (TF-IDF + LSA) for thematic mood-to-media matching.

Enables free-text thematic queries (e.g., 'rainy neon Tokyo loneliness' or 'cozy Parisian cafe')
to match movie plots, directors, and track tags semantically beyond 2D valence-energy coordinates.
"""
from typing import Dict
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


class SemanticEngine:
    """Computes dense L2-normalized semantic embeddings for movies and music tracks."""

    def __init__(self, n_components: int = 32, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state

        self.movie_vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=1)
        self.movie_lsa = None
        self.movie_tfidf = None
        self.movie_embeddings = None
        self.movie_ids = []

        self.track_vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=1)
        self.track_lsa = None
        self.track_tfidf = None
        self.track_embeddings = None
        self.track_ids = []

    def fit(self, df_movies: pd.DataFrame, df_tracks: pd.DataFrame) -> "SemanticEngine":
        """Fits TF-IDF and LSA embeddings for both movies and music catalogs."""
        # Movies corpus: boost mood_tags and genres alongside plot overview
        movie_docs = []
        self.movie_ids = [int(mid) for mid in df_movies["movie_id"]]
        for _, row in df_movies.iterrows():
            tags = str(row.get("mood_tags", "")).replace("|", " ")
            genres = str(row.get("genres", "")).replace("|", " ")
            doc = f"{row['title']} {genres} {row.get('director', '')} {row.get('overview', '')} {tags} {tags}"
            movie_docs.append(doc)

        self.movie_tfidf = self.movie_vectorizer.fit_transform(movie_docs)
        m_comp = min(self.n_components, self.movie_tfidf.shape[0] - 1, self.movie_tfidf.shape[1] - 1)
        self.movie_lsa = TruncatedSVD(n_components=max(4, m_comp), random_state=self.random_state)
        self.movie_embeddings = normalize(self.movie_lsa.fit_transform(self.movie_tfidf))

        # Tracks corpus: title, artist, album, genre, mood_tags
        track_docs = []
        self.track_ids = [str(tid) for tid in df_tracks["track_id"]]
        for _, row in df_tracks.iterrows():
            tags = str(row.get("mood_tags", "")).replace("|", " ")
            genre = str(row.get("track_genre", ""))
            doc = f"{row['track_name']} {row.get('artists', '')} {row.get('album_name', '')} {genre} {genre} {tags} {tags}"
            track_docs.append(doc)

        self.track_tfidf = self.track_vectorizer.fit_transform(track_docs)
        t_comp = min(self.n_components, self.track_tfidf.shape[0] - 1, self.track_tfidf.shape[1] - 1)
        self.track_lsa = TruncatedSVD(n_components=max(4, t_comp), random_state=self.random_state)
        self.track_embeddings = normalize(self.track_lsa.fit_transform(self.track_tfidf))

        return self

    def score_movies_for_query(self, query_text: str) -> Dict[int, float]:
        """Returns normalized semantic relevance in [0, 1] for each movie given free-text prompt."""
        if not query_text.strip() or self.movie_tfidf is None:
            return {mid: 0.0 for mid in self.movie_ids}

        q_tfidf = self.movie_vectorizer.transform([query_text])
        if q_tfidf.nnz == 0:
            return {mid: 0.0 for mid in self.movie_ids}

        # Combine exact TF-IDF cosine (sharp keywords like 'tokyo', 'paris', 'jazz') + LSA cosine (latent semantics)
        exact_sims = (self.movie_tfidf @ q_tfidf.T).toarray().ravel()
        q_lsa = normalize(self.movie_lsa.transform(q_tfidf))
        lsa_sims = np.clip((self.movie_embeddings @ q_lsa.T).ravel(), 0.0, 1.0)

        combined = 0.65 * exact_sims + 0.35 * lsa_sims
        max_val = float(np.max(combined))
        if max_val > 0:
            combined = np.clip(combined / max(max_val, 0.35), 0.0, 1.0)

        return {mid: round(float(sc), 4) for mid, sc in zip(self.movie_ids, combined)}

    def score_tracks_for_query(self, query_text: str) -> Dict[str, float]:
        """Returns normalized semantic relevance in [0, 1] for each track given free-text prompt."""
        if not query_text.strip() or self.track_tfidf is None:
            return {tid: 0.0 for tid in self.track_ids}

        q_tfidf = self.track_vectorizer.transform([query_text])
        if q_tfidf.nnz == 0:
            return {tid: 0.0 for tid in self.track_ids}

        exact_sims = (self.track_tfidf @ q_tfidf.T).toarray().ravel()
        q_lsa = normalize(self.track_lsa.transform(q_tfidf))
        lsa_sims = np.clip((self.track_embeddings @ q_lsa.T).ravel(), 0.0, 1.0)

        combined = 0.65 * exact_sims + 0.35 * lsa_sims
        max_val = float(np.max(combined))
        if max_val > 0:
            combined = np.clip(combined / max(max_val, 0.35), 0.0, 1.0)

        return {tid: round(float(sc), 4) for tid, sc in zip(self.track_ids, combined)}
