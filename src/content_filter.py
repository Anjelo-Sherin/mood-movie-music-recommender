"""Content-Based Filtering for Music Audio Features, Film Genre Affinities, and Semantic Alignment."""
from typing import Dict, Optional
import numpy as np
import pandas as pd

# Mood to Music Genre affinities
MUSIC_GENRE_AFFINITIES = {
    "Joy": ["pop", "dance pop", "funk", "classic rock", "indie pop", "electronic"],
    "Excitement": ["edm", "dance pop", "synthwave", "hip-hop", "indie rock", "funk", "electronic"],
    "Uplift": ["pop", "classic rock", "funk", "indie pop", "dance pop", "soul", "folk rock"],
    "Calm": ["ambient", "acoustic", "classical", "chillwave", "indie folk", "lo-fi", "jazz", "soul", "reggae"],
    "Romance": ["r-n-b", "soul", "acoustic", "jazz", "pop", "indie folk"],
    "Nostalgia": ["indie folk", "soft rock", "lo-fi", "classic rock", "synthwave", "dream pop", "r-n-b"],
    "Sadness": ["indie folk", "dream pop", "ambient", "classical", "art rock", "r-n-b", "alternative rock"],
    "Melancholy": ["dream pop", "indie folk", "art rock", "classical", "ambient", "r-n-b", "soundtrack"],
    "Exhaustion": ["ambient", "classical", "chillwave", "acoustic", "lo-fi"],
    "Anger": ["metal", "alternative metal", "hip-hop", "breakbeat", "grunge", "numetal", "garage rock"],
    "Stress": ["ambient", "classical", "chillwave", "acoustic", "lo-fi", "reggae"],
    "Anxiety": ["ambient", "classical", "chillwave", "lo-fi"],
    "Dark/Intense": ["synthwave", "synth-pop", "breakbeat", "metal", "hip-hop", "dark pop", "soundtrack", "electronic"],
}

# Mood to Movie Genre weights
MOVIE_GENRE_AFFINITIES = {
    "Joy": {"Animation": 0.9, "Comedy": 1.0, "Adventure": 0.85, "Musical": 0.95, "Family": 0.85, "Drama": 0.35, "Crime": 0.15, "Horror": 0.0},
    "Excitement": {"Action": 1.0, "Adventure": 0.95, "Sci-Fi": 0.85, "Comedy": 0.75, "Music": 0.80, "Drama": 0.35, "Romance": 0.25},
    "Uplift": {"Comedy": 0.95, "Animation": 0.90, "Drama": 0.65, "Family": 0.90, "Musical": 0.85, "Adventure": 0.85, "Crime": 0.15},
    "Calm": {"Family": 0.95, "Romance": 0.85, "Fantasy": 0.80, "Animation": 0.85, "Comedy": 0.70, "Action": 0.05, "Horror": 0.0, "Thriller": 0.05},
    "Romance": {"Romance": 1.0, "Drama": 0.80, "Comedy": 0.75, "Fantasy": 0.65, "Musical": 0.80},
    "Nostalgia": {"Animation": 0.85, "Drama": 0.80, "Comedy": 0.75, "Romance": 0.80, "Adventure": 0.75, "Sci-Fi": 0.65},
    "Sadness": {"Drama": 1.0, "Romance": 0.65, "Mystery": 0.55, "War": 0.70, "Action": 0.10, "Comedy": 0.05},
    "Melancholy": {"Drama": 1.0, "Romance": 0.75, "Sci-Fi": 0.70, "Mystery": 0.65, "Fantasy": 0.60, "Comedy": 0.15},
    "Exhaustion": {"Comedy": 0.75, "Family": 0.85, "Animation": 0.85, "Romance": 0.70, "Drama": 0.45, "Thriller": 0.10},
    "Anger": {"Action": 1.0, "Crime": 0.95, "Thriller": 0.90, "Drama": 0.70, "Sci-Fi": 0.75, "Comedy": 0.10},
    "Stress": {"Comedy": 0.90, "Family": 0.85, "Animation": 0.85, "Fantasy": 0.75, "Thriller": 0.05},
    "Anxiety": {"Family": 0.90, "Animation": 0.85, "Comedy": 0.75, "Fantasy": 0.70, "Thriller": 0.0, "Horror": 0.0},
    "Dark/Intense": {"Thriller": 1.0, "Crime": 0.95, "Sci-Fi": 0.90, "Mystery": 0.85, "Drama": 0.75, "Action": 0.85, "Comedy": 0.10},
}


class ContentFilter:
    """Computes content-based affective + semantic alignment scores for tracks and movies."""

    def score_music_tracks(
        self,
        df_tracks: pd.DataFrame,
        target_valence: float,
        target_energy: float,
        dominant_emotion: str,
        semantic_scores: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        """Scores tracks on Euclidean proximity in (Valence, Energy, Tempo) + genre + semantic match."""
        scored_df = df_tracks.copy()
        preferred_genres = MUSIC_GENRE_AFFINITIES.get(dominant_emotion, ["pop", "rock", "indie"])
        target_bpm = 65.0 + (target_energy * 95.0)
        norm_target_bpm = (target_bpm - 60.0) / 120.0

        mood_scores = []
        sem_list = []
        content_scores = []

        for _, row in scored_df.iterrows():
            tid = str(row["track_id"])
            v = float(row["valence"])
            e = float(row["energy"])
            tempo = float(row.get("tempo", 110.0))
            genre = str(row.get("track_genre", "")).lower()

            norm_tempo = (np.clip(tempo, 60.0, 180.0) - 60.0) / 120.0
            v_dist = abs(v - target_valence)
            e_dist = abs(e - target_energy)
            tempo_dist = abs(norm_tempo - norm_target_bpm)

            audio_dist = np.sqrt(0.45 * (v_dist ** 2) + 0.42 * (e_dist ** 2) + 0.13 * (tempo_dist ** 2))
            audio_fitness = max(0.0, 1.0 - audio_dist)

            genre_boost = 1.12 if any(g in genre for g in preferred_genres) else 1.0
            mood_sc = float(np.clip(audio_fitness * genre_boost, 0.0, 1.0))

            sem_sc = float(semantic_scores.get(tid, 0.0)) if semantic_scores else 0.0
            # Blend semantic theme alignment when query contains thematic cues
            combined = float(np.clip(0.82 * mood_sc + 0.18 * sem_sc, 0.0, 1.0)) if sem_sc > 0.05 else mood_sc

            mood_scores.append(round(mood_sc, 4))
            sem_list.append(round(sem_sc, 4))
            content_scores.append(round(combined, 4))

        scored_df["mood_score"] = mood_scores
        scored_df["semantic_score"] = sem_list
        scored_df["content_score"] = content_scores
        return scored_df

    def score_movies(
        self,
        df_movies: pd.DataFrame,
        target_valence: float,
        target_energy: float,
        dominant_emotion: str,
        semantic_scores: Optional[Dict[int, float]] = None,
    ) -> pd.DataFrame:
        """Scores movies on affective (Valence, Energy) proximity + genre psychology + semantic plot match."""
        scored_df = df_movies.copy()
        genre_weights = MOVIE_GENRE_AFFINITIES.get(dominant_emotion, {})

        mood_scores = []
        sem_list = []
        content_scores = []

        for _, row in scored_df.iterrows():
            mid = int(row["movie_id"])
            mv = float(row["mood_valence"])
            me = float(row["mood_energy"])
            genres = str(row["genres"]).split("|")

            dist = np.sqrt(((mv - target_valence) ** 2) + ((me - target_energy) ** 2))
            affective_fitness = max(0.0, 1.0 - (dist / np.sqrt(2)))

            genre_scores = [genre_weights.get(g, 0.5) for g in genres]
            avg_genre_score = float(np.mean(genre_scores)) if genre_scores else 0.5

            mood_sc = float(np.clip(0.72 * affective_fitness + 0.28 * avg_genre_score, 0.0, 1.0))
            sem_sc = float(semantic_scores.get(mid, 0.0)) if semantic_scores else 0.0

            # When query has strong thematic cues (e.g. 'rainy Tokyo neon'), lift exact semantic matches
            if sem_sc >= 0.35:
                combined = float(np.clip(0.58 * mood_sc + 0.42 * sem_sc, 0.0, 1.0))
            elif sem_sc > 0.05:
                combined = float(np.clip(0.75 * mood_sc + 0.25 * sem_sc, 0.0, 1.0))
            else:
                combined = mood_sc

            mood_scores.append(round(mood_sc, 4))
            sem_list.append(round(sem_sc, 4))
            content_scores.append(round(combined, 4))

        scored_df["mood_score"] = mood_scores
        scored_df["semantic_score"] = sem_list
        scored_df["content_score"] = content_scores
        return scored_df
