"""SQLite Persistence Layer for AuraMatch v2.0.

Stores user profiles (including built-in demo personas for cold-start vs personalized
comparison), movie ratings, track likes/dislikes, mood prompt history, saved watchlist/
playlist items, and cached live media enrichment URLs (30s audio previews & real posters).
"""
import os
import sqlite3
import time
from typing import Dict, List, Any, Optional

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DEFAULT_DB_PATH = os.path.join(DATA_DIR, "auramatch.db")

# Built-in showcase personas so users/recruiters can watch identical mood prompts personalize live
DEFAULT_PERSONAS = [
    {
        "profile_id": "guest",
        "name": "Cold-Start Guest",
        "tagline": "No prior ratings — demonstrates Bayesian cold-start priors",
        "avatar_icon": "user",
        "seed_movies": {},
        "seed_tracks": {},
    },
    {
        "profile_id": "scifi_buff",
        "name": "Sci-Fi & Mind-Bending Buff",
        "tagline": "Loves Nolan, Villeneuve, cyberpunk synthwave & cosmic soundtracks",
        "avatar_icon": "cpu",
        "seed_movies": {79: 5.0, 80: 5.0, 55: 5.0, 57: 5.0, 85: 5.0, 81: 4.5, 6: 4.5, 26: 2.0, 45: 2.0},
        "seed_tracks": {"track_08": 1, "track_71": 1, "track_77": 1, "track_81": 1, "track_87": 1, "track_15": -1},
    },
    {
        "profile_id": "cozy_ghibli",
        "name": "Cozy Indie & Ghibli Lover",
        "tagline": "Loves Studio Ghibli, warm rom-coms, lo-fi beats & acoustic folk",
        "avatar_icon": "coffee",
        "seed_movies": {27: 5.0, 33: 5.0, 39: 5.0, 25: 5.0, 26: 5.0, 37: 4.5, 35: 4.5, 82: 1.5, 88: 1.5},
        "seed_tracks": {"track_33": 1, "track_34": 1, "track_28": 1, "track_30": 1, "track_40": 1, "track_74": -1, "track_78": -1},
    },
    {
        "profile_id": "adrenaline_junkie",
        "name": "Action & Adrenaline Junkie",
        "tagline": "Loves kinetic chases, gritty thrillers, hip-hop & high-octane rock",
        "avatar_icon": "flame",
        "seed_movies": {75: 5.0, 74: 5.0, 73: 5.0, 82: 5.0, 12: 4.5, 19: 5.0, 24: 4.5, 59: 1.5, 40: 2.0},
        "seed_tracks": {"track_73": 1, "track_76": 1, "track_78": 1, "track_92": 1, "track_01": 1, "track_51": -1},
    },
    {
        "profile_id": "indie_melancholy",
        "name": "Art-House & Indie Soul",
        "tagline": "Loves Wong Kar-wai, A24 dramas, Bon Iver, Frank Ocean & dream pop",
        "avatar_icon": "moon",
        "seed_movies": {49: 5.0, 50: 5.0, 51: 5.0, 53: 5.0, 56: 5.0, 58: 5.0, 61: 4.5, 21: 2.0, 23: 2.0},
        "seed_tracks": {"track_49": 1, "track_57": 1, "track_58": 1, "track_65": 1, "track_66": 1, "track_14": -1},
    },
]


class AuraDatabase:
    """Thread-safe SQLite repository for AuraMatch profiles, feedback, watchlist, and media cache."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.db_path = db_path
        self._init_schema()
        self._seed_default_personas()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS profiles (
                    profile_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    tagline TEXT DEFAULT '',
                    avatar_icon TEXT DEFAULT 'user',
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS movie_ratings (
                    profile_id TEXT NOT NULL,
                    movie_id INTEGER NOT NULL,
                    rating REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (profile_id, movie_id)
                );

                CREATE TABLE IF NOT EXISTS track_feedback (
                    profile_id TEXT NOT NULL,
                    track_id TEXT NOT NULL,
                    sentiment INTEGER NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (profile_id, track_id)
                );

                CREATE TABLE IF NOT EXISTS mood_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_id TEXT NOT NULL,
                    mood_text TEXT NOT NULL,
                    valence REAL NOT NULL,
                    energy REAL NOT NULL,
                    dominant_emotion TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    trajectory TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS watchlist (
                    profile_id TEXT NOT NULL,
                    item_type TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    subtitle TEXT DEFAULT '',
                    image_url TEXT DEFAULT '',
                    preview_url TEXT DEFAULT '',
                    added_at REAL NOT NULL,
                    PRIMARY KEY (profile_id, item_type, item_id)
                );

                CREATE TABLE IF NOT EXISTS media_cache (
                    cache_key TEXT PRIMARY KEY,
                    image_url TEXT,
                    preview_url TEXT,
                    external_url TEXT,
                    source TEXT,
                    updated_at REAL NOT NULL
                );
                """
            )

    def _seed_default_personas(self) -> None:
        now = time.time()
        with self._connect() as conn:
            for p in DEFAULT_PERSONAS:
                row = conn.execute(
                    "SELECT profile_id FROM profiles WHERE profile_id = ?",
                    (p["profile_id"],),
                ).fetchone()
                if row is None:
                    conn.execute(
                        "INSERT INTO profiles (profile_id, name, tagline, avatar_icon, created_at) VALUES (?, ?, ?, ?, ?)",
                        (p["profile_id"], p["name"], p["tagline"], p["avatar_icon"], now),
                    )
                    for mid, rating in p["seed_movies"].items():
                        conn.execute(
                            "INSERT OR REPLACE INTO movie_ratings (profile_id, movie_id, rating, updated_at) VALUES (?, ?, ?, ?)",
                            (p["profile_id"], int(mid), float(rating), now),
                        )
                    for tid, sent in p["seed_tracks"].items():
                        conn.execute(
                            "INSERT OR REPLACE INTO track_feedback (profile_id, track_id, sentiment, updated_at) VALUES (?, ?, ?, ?)",
                            (p["profile_id"], str(tid), int(sent), now),
                        )

    # --- Profiles ---
    def list_profiles(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.profile_id, p.name, p.tagline, p.avatar_icon,
                       (SELECT COUNT(*) FROM movie_ratings m WHERE m.profile_id = p.profile_id) AS movie_ratings_count,
                       (SELECT COUNT(*) FROM track_feedback t WHERE t.profile_id = p.profile_id) AS track_feedback_count,
                       (SELECT COUNT(*) FROM watchlist w WHERE w.profile_id = p.profile_id) AS watchlist_count
                FROM profiles p
                ORDER BY p.created_at ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def create_profile(self, profile_id: str, name: str, tagline: str = "", avatar_icon: str = "sparkles") -> Dict[str, Any]:
        clean_id = "".join(c if c.isalnum() or c in "_-" else "_" for c in profile_id.lower().strip())[:32]
        if not clean_id:
            clean_id = f"user_{int(time.time())}"
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO profiles (profile_id, name, tagline, avatar_icon, created_at) VALUES (?, ?, ?, ?, ?)",
                (clean_id, name.strip() or clean_id, tagline.strip(), avatar_icon, now),
            )
        return {"profile_id": clean_id, "name": name.strip() or clean_id, "tagline": tagline.strip(), "avatar_icon": avatar_icon}

    # --- Feedback ---
    def set_movie_rating(self, profile_id: str, movie_id: int, rating: float) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO movie_ratings (profile_id, movie_id, rating, updated_at) VALUES (?, ?, ?, ?)",
                (profile_id, int(movie_id), float(rating), time.time()),
            )

    def set_track_feedback(self, profile_id: str, track_id: str, sentiment: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO track_feedback (profile_id, track_id, sentiment, updated_at) VALUES (?, ?, ?, ?)",
                (profile_id, str(track_id), int(sentiment), time.time()),
            )

    def get_movie_ratings(self, profile_id: str) -> Dict[int, float]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT movie_id, rating FROM movie_ratings WHERE profile_id = ?",
                (profile_id,),
            ).fetchall()
            return {int(r["movie_id"]): float(r["rating"]) for r in rows}

    def get_track_feedback(self, profile_id: str) -> Dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT track_id, sentiment FROM track_feedback WHERE profile_id = ?",
                (profile_id,),
            ).fetchall()
            return {str(r["track_id"]): int(r["sentiment"]) for r in rows}

    def clear_feedback(self, profile_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM movie_ratings WHERE profile_id = ?", (profile_id,))
            conn.execute("DELETE FROM track_feedback WHERE profile_id = ?", (profile_id,))

    # --- Mood History ---
    def log_mood(self, profile_id: str, mood_info: Dict[str, Any]) -> None:
        text = str(mood_info.get("input_text", "")).strip()
        if not text:
            return
        with self._connect() as conn:
            # Avoid duplicate consecutive entries
            last = conn.execute(
                "SELECT mood_text FROM mood_history WHERE profile_id = ? ORDER BY id DESC LIMIT 1",
                (profile_id,),
            ).fetchone()
            if last and last["mood_text"] == text:
                return
            conn.execute(
                """
                INSERT INTO mood_history (profile_id, mood_text, valence, energy, dominant_emotion, intent, trajectory, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile_id,
                    text,
                    float(mood_info["valence"]),
                    float(mood_info["energy"]),
                    str(mood_info["dominant_emotion"]),
                    str(mood_info["intent"]),
                    str(mood_info["trajectory"]),
                    time.time(),
                ),
            )

    def get_mood_history(self, profile_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, mood_text, valence, energy, dominant_emotion, intent, trajectory, created_at
                FROM mood_history
                WHERE profile_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (profile_id, int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Watchlist / Saved Playlist ---
    def toggle_watchlist(
        self,
        profile_id: str,
        item_type: str,
        item_id: str,
        title: str,
        subtitle: str = "",
        image_url: str = "",
        preview_url: str = "",
    ) -> bool:
        """Toggles an item in the profile's watchlist. Returns True if saved, False if removed."""
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM watchlist WHERE profile_id = ? AND item_type = ? AND item_id = ?",
                (profile_id, item_type, str(item_id)),
            ).fetchone()
            if exists:
                conn.execute(
                    "DELETE FROM watchlist WHERE profile_id = ? AND item_type = ? AND item_id = ?",
                    (profile_id, item_type, str(item_id)),
                )
                return False
            conn.execute(
                """
                INSERT INTO watchlist (profile_id, item_type, item_id, title, subtitle, image_url, preview_url, added_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (profile_id, item_type, str(item_id), title, subtitle, image_url, preview_url, time.time()),
            )
            return True

    def get_watchlist(self, profile_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT item_type, item_id, title, subtitle, image_url, preview_url, added_at
                FROM watchlist
                WHERE profile_id = ?
                ORDER BY added_at DESC
                """,
                (profile_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Media Cache ---
    def get_media_cache(self, cache_key: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT image_url, preview_url, external_url, source FROM media_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            return dict(row) if row else None

    def set_media_cache(
        self,
        cache_key: str,
        image_url: Optional[str],
        preview_url: Optional[str],
        external_url: Optional[str],
        source: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO media_cache (cache_key, image_url, preview_url, external_url, source, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (cache_key, image_url, preview_url, external_url, source, time.time()),
            )
