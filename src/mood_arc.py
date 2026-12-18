"""Iso-Principle Mood Journey Arc Generator (Music Therapy-Inspired Progressive Sequencing).

In music therapy, the Iso-Principle recommends matching a listener's *current* affective
state first and gradually stepping tempo, energy, and valence toward their *target* state
rather than jumping abruptly. This module builds a 5-stage progressive soundtrack arc paired
with a feature film calibrated to the journey's destination mood.
"""
from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd

STAGE_META = [
    ("Stage 1 · Anchor", "Meets you right where you are emotionally to build resonance."),
    ("Stage 2 · Ease In", "Gently shifts the harmonic texture without jarring your nervous system."),
    ("Stage 3 · Bridge", "Crosses the emotional midpoint, opening space for momentum."),
    ("Stage 4 · Lift", "Elevates tempo and melodic brightness toward your destination state."),
    ("Stage 5 · Arrival", "Locks in your target mood with full sonic clarity."),
]


class MoodArcGenerator:
    """Generates a 5-track progressive Iso-Principle Mood Arc + paired Feature Film."""

    def build_arc(
        self,
        df_tracks: pd.DataFrame,
        df_movies: pd.DataFrame,
        mood_info: Dict[str, Any],
        cf_scores: Dict[int, float],
        taste_scores: Optional[Dict[str, float]] = None,
        steps: int = 5,
    ) -> Dict[str, Any]:
        """Builds a smooth 5-step valence/energy trajectory from current state to target state."""
        start_v = float(mood_info.get("current_valence", mood_info["valence"]))
        start_e = float(mood_info.get("current_energy", mood_info["energy"]))
        end_v = float(mood_info["valence"])
        end_e = float(mood_info["energy"])

        # If prompt has no contrast (start ≈ end), craft a subtle organic wave leading into target
        if np.hypot(end_v - start_v, end_e - start_e) < 0.12:
            if end_v >= 0.55:
                # Warm-up ramp: start slightly calmer/gentler, blossom into target
                start_v = max(0.35, end_v - 0.22)
                start_e = max(0.18, end_e - 0.28)
            else:
                # Gentle descent / atmospheric immersion arc
                start_v = min(0.68, end_v + 0.18)
                start_e = min(0.65, end_e + 0.20)

        used_track_ids = set()
        used_artists = set()
        arc_tracks: List[Dict[str, Any]] = []

        # Smooth S-curve interpolation (ease-in-out) feels more musical than rigid linear steps
        t_values = np.linspace(0.0, 1.0, steps)
        eased = [float(3 * (t ** 2) - 2 * (t ** 3)) for t in t_values]

        for idx, alpha in enumerate(eased):
            step_v = round(start_v + alpha * (end_v - start_v), 3)
            step_e = round(start_e + alpha * (end_e - start_e), 3)
            target_bpm = 65.0 + step_e * 95.0

            best_row = None
            best_score = -float("inf")

            for _, row in df_tracks.iterrows():
                tid = str(row["track_id"])
                if tid in used_track_ids:
                    continue

                v = float(row["valence"])
                e = float(row["energy"])
                bpm = float(row.get("tempo", 110.0))
                dist = np.sqrt(0.50 * (v - step_v) ** 2 + 0.42 * (e - step_e) ** 2 + 0.08 * ((bpm - target_bpm) / 120.0) ** 2)
                fit = max(0.0, 1.0 - dist)

                # Slight penalty for repeating the same artist inside a 5-song journey
                artist_pen = 0.12 if row["artists"] in used_artists else 0.0
                taste_bonus = 0.10 * float(taste_scores.get(tid, 0.5)) if taste_scores else 0.0
                score = fit + taste_bonus - artist_pen

                if score > best_score:
                    best_score = score
                    best_row = row

            if best_row is not None:
                tid = str(best_row["track_id"])
                used_track_ids.add(tid)
                used_artists.add(best_row["artists"])
                stage_name, stage_desc = STAGE_META[idx] if idx < len(STAGE_META) else (f"Stage {idx+1}", "Progressive step")

                arc_tracks.append({
                    "step": idx + 1,
                    "stage_label": stage_name,
                    "stage_note": stage_desc,
                    "target_valence": step_v,
                    "target_energy": step_e,
                    "track_id": tid,
                    "track_name": best_row["track_name"],
                    "artists": best_row["artists"],
                    "album_name": best_row["album_name"],
                    "track_genre": best_row["track_genre"],
                    "valence": float(best_row["valence"]),
                    "energy": float(best_row["energy"]),
                    "tempo": float(best_row["tempo"]),
                    "cover_art": best_row["cover_art"],
                    "preview_url": None,
                    "duration_ms": int(best_row["duration_ms"]),
                    "arc_fit": round(float(max(0.0, min(1.0, best_score))), 3),
                })

        # Select the best Feature Film for the destination mood
        paired_movie = None
        best_movie_sc = -float("inf")
        for _, m in df_movies.iterrows():
            mid = int(m["movie_id"])
            dist = np.hypot(float(m["mood_valence"]) - end_v, float(m["mood_energy"]) - end_e)
            mood_fit = max(0.0, 1.0 - dist / np.sqrt(2))
            cf_norm = float(cf_scores.get(mid, 3.7)) / 5.0
            sc = 0.65 * mood_fit + 0.35 * cf_norm
            if sc > best_movie_sc:
                best_movie_sc = sc
                paired_movie = {
                    "movie_id": mid,
                    "title": m["title"],
                    "release_year": int(m["release_year"]),
                    "genres": str(m["genres"]).split("|"),
                    "director": m["director"],
                    "overview": m["overview"],
                    "vote_average": float(m["vote_average"]),
                    "poster_url": m["poster_url"],
                    "mood_valence": float(m["mood_valence"]),
                    "mood_energy": float(m["mood_energy"]),
                    "cf_rating": round(float(cf_scores.get(mid, 3.7)), 2),
                    "pairing_rationale": (
                        f"Paired as your destination feature film — aligns with Stage 5 "
                        f"({mood_info.get('dominant_emotion', 'Target')} · Valence {int(end_v*100)}%, Energy {int(end_e*100)}%)."
                    ),
                }

        total_duration_min = round(sum(t["duration_ms"] for t in arc_tracks) / 60000.0, 1)

        return {
            "journey_title": f"{mood_info.get('current_emotion', 'Current')} → {mood_info.get('dominant_emotion', 'Target')} Soundscape",
            "principle": "Iso-Principle Progressive Arc",
            "start_point": {"valence": round(start_v, 3), "energy": round(start_e, 3)},
            "end_point": {"valence": round(end_v, 3), "energy": round(end_e, 3)},
            "total_duration_min": total_duration_min,
            "tracks": arc_tracks,
            "paired_movie": paired_movie,
        }

    @staticmethod
    def to_m3u(arc_tracks: List[Dict[str, Any]], title: str = "AuraMatch Mood Journey") -> str:
        """Exports a list of tracks into standard Extended M3U playlist format."""
        lines = ["#EXTM3U", f"#PLAYLIST:{title}"]
        for t in arc_tracks:
            sec = int(t.get("duration_ms", 210000) / 1000)
            artist = t.get("artists", "Unknown Artist")
            name = t.get("track_name", "Unknown Track")
            url = t.get("preview_url") or f"https://open.spotify.com/search/{artist}%20{name}".replace(" ", "%20")
            lines.append(f"#EXTINF:{sec},{artist} - {name}")
            lines.append(url)
        return "\n".join(lines) + "\n"
