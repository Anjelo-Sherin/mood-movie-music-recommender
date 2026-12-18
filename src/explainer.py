"""Explainability Engine generating human-interpretable rationales for recommendations."""
from typing import Dict, Any


class RecommendationExplainer:
    """Generates crisp, context-rich explanations explaining WHY each item was recommended."""

    @staticmethod
    def explain_movie(item: Dict[str, Any], mood_info: Dict[str, Any], has_personal_ratings: bool = False) -> str:
        """Constructs a tailored one-line explanation for a recommended movie."""
        v = item.get("mood_valence", 0.5)
        e = item.get("mood_energy", 0.5)
        cf_r = item.get("cf_rating", 3.7)
        sem = item.get("semantic_score", 0.0)
        nov = item.get("novelty_score", 0.2)
        genres = ", ".join(item.get("genres", [])[:2])
        emotion = mood_info.get("dominant_emotion", "Neutral")
        intent = mood_info.get("intent", "balanced")

        # 1. Strong semantic thematic hit (e.g., "rainy neon Tokyo loneliness")
        if sem >= 0.45:
            return (
                f"Direct thematic match ({int(sem * 100)}% plot & atmosphere overlap) with "
                f"{genres.lower()} storytelling tuned to your {emotion.lower()} vibe."
            )

        # 2. Personalized SVD taste boost
        if has_personal_ratings and cf_r >= 4.25:
            return (
                f"Personalized for your taste profile (predicted {cf_r}★ via SVD) while matching "
                f"your {emotion.lower()} mood with {genres.lower()} pacing."
            )

        # 3. High Novelty hidden gem
        if nov > 0.55 and item.get("score_breakdown", {}).get("novelty", 0) >= 20:
            return (
                f"Surfaced for serendipity: a celebrated hidden gem ({item['vote_average']}★) "
                f"blending {genres.lower()} with your {emotion.lower()} state."
            )

        # 4. Mood regulation / uplift transition
        if intent == "mood_regulation":
            return (
                f"Guides your transition toward {emotion.lower()} with vibrant {genres.lower()} "
                f"energy ({int(v * 100)}% positivity) and an uplifting payoff."
            )

        # 5. Catharsis / low valence resonance
        if v < 0.42:
            return (
                f"Deep emotional resonance: an evocative {genres.lower()} journey offering gentle "
                f"catharsis and immersive atmosphere."
            )

        # 6. High-energy adrenaline
        if e > 0.80:
            return (
                f"Matches your high-energy frequency with kinetic {genres.lower()} pacing and "
                f"electrifying visual craft."
            )

        # 7. Cozy / warm comfort
        if e < 0.45 and v > 0.65:
            return (
                f"Comforting warm ambiance: a gentle {genres.lower()} story designed to soothe "
                f"stress and help you unwind."
            )

        return (
            f"Aligned with your {emotion.lower()} mood through balanced {genres.lower()} themes "
            f"and a strong {item['vote_average']}★ reception."
        )

    @staticmethod
    def explain_music(item: Dict[str, Any], mood_info: Dict[str, Any], has_track_feedback: bool = False) -> str:
        """Constructs a tailored one-line explanation for a recommended music track."""
        v = item.get("valence", 0.5)
        e = item.get("energy", 0.5)
        tempo = int(item.get("tempo", 110))
        dance = item.get("danceability", 0.5)
        sem = item.get("semantic_score", 0.0)
        taste = item.get("taste_score", 0.5)
        genre = item.get("track_genre", "music")
        emotion = mood_info.get("dominant_emotion", "Neutral")
        intent = mood_info.get("intent", "balanced")

        # 1. Active learning taste match
        if has_track_feedback and taste >= 0.72:
            return (
                f"Boosted by your music taste profile ({int(taste * 100)}% affinity) — "
                f"pairs {genre} texture ({tempo} BPM) with your {emotion.lower()} state."
            )

        # 2. Direct semantic match
        if sem >= 0.45:
            return (
                f"Thematic & vibe match ({int(sem * 100)}% tag resonance): {genre} soundscape "
                f"at {tempo} BPM tailored to your prompt."
            )

        # 3. Mood regulation / uplifting shift
        if intent == "mood_regulation" or v > 0.85:
            return (
                f"Picks you up with radiant {int(v * 100)}% harmonic valence and an infectious "
                f"{tempo} BPM {genre} groove."
            )

        # 4. Catharsis / slow melancholy / ambient
        if v < 0.35 and e < 0.38:
            return (
                f"Meditative resonance: spacious {genre} instrumentation and a calm {tempo} BPM "
                f"cadence that gives you breathing room."
            )

        # 5. High adrenaline / workout / anger release
        if e > 0.82:
            return (
                f"High-octane sonic drive: {int(e * 100)}% raw energy and a driving {tempo} BPM "
                f"{genre} pulse to fuel momentum."
            )

        # 6. Cozy / chill morning
        if e < 0.50 and v > 0.62:
            return (
                f"Soothing {genre} texture: warm melodic glow and gentle {tempo} BPM pacing "
                f"ideal for unwinding."
            )

        # 7. Dance / groove
        if dance > 0.72:
            return (
                f"Irresistible rhythmic bounce: {int(dance * 100)}% danceability and upbeat "
                f"{genre} bassline fitting your {emotion.lower()} vibe."
            )

        return (
            f"Sonic profile mirrors your {emotion.lower()} frequency with {int(v * 100)}% valence "
            f"and {tempo} BPM {genre} rhythm."
        )
