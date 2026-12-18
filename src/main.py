"""FastAPI Recommendation Service for AuraMatch v2.0 — Mood-Based Movie & Music Recommender."""
import os
import time
from typing import Dict, Any, Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from src.data_loader import load_data
from src.database import AuraDatabase
from src.mood_analyzer import MoodAnalyzer
from src.semantic_engine import SemanticEngine
from src.collaborative_model import CollaborativeFilteringModel, MusicTasteModel
from src.content_filter import ContentFilter
from src.hybrid_reranker import HybridReranker
from src.mood_arc import MoodArcGenerator
from src.media_enrichment import MediaEnricher
from src.explainer import RecommendationExplainer
from src.evaluator import OfflineEvaluator

app = FastAPI(
    title="AuraMatch v2.0 — Mood-Based Movie & Music Recommender API",
    description=(
        "Hybrid recommendation engine combining Affective NLP, TF-IDF/LSA Semantic Search, "
        "TruncatedSVD Collaborative Filtering, Rocchio Music Active Learning, Iso-Principle "
        "Mood Journey Arcs, MMR Diversity Re-ranking, and Live Media Previews."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Core Engine Initialization
df_movies, df_ratings, df_tracks = load_data()
db = AuraDatabase()
mood_analyzer = MoodAnalyzer()
semantic_engine = SemanticEngine(n_components=32, random_state=42).fit(df_movies, df_tracks)
cf_model = CollaborativeFilteringModel(n_factors=12, random_state=42).fit(df_ratings, df_movies)
music_taste_model = MusicTasteModel(df_tracks)
content_filter = ContentFilter()
reranker = HybridReranker()
arc_generator = MoodArcGenerator()
media_enricher = MediaEnricher(db=db)
explainer = RecommendationExplainer()

# Pre-computed rigorous offline evaluation metrics cache (including 80/20 held-out comparison)
metrics_cache = OfflineEvaluator.evaluate_benchmark(
    reranker=reranker,
    content_filter=content_filter,
    cf_model=cf_model,
    df_movies=df_movies,
    df_tracks=df_tracks,
    df_ratings=df_ratings,
)


# --- Pydantic Schemas ---
class MoodRequest(BaseModel):
    mood_text: str = Field(..., json_schema_extra={"example": "exhausted after a long week but want something uplifting"})
    profile_id: str = Field("guest", description="Active user or persona profile ID")
    valence_override: Optional[float] = Field(None, ge=0.0, le=1.0)
    energy_override: Optional[float] = Field(None, ge=0.0, le=1.0)
    novelty_weight: float = Field(0.20, ge=0.0, le=1.0)
    diversity_weight: float = Field(0.35, ge=0.0, le=1.0)
    top_k: int = Field(6, ge=1, le=20)
    enrich_media: bool = Field(True, description="Fetch/use cached iTunes 30s audio previews & movie posters")


class FeedbackRequest(BaseModel):
    profile_id: str = Field("guest")
    item_type: str = Field(..., description="'movie' or 'music'", json_schema_extra={"example": "movie"})
    item_id: str = Field(..., json_schema_extra={"example": "1"})
    rating: Optional[float] = Field(None, ge=1.0, le=5.0)
    action: Optional[str] = Field(None, description="'like' or 'dislike'", json_schema_extra={"example": "like"})


class ProfileCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=40)
    tagline: str = Field("", max_length=120)


class WatchlistToggleRequest(BaseModel):
    profile_id: str = Field("guest")
    item_type: str = Field(..., description="'movie' or 'music'")
    item_id: str
    title: str
    subtitle: str = ""
    image_url: str = ""
    preview_url: str = ""


# --- Health & Presets ---
@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "version": "2.0.0",
        "movies_loaded": len(df_movies),
        "tracks_loaded": len(df_tracks),
        "ratings_loaded": len(df_ratings),
        "cf_model_fitted": cf_model.is_fitted,
        "nlp_backend": mood_analyzer.backend_name,
        "profiles_count": len(db.list_profiles()),
    }


@app.get("/api/presets")
def get_mood_presets():
    return {
        "presets": [
            {
                "title": "Exhausted → Uplift",
                "text": "exhausted after a brutal week but want something uplifting to recharge",
                "valence": 0.88,
                "energy": 0.72,
                "icon": "sparkles",
            },
            {
                "title": "Rainy Neon Tokyo",
                "text": "rainy neon Tokyo 3am loneliness, wistful and atmospheric",
                "valence": 0.34,
                "energy": 0.32,
                "icon": "cloud-rain",
            },
            {
                "title": "Sunday Morning Cozy",
                "text": "drinking coffee on a warm peaceful Sunday morning with gentle acoustic vibes",
                "valence": 0.82,
                "energy": 0.32,
                "icon": "coffee",
            },
            {
                "title": "3AM Coding & Cyberpunk",
                "text": "late night coding sprint with neon cyberpunk energy and deep focus",
                "valence": 0.42,
                "energy": 0.80,
                "icon": "terminal",
            },
            {
                "title": "Gym Beast Mode",
                "text": "furious and pumped, ready to channel all my anger into a heavy workout",
                "valence": 0.22,
                "energy": 0.95,
                "icon": "flame",
            },
            {
                "title": "Cozy Romance",
                "text": "cozy evening in love, looking for something sweet, warm and romantic",
                "valence": 0.86,
                "energy": 0.42,
                "icon": "heart",
            },
        ]
    }


# --- Profiles & Personas ---
@app.get("/api/profiles")
def list_profiles():
    return {"profiles": db.list_profiles()}


@app.post("/api/profiles")
def create_profile(req: ProfileCreateRequest):
    profile = db.create_profile(profile_id=req.name, name=req.name, tagline=req.tagline)
    return {"status": "created", "profile": profile, "profiles": db.list_profiles()}


# --- Mood Analysis & Main Hybrid Recommendation ---
@app.post("/api/analyze-mood")
def analyze_mood_endpoint(req: MoodRequest):
    analysis = mood_analyzer.analyze(req.mood_text)
    if req.valence_override is not None:
        analysis["valence"] = float(round(req.valence_override, 3))
    if req.energy_override is not None:
        analysis["energy"] = float(round(req.energy_override, 3))
    return analysis


@app.post("/api/recommend")
def recommend_endpoint(req: MoodRequest):
    """End-to-end hybrid recommendation for movies, music, and score attribution."""
    start_time = time.time()

    # 1. Affective NLP Analysis
    mood_info = mood_analyzer.analyze(req.mood_text)
    target_valence = req.valence_override if req.valence_override is not None else mood_info["valence"]
    target_energy = req.energy_override if req.energy_override is not None else mood_info["energy"]
    dominant_emotion = mood_info["dominant_emotion"]

    mood_info_effective = {
        **mood_info,
        "valence": round(target_valence, 3),
        "energy": round(target_energy, 3),
    }

    # Log to SQLite mood history (only on fresh text queries, not micro-slider drags)
    if req.valence_override is None and req.energy_override is None and req.mood_text.strip():
        db.log_mood(req.profile_id, mood_info_effective)

    # 2. Semantic TF-IDF + LSA Thematic Scoring
    movie_sem = semantic_engine.score_movies_for_query(req.mood_text)
    track_sem = semantic_engine.score_tracks_for_query(req.mood_text)

    # 3. Content-Based Scoring
    scored_movies_df = content_filter.score_movies(
        df_movies, target_valence, target_energy, dominant_emotion, semantic_scores=movie_sem
    )
    scored_tracks_df = content_filter.score_music_tracks(
        df_tracks, target_valence, target_energy, dominant_emotion, semantic_scores=track_sem
    )

    # 4. Profile-Specific Collaborative Filtering (Movies) & Rocchio Active Learning (Music)
    profile_movie_ratings = db.get_movie_ratings(req.profile_id)
    profile_track_feedback = db.get_track_feedback(req.profile_id)
    has_movie_ratings = len(profile_movie_ratings) > 0
    has_track_feedback = len(profile_track_feedback) > 0

    movie_id_list = [int(mid) for mid in df_movies["movie_id"]]
    track_id_list = [str(tid) for tid in df_tracks["track_id"]]

    cf_scores = cf_model.predict_session_user(profile_movie_ratings, movie_id_list)
    music_taste_scores = music_taste_model.predict_taste_scores(profile_track_feedback, track_id_list)

    # 5. Hybrid Re-Ranking with MMR Diversity & Score Breakdown
    rec_movies = reranker.rerank_movies(
        df_movies=scored_movies_df,
        cf_scores=cf_scores,
        novelty_weight=req.novelty_weight,
        diversity_weight=req.diversity_weight,
        top_k=req.top_k,
        has_personal_ratings=has_movie_ratings,
    )

    rec_music = reranker.rerank_music(
        df_tracks=scored_tracks_df,
        novelty_weight=req.novelty_weight,
        diversity_weight=req.diversity_weight,
        top_k=req.top_k,
        taste_scores=music_taste_scores,
        has_track_feedback=has_track_feedback,
    )

    # 6. Watchlist flags & Explanations
    saved_keys = {(w["item_type"], str(w["item_id"])) for w in db.get_watchlist(req.profile_id)}
    for movie in rec_movies:
        movie["explanation"] = explainer.explain_movie(movie, mood_info_effective, has_personal_ratings=has_movie_ratings)
        movie["user_rating"] = profile_movie_ratings.get(movie["movie_id"], None)
        movie["saved"] = ("movie", str(movie["movie_id"])) in saved_keys

    for track in rec_music:
        track["explanation"] = explainer.explain_music(track, mood_info_effective, has_track_feedback=has_track_feedback)
        track["liked"] = profile_track_feedback.get(track["track_id"], None)
        track["saved"] = ("music", str(track["track_id"])) in saved_keys

    # 7. Optional Live Media Enrichment (cached in SQLite after first hit)
    if req.enrich_media:
        media_enricher.enrich_batch(rec_movies, rec_music)

    latency_ms = round((time.time() - start_time) * 1000, 2)

    return {
        "profile_id": req.profile_id,
        "mood_analysis": mood_info_effective,
        "recommendations": {
            "movies": rec_movies,
            "music": rec_music,
        },
        "meta": {
            "latency_ms": latency_ms,
            "novelty_weight": req.novelty_weight,
            "diversity_weight": req.diversity_weight,
            "active_ratings_count": len(profile_movie_ratings),
            "active_track_feedback_count": len(profile_track_feedback),
            "personalization_mode": "personalized_svd" if has_movie_ratings else "cold_start_bayesian",
            "catalog_size": {"movies": len(df_movies), "music": len(df_tracks)},
        },
    }


# --- Iso-Principle Mood Journey Arc ---
@app.post("/api/mood-arc")
def mood_arc_endpoint(req: MoodRequest):
    """Generates a 5-stage Iso-Principle progressive soundtrack + paired feature film."""
    mood_info = mood_analyzer.analyze(req.mood_text)
    if req.valence_override is not None:
        mood_info["valence"] = float(round(req.valence_override, 3))
    if req.energy_override is not None:
        mood_info["energy"] = float(round(req.energy_override, 3))

    profile_movie_ratings = db.get_movie_ratings(req.profile_id)
    profile_track_feedback = db.get_track_feedback(req.profile_id)
    cf_scores = cf_model.predict_session_user(profile_movie_ratings, [int(mid) for mid in df_movies["movie_id"]])
    taste_scores = music_taste_model.predict_taste_scores(profile_track_feedback, [str(tid) for tid in df_tracks["track_id"]])

    arc = arc_generator.build_arc(
        df_tracks=df_tracks,
        df_movies=df_movies,
        mood_info=mood_info,
        cf_scores=cf_scores,
        taste_scores=taste_scores if profile_track_feedback else None,
        steps=5,
    )

    if req.enrich_media:
        movies_to_enrich = [arc["paired_movie"]] if arc.get("paired_movie") else []
        media_enricher.enrich_batch(movies_to_enrich, arc["tracks"])

    arc["m3u_playlist"] = arc_generator.to_m3u(arc["tracks"], title=arc["journey_title"])
    return arc


# --- Active Feedback, Watchlist & Mood History ---
@app.post("/api/feedback")
def record_feedback(fb: FeedbackRequest):
    """Persists real-time user ratings and likes in SQLite for live personalization."""
    if fb.item_type == "movie":
        try:
            m_id = int(fb.item_id)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid movie ID")

        if fb.rating is not None:
            rating_val = float(fb.rating)
        elif fb.action == "like":
            rating_val = 5.0
        elif fb.action == "dislike":
            rating_val = 1.0
        else:
            raise HTTPException(status_code=400, detail="Provide rating or action")

        db.set_movie_rating(fb.profile_id, m_id, rating_val)
        return {
            "status": "success",
            "profile_id": fb.profile_id,
            "message": f"Recorded rating {rating_val} for movie {m_id}",
            "active_session_ratings": db.get_movie_ratings(fb.profile_id),
        }

    if fb.item_type == "music":
        t_id = str(fb.item_id)
        if fb.action == "like":
            sent = 1
        elif fb.action == "dislike":
            sent = -1
        else:
            raise HTTPException(status_code=400, detail="Music feedback requires action 'like' or 'dislike'")

        db.set_track_feedback(fb.profile_id, t_id, sent)
        return {
            "status": "success",
            "profile_id": fb.profile_id,
            "message": f"Recorded feedback '{fb.action}' for track {t_id}",
            "active_track_likes": db.get_track_feedback(fb.profile_id),
        }

    raise HTTPException(status_code=400, detail="item_type must be 'movie' or 'music'")


@app.get("/api/session-feedback")
def get_session_feedback(profile_id: str = Query("guest")):
    return {
        "profile_id": profile_id,
        "movies": {str(k): v for k, v in db.get_movie_ratings(profile_id).items()},
        "music": db.get_track_feedback(profile_id),
    }


@app.post("/api/clear-feedback")
def clear_feedback(profile_id: str = Query("guest")):
    db.clear_feedback(profile_id)
    return {"status": "cleared", "profile_id": profile_id}


@app.get("/api/mood-history")
def get_mood_history(profile_id: str = Query("guest"), limit: int = Query(20, ge=1, le=100)):
    return {"profile_id": profile_id, "history": db.get_mood_history(profile_id, limit=limit)}


@app.get("/api/watchlist")
def get_watchlist(profile_id: str = Query("guest")):
    items = db.get_watchlist(profile_id)
    return {"profile_id": profile_id, "items": items}


@app.post("/api/watchlist/toggle")
def toggle_watchlist(req: WatchlistToggleRequest):
    saved = db.toggle_watchlist(
        profile_id=req.profile_id,
        item_type=req.item_type,
        item_id=req.item_id,
        title=req.title,
        subtitle=req.subtitle,
        image_url=req.image_url,
        preview_url=req.preview_url,
    )
    return {"status": "saved" if saved else "removed", "saved": saved, "items": db.get_watchlist(req.profile_id)}


@app.get("/api/watchlist/export.m3u", response_class=PlainTextResponse)
def export_watchlist_m3u(profile_id: str = Query("guest")):
    items = [w for w in db.get_watchlist(profile_id) if w["item_type"] == "music"]
    tracks = [
        {"track_name": i["title"], "artists": i["subtitle"], "preview_url": i["preview_url"], "duration_ms": 210000}
        for i in items
    ]
    return arc_generator.to_m3u(tracks, title=f"AuraMatch Saved Playlist ({profile_id})")


# --- Offline Evaluation Metrics ---
@app.get("/api/metrics")
def get_offline_metrics():
    """Returns rigorous offline evaluation metrics including 80/20 held-out 4-model benchmark."""
    return metrics_cache


# --- Static Files & SPA Entrypoint ---
static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
def serve_index():
    index_file = os.path.join(static_dir, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "AuraMatch v2.0 API is active."}
