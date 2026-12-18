"""Comprehensive test suite for AuraMatch v2.0 features."""
import os
import tempfile
import pytest
from starlette.testclient import TestClient

os.environ["ENABLE_LIVE_MEDIA"] = "false"

from src.data_loader import load_data
from src.database import AuraDatabase
from src.mood_analyzer import MoodAnalyzer
from src.semantic_engine import SemanticEngine
from src.collaborative_model import CollaborativeFilteringModel, MusicTasteModel
from src.mood_arc import MoodArcGenerator
from src.evaluator import OfflineEvaluator
from src.hybrid_reranker import HybridReranker
from src.main import app


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_expanded_catalog_and_rating_calibration():
    df_movies, df_ratings, df_tracks = load_data()
    assert len(df_movies) >= 90
    assert len(df_tracks) >= 90
    assert len(df_ratings) >= 5000
    # Verify rating calibration bug from v1.0 is permanently fixed
    assert 3.2 <= float(df_ratings["rating"].mean()) <= 4.3
    assert float(df_ratings["rating"].max()) == 5.0


def test_semantic_thematic_search():
    df_movies, _, df_tracks = load_data()
    se = SemanticEngine().fit(df_movies, df_tracks)
    scores = se.score_movies_for_query("rainy neon Tokyo loneliness")
    top3_ids = [mid for mid, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]]
    top3_titles = set(df_movies[df_movies["movie_id"].isin(top3_ids)]["title"].tolist())
    assert "Lost in Translation" in top3_titles


def test_idiom_and_prototype_affective_nlp():
    analyzer = MoodAnalyzer(enable_hf=False)
    res_burnt = analyzer.analyze("completely burnt out from deadlines, need something cozy to unwind")
    assert res_burnt["intent"] == "mood_regulation"
    assert res_burnt["current_emotion"] == "Exhaustion"
    assert res_burnt["dominant_emotion"] == "Calm"
    assert res_burnt["valence"] > 0.70

    res_scaries = analyzer.analyze("sunday scaries hitting hard tonight")
    assert res_scaries["dominant_emotion"] == "Anxiety"
    assert res_scaries["valence"] < 0.45


def test_sqlite_persistence_roundtrip():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_aura.db")
        db = AuraDatabase(db_path=db_path)
        assert len(db.list_profiles()) == 5

        db.create_profile("alex", "Alex", "Loves indie films")
        db.set_movie_rating("alex", 1, 5.0)
        db.set_track_feedback("alex", "track_01", 1)
        saved = db.toggle_watchlist("alex", "movie", "1", "Spider-Verse", "2018")
        assert saved is True

        # Re-open fresh connection to confirm true persistence
        db2 = AuraDatabase(db_path=db_path)
        assert db2.get_movie_ratings("alex")[1] == 5.0
        assert db2.get_track_feedback("alex")["track_01"] == 1
        assert len(db2.get_watchlist("alex")) == 1


def test_music_rocchio_active_learning():
    _, _, df_tracks = load_data()
    mt = MusicTasteModel(df_tracks)
    # Persona likes ambient/lo-fi and dislikes heavy metal
    feedback = {"track_33": 1, "track_34": 1, "track_51": 1, "track_74": -1, "track_78": -1}
    scores = mt.predict_taste_scores(feedback, df_tracks["track_id"].tolist())
    # Similar lo-fi track_41 ("Feather" by Nujabes) should outscore metal track_86 ("Enter Sandman")
    assert scores["track_41"] > scores["track_86"] + 0.20


def test_persona_personalization_differences(client):
    prompt = "late night atmospheric dreamlike escape"
    r_scifi = client.post("/api/recommend", json={"mood_text": prompt, "profile_id": "scifi_buff", "enrich_media": False}).json()
    r_ghibli = client.post("/api/recommend", json={"mood_text": prompt, "profile_id": "cozy_ghibli", "enrich_media": False}).json()

    scifi_titles = [m["title"] for m in r_scifi["recommendations"]["movies"][:4]]
    ghibli_titles = [m["title"] for m in r_ghibli["recommendations"]["movies"][:4]]
    assert scifi_titles != ghibli_titles
    assert r_scifi["meta"]["personalization_mode"] == "personalized_svd"

    # Verify per-card score_breakdown sums to ~100%
    for m in r_scifi["recommendations"]["movies"]:
        bd = m["score_breakdown"]
        total_pct = bd["mood_fit"] + bd["semantic_match"] + bd["taste_cf"] + bd["novelty"]
        assert 98.0 <= total_pct <= 102.0


def test_iso_principle_mood_arc_and_m3u(client):
    res = client.post(
        "/api/mood-arc",
        json={
            "mood_text": "exhausted after a brutal week but want something uplifting",
            "profile_id": "guest",
            "enrich_media": False,
        },
    )
    assert res.status_code == 200
    arc = res.json()
    tracks = arc["tracks"]
    assert len(tracks) == 5
    # Verify non-repeating tracks and upward emotional trajectory from Step 1 to Step 5
    assert len({t["track_id"] for t in tracks}) == 5
    assert tracks[-1]["valence"] > tracks[0]["valence"] + 0.30
    assert tracks[-1]["energy"] > tracks[0]["energy"] + 0.25
    assert arc["paired_movie"] is not None
    assert arc["m3u_playlist"].startswith("#EXTM3U")


def test_heldout_four_model_benchmark(client):
    res = client.get("/api/metrics")
    assert res.status_code == 200
    data = res.json()
    comp = data["heldout_model_comparison"]
    assert len(comp) == 4

    by_name = {row["model"]: row for row in comp}
    # Hybrid + MMR must beat Popularity Baseline on RMSE and beat SVD-Only on Diversity (ILD)
    assert by_name["Hybrid + MMR (v2.0)"]["rmse"] < by_name["Popularity Baseline"]["rmse"]
    assert by_name["Hybrid + MMR (v2.0)"]["intra_list_diversity"] > by_name["SVD-Only"]["intra_list_diversity"]
