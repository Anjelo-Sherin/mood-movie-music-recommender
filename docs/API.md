# AuraMatch v2.0 REST API Reference

- **Base URL:** `http://localhost:8013`
- **Interactive Swagger UI:** `http://localhost:8013/docs`

---

## Endpoints Overview

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health check, catalog sizes, NLP backend, and profile counts. |
| `GET` | `/api/presets` | Canonical mood & thematic presets. |
| `GET` | `/api/profiles` | List all persisted user/persona profiles with rating & watchlist counts. |
| `POST` | `/api/profiles` | Create a new custom taste profile in SQLite. |
| `POST` | `/api/analyze-mood` | Parse free-text mood into current & target Valence/Energy, emotion, and confidence. |
| `POST` | `/api/recommend` | Main hybrid recommendation endpoint returning movies, tracks, explanations, and `score_breakdown`. |
| `POST` | `/api/mood-arc` | Generate a 5-stage Iso-Principle progressive soundtrack + paired feature film + `.m3u` text. |
| `POST` | `/api/feedback` | Persist per-profile movie star ratings (SVD) or track likes/dislikes (Rocchio). |
| `GET` | `/api/session-feedback` | Retrieve persisted ratings and likes for a `profile_id`. |
| `POST` | `/api/clear-feedback` | Clear feedback for a `profile_id`. |
| `GET` | `/api/mood-history` | Retrieve timestamped mood history for a `profile_id`. |
| `GET` | `/api/watchlist` | Retrieve saved watchlist movies & tracks for a `profile_id`. |
| `POST` | `/api/watchlist/toggle` | Add or remove a movie/track from a profile's watchlist. |
| `GET` | `/api/watchlist/export.m3u` | Download saved music tracks as a standard `.m3u` playlist. |
| `GET` | `/api/metrics` | Retrieve offline benchmark metrics, 80/20 4-model comparison, and MMR curve. |

---

## Key Endpoint Examples

### `POST /api/recommend`
```json
{
  "mood_text": "rainy neon Tokyo 3am loneliness",
  "profile_id": "scifi_buff",
  "valence_override": null,
  "energy_override": null,
  "novelty_weight": 0.20,
  "diversity_weight": 0.35,
  "top_k": 6,
  "enrich_media": true
}
```

Each returned movie and track includes an additive `score_breakdown` summing to `100%`:
```json
"score_breakdown": {
  "mood_fit": 38.4,
  "semantic_match": 21.6,
  "taste_cf": 32.0,
  "novelty": 8.0
}
```

### `POST /api/mood-arc`
Returns a 5-stage Iso-Principle progressive queue (`tracks`), `start_point`, `end_point`, `paired_movie`, and ready-to-save `m3u_playlist` string.
