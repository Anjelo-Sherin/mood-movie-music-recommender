# AuraMatch v2.0 — Mood-Based Movie and Music Recommender

> **Day 13 of 30 Projects in 30 Days** · Recommender Systems · **Level:** Intermediate → Production-Grade  
> **"Tell it how you feel in a sentence — or speak it — and get personalized films, 30-second playable tracks, and an Iso-Principle Mood Journey Arc."**

---

## 1. Problem Statement & Overview

Traditional recommender systems are static: they recommend items solely from past click history. If you are having an exhausting week and want uplifting comfort, a standard collaborative filter will still suggest bleak thrillers just because you watched one last month.

**AuraMatch v2.0** solves this with a full-stack, multi-stage **Hybrid Recommender System**:

1. **Hybrid Affective NLP + Thematic Semantics:** Combines contrastive clause parsing (*"exhausted after a brutal week **but** want something uplifting"*), 180+ affective idioms/slang, zero-shot TF-IDF Affective Prototypes (plus optional Hugging Face GoEmotions transformer), and **TF-IDF + LSA plot/tag embeddings** so thematic queries like *"rainy neon Tokyo loneliness"* match semantically.
2. **Real-Scale Catalog + Live Previews & Artwork:** Curated **96 iconic films**, **96 Spotify tracks**, and **7,624 ratings** across 6 latent taste clusters — enriched on-demand via the free, zero-key **iTunes Search API** (and optional TMDB API) for **authentic theatrical posters & playable 30-second `.m4a` audio previews** cached in SQLite (with offline Web Audio synth fallback).
3. **Persistent SQLite Profiles, Personas & Dual Active Learning:** Switch between 5 built-in showcase personas (*Cold-Start Guest*, *Sci-Fi Buff*, *Cozy Ghibli Lover*, *Action Junkie*, *Art-House Soul*) or create your own. Movie ratings fold into **mean-centered TruncatedSVD** in $O(k \cdot N)$ without retraining; music likes/dislikes dynamically update a **Rocchio 5D audio-genre taste centroid**.
4. **Iso-Principle Mood Journey Arc:** Inspired by music therapy, builds a **5-stage progressive soundtrack** (*Anchor → Ease In → Bridge → Lift → Arrival*) smoothly stepping valence, energy, and BPM from where you are to where you want to be, paired with a destination feature film and one-click **`.m3u` playlist export**.
5. **Two-Stage Retrieval → MMR Diversity + Live Score Attribution:** Pre-filters top candidates before applying **Maximal Marginal Relevance (MMR)**, and displays a live **stacked score attribution bar** (`Mood · Semantic · SVD/Taste · Novelty`) plus a human-readable explanation on every card.
6. **Rigorous 80/20 Held-Out Evaluation:** Benchmarks **Popularity Baseline vs. Content-Only vs. SVD-Only vs. Hybrid + MMR** on a genuine zero-leakage train/test split (`RMSE`, `NDCG@5`, `MAP@5`, `Precision@5`, `ILD`, `Coverage`).

---

## 2. Visual Preview & Application Screenshots

### Main Dashboard, Persona Switcher, Voice Input & 2D Affective Plane
![AuraMatch v2.0 Dashboard](screenshots/dashboard.png)
*Figure 1: Main interactive interface featuring the persona switcher, Web Speech voice input button, Russell's 2D Affective Plane, live sliders, and mood trajectory bar.*

---

### Dual Recommendations Grid with Live Score Attribution & 30s Previews
![Recommendations Grid](screenshots/recommendations-grid.png)
*Figure 2: Dual recommendations grid showing authentic movie posters, calibrated SVD predictions, per-card stacked score-attribution bars (`Mood · Semantic · Taste · Novelty`), explainability rationales, and playable 30s iTunes track previews.*

---

### Iso-Principle 5-Stage Mood Journey Arc & Paired Feature Film
![Mood Journey Arc](screenshots/mood-journey-arc.png)
*Figure 3: Music therapy-inspired 5-stage progressive playlist stepping smoothly from exhaustion to uplift with an S-curve valence/energy chart, paired destination feature film, and `.m3u` playlist export.*

---

### Rigorous 80/20 Held-Out 4-Model Benchmark & MMR Trade-Off Curve
![Metrics & Benchmark](screenshots/metrics-evaluation.png)
*Figure 4: Built-in evaluation dashboard comparing Popularity Baseline, Content-Only, SVD-Only, and Hybrid + MMR on an 80/20 held-out split alongside the live MMR Diversity vs. Accuracy sensitivity curve.*

---

## 3. Architecture & Recommendation Workflow

```mermaid
flowchart TD
    A["1. Mood Prompt / Voice\n(Free-text + Persona Profile)"] --> B["2. Hybrid Affective NLP\n(Contrastive Split + Prototypes / HF)"]
    A --> S["3. Semantic Engine\n(TF-IDF + LSA Plot & Tag Cosine)"]
    B --> C["4. Multi-Modal Content Filter\n(Audio Features + Film Genres)"]
    S --> C
    B --> D["5. Personalization Layer\n(Mean-Centered SVD + Rocchio Music Taste)"]
    C --> E["6. Two-Stage Retrieval → MMR\n(Score Attribution + Diversity + Novelty)"]
    D --> E
    E --> F["7. Live Media Cache & Delivery\n(iTunes 30s Previews + Posters + Iso Mood Arc + SQLite)"]
```

For full mathematical formulations and component design, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 4. Tech Stack & Engineering Rationale

| Component | Technology | Rationale |
| :--- | :--- | :--- |
| **Backend & Serving** | **FastAPI + Uvicorn + httpx** | Async low-latency API, auto-generated Swagger docs, concurrent media enrichment. |
| **Collaborative Filtering** | **scikit-learn (TruncatedSVD)** | Mean-centered latent factor matrix factorization with $O(k \cdot N)$ fold-in session projection. |
| **Music Active Learning** | **NumPy Rocchio Centroid** | Updates a 5D Spotify audio-genre taste vector from likes/dislikes in real time. |
| **Semantic Search** | **scikit-learn (TF-IDF + LSA)** | Captures thematic plot & vibe cues (*"rainy neon Tokyo"*, *"cozy Paris"*) in milliseconds on CPU. |
| **Affective NLP** | **Contrastive Lexicon + Prototypes (+ optional HF)** | Separates current emotional state from target mood; supports optional GoEmotions transformer. |
| **Persistence & Caching** | **SQLite (`data/auramatch.db`)** | Persists personas, ratings, mood history, watchlists, and live media cache locally. |
| **Live Media Previews** | **iTunes Search API (+ optional TMDB)** | Free zero-key 30-second `.m4a` audio previews & authentic theatrical posters with offline synth fallback. |
| **Frontend UI** | **HTML5 + Tailwind CSS + Chart.js + Web Speech API** | Glassmorphism dashboard, 2D Circumplex plane, voice input, audio player, and interactive charts. |
| **Testing & Benchmarks** | **pytest + Starlette TestClient** | 25 automated unit, integration, persistence, Mood Arc, and held-out benchmark tests. |

---

## 5. Repository Structure

```
day-13-mood-movie-music-recommender/
├── data/                               # Curated Datasets (96 movies, 96 tracks, 7,624 ratings)
│   ├── movies.csv                      # Film metadata, plots, genres, affective coordinates & tags
│   ├── ratings.csv                     # 200-user rating matrix across 6 latent taste clusters
│   └── spotify_tracks.csv              # Tracks with continuous Spotify audio features & tags
├── docs/                               # Technical Documentation
│   ├── ARCHITECTURE.md                 # System design & mathematical formulations
│   ├── SETUP.md                        # Local & Docker setup guide
│   ├── API.md                          # Complete REST API reference
│   └── EVALUATION.md                   # Held-out benchmark methodology & interview Q&A
├── screenshots/                        # Genuine v2.0 Application Screenshots
│   ├── dashboard.png                   # Main dashboard, personas, voice input & 2D plane
│   ├── recommendations-grid.png        # Dual cards with score attribution & real posters
│   ├── mood-journey-arc.png            # Iso-Principle 5-stage progressive arc & paired film
│   └── metrics-evaluation.png          # 4-model held-out benchmark & MMR curve
├── src/                                # Application Source Code
│   ├── main.py                         # FastAPI routes & engine orchestration
│   ├── data_loader.py                  # 96-movie / 96-track / 200-user dataset generator
│   ├── database.py                     # SQLite persistence (profiles, ratings, history, watchlist, cache)
│   ├── mood_analyzer.py                # Hybrid Affective NLP (contrastive + prototypes + optional HF)
│   ├── semantic_engine.py              # TF-IDF + LSA semantic plot & vibe embeddings
│   ├── collaborative_model.py          # Mean-centered TruncatedSVD + Rocchio Music Taste model
│   ├── content_filter.py               # Affective + genre + semantic content scoring
│   ├── hybrid_reranker.py              # Two-stage Retrieval → MMR + additive score attribution
│   ├── mood_arc.py                     # Iso-Principle 5-stage soundtrack arc & M3U exporter
│   ├── media_enrichment.py             # SQLite-cached iTunes 30s preview & TMDB/iTunes poster fetcher
│   ├── explainer.py                    # Context-aware one-line recommendation rationales
│   ├── evaluator.py                    # Genuine 80/20 held-out 4-model benchmark & MMR curve
│   └── static/index.html               # Interactive v2.0 web dashboard
├── tests/                              # Automated Test & Benchmark Suites
│   ├── test_mood_analyzer.py           # Affective NLP & negation tests
│   ├── test_recommender.py             # SVD, content, MMR & evaluator tests
│   ├── test_api.py                     # FastAPI integration tests
│   ├── test_v2_features.py             # v2.0 semantic, SQLite, Rocchio, Mood Arc & held-out tests
│   └── e2e_test_runner.py              # End-to-end multi-scenario validation runner
├── .env.example                        # Safe configuration template
├── .gitignore                          # Clean exclusions (caches, venvs, local SQLite DB, secrets)
├── Dockerfile                          # Production container image
├── docker-compose.yml                  # One-command container orchestration
├── LICENSE                             # MIT License
├── requirements.txt                    # Python dependencies
└── README.md                           # Main repository documentation
```

---

## 6. How to Run in 3 Commands

### Option A: Local Run (Fastest)

```bash
# 1. Clone repository & navigate to directory
git clone https://github.com/Anjelo-Sherin/day-13-mood-movie-music-recommender.git
cd day-13-mood-movie-music-recommender

# 2. Create virtual environment & install dependencies
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Launch application server
uvicorn src.main:app --host 0.0.0.0 --port 8013 --reload
```
Open **`http://localhost:8013`** in your browser (Swagger API docs at `http://localhost:8013/docs`).

### Option B: Docker Run

```bash
docker compose up --build
```

### Running Tests

```bash
# All 25 unit, integration & v2.0 feature tests
ENABLE_LIVE_MEDIA=false pytest tests/ -v

# Multi-scenario end-to-end benchmark
ENABLE_LIVE_MEDIA=false PYTHONPATH=. python3 tests/e2e_test_runner.py
```

---

## 7. Genuine 80/20 Held-Out Evaluation & Benchmark Results

To avoid circular self-evaluation, AuraMatch splits each user's ratings **80% train / 20% held-out test**, fits SVD strictly on the training fold, and compares four strategies side-by-side:

| Model Strategy | Held-Out RMSE ↓ | NDCG@5 ↑ | MAP@5 ↑ | Precision@5 ↑ | Diversity (ILD) ↑ | Catalog Coverage ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Popularity Baseline** | 0.754 | 0.810 | 0.690 | 0.535 | 0.760 | 71.9% |
| **Content-Only** | 0.652 | 0.885 | 0.833 | 0.580 | 0.759 | 82.3% |
| **SVD-Only** | 0.631 | **0.887** | 0.799 | **0.615** | 0.754 | 83.3% |
| **Hybrid + MMR (AuraMatch v2.0)** | **0.597** | 0.856 | 0.801 | 0.545 | **0.812** | **84.4%** |

Across canonical mood scenarios, AuraMatch v2.0 achieves **0.946 Mean NDCG@5**, **1.000 MAP@5**, **0.809 Intra-List Diversity**, and **~20 ms** offline scoring latency.

For full evaluation methodology and recruiter talking points, see [docs/EVALUATION.md](docs/EVALUATION.md).

---

## 8. Security & Privacy

- **Zero Mandatory Secrets:** Runs 100% offline with bundled datasets and uses the free, zero-key iTunes Search API when online. Optional `TMDB_API_KEY` or Hugging Face settings live in `.env` (gitignored).
- **Local-First Persistence:** User profiles, ratings, watchlists, and mood history are stored exclusively in local SQLite (`data/auramatch.db`, gitignored) — never uploaded to third-party servers.

---

## 9. License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.
