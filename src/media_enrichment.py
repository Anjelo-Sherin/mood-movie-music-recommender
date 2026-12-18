"""Live Media Enrichment Service (iTunes Search API & Optional TMDB API) with SQLite Caching.

Enriches recommended music tracks with real 30-second `.m4a` audio previews and crisp album
artwork using Apple's free, zero-key iTunes Search API. Enriches movies with genuine movie
posters via TMDB API (if `TMDB_API_KEY` is configured) or iTunes Movie Search fallback.
All lookups are cached in SQLite and fail gracefully offline in milliseconds.
"""
import os
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, List, Optional
import httpx

from src.database import AuraDatabase


class MediaEnricher:
    """Fetches and caches real posters and playable 30-second audio previews."""

    def __init__(self, db: AuraDatabase, enabled: Optional[bool] = None, timeout_s: float = 2.5):
        self.db = db
        self.tmdb_api_key = os.getenv("TMDB_API_KEY", "").strip()
        self.timeout_s = timeout_s
        self.enabled = (
            enabled
            if enabled is not None
            else (os.getenv("ENABLE_LIVE_MEDIA", "true").lower() == "true")
        )

    def enrich_track(self, track: Dict[str, Any]) -> Dict[str, Any]:
        """Attaches real album art & 30s audio preview URL from cache or free iTunes Search API."""
        tid = str(track["track_id"])
        cache_key = f"track:{tid}"
        cached = self.db.get_media_cache(cache_key)
        if cached:
            if cached.get("image_url"):
                track["cover_art"] = cached["image_url"]
            if cached.get("preview_url"):
                track["preview_url"] = cached["preview_url"]
            if cached.get("external_url"):
                track["external_url"] = cached["external_url"]
            track["media_source"] = cached.get("source", "cache")
            return track

        if not self.enabled:
            track["media_source"] = "local"
            return track

        query = f"{track['track_name']} {track['artists'].split(',')[0]}"
        url = f"https://itunes.apple.com/search?term={urllib.parse.quote(query)}&media=music&entity=song&limit=1"
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.get(url)
                if resp.status_code == 200:
                    results = resp.json().get("results", [])
                    if results:
                        item = results[0]
                        art = item.get("artworkUrl100", "").replace("100x100bb", "500x500bb")
                        preview = item.get("previewUrl")
                        ext_url = item.get("trackViewUrl")
                        self.db.set_media_cache(cache_key, art or None, preview, ext_url, "itunes")
                        if art:
                            track["cover_art"] = art
                        if preview:
                            track["preview_url"] = preview
                        if ext_url:
                            track["external_url"] = ext_url
                        track["media_source"] = "itunes"
                        return track
        except Exception:
            pass

        track["media_source"] = "local"
        return track

    def enrich_movie(self, movie: Dict[str, Any]) -> Dict[str, Any]:
        """Attaches authentic movie poster from cache, TMDB API (if key set), or iTunes Movie API."""
        mid = int(movie["movie_id"])
        cache_key = f"movie:{mid}"
        cached = self.db.get_media_cache(cache_key)
        if cached:
            if cached.get("image_url"):
                movie["poster_url"] = cached["image_url"]
            if cached.get("external_url"):
                movie["external_url"] = cached["external_url"]
            movie["media_source"] = cached.get("source", "cache")
            return movie

        if not self.enabled:
            movie["media_source"] = "local"
            return movie

        # 1. TMDB API if user configured TMDB_API_KEY
        if self.tmdb_api_key:
            q = urllib.parse.quote(movie["title"])
            year = movie.get("release_year", "")
            tmdb_url = f"https://api.themoviedb.org/3/search/movie?api_key={self.tmdb_api_key}&query={q}&year={year}"
            try:
                with httpx.Client(timeout=self.timeout_s) as client:
                    resp = client.get(tmdb_url)
                    if resp.status_code == 200:
                        results = resp.json().get("results", [])
                        if results and results[0].get("poster_path"):
                            poster = f"https://image.tmdb.org/t/p/w500{results[0]['poster_path']}"
                            ext = f"https://www.themoviedb.org/movie/{results[0]['id']}"
                            self.db.set_media_cache(cache_key, poster, None, ext, "tmdb")
                            movie["poster_url"] = poster
                            movie["external_url"] = ext
                            movie["media_source"] = "tmdb"
                            return movie
            except Exception:
                pass

        # 2. Free zero-key iTunes Movie Search fallback for authentic theatrical posters
        q = urllib.parse.quote(f"{movie['title']} {movie.get('release_year', '')}")
        itunes_url = f"https://itunes.apple.com/search?term={q}&media=movie&entity=movie&limit=1"
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.get(itunes_url)
                if resp.status_code == 200:
                    results = resp.json().get("results", [])
                    if results:
                        item = results[0]
                        art = item.get("artworkUrl100", "").replace("100x100bb", "600x600bb")
                        preview = item.get("previewUrl")
                        ext = item.get("trackViewUrl")
                        self.db.set_media_cache(cache_key, art or None, preview, ext, "itunes")
                        if art:
                            movie["poster_url"] = art
                        if ext:
                            movie["external_url"] = ext
                        movie["media_source"] = "itunes"
                        return movie
        except Exception:
            pass

        movie["media_source"] = "local"
        return movie

    def enrich_batch(self, movies: List[Dict[str, Any]], tracks: List[Dict[str, Any]]) -> None:
        """Concurrently enriches top-K movies and tracks so total overhead stays minimal."""
        if not self.enabled:
            for m in movies:
                self.enrich_movie(m)
            for t in tracks:
                self.enrich_track(t)
            return

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(self.enrich_movie, m) for m in movies]
            futures += [pool.submit(self.enrich_track, t) for t in tracks]
            for f in futures:
                try:
                    f.result(timeout=self.timeout_s + 0.5)
                except Exception:
                    pass
