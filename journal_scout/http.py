"""Small polite HTTP layer: disk cache, retries, per-host pacing.

Caching matters for DSPy optimisation: an optimizer re-runs the program
hundreds of times, and the retrieval calls should be free and deterministic
after the first pass.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from urllib.parse import urlencode, urlparse

import httpx

CACHE_PATH = Path(os.environ.get("JSCOUT_CACHE", Path.home() / ".cache" / "journal_scout" / "http.sqlite"))
CACHE_TTL = float(os.environ.get("JSCOUT_CACHE_TTL_DAYS", "30")) * 86400
MAILTO = os.environ.get("JSCOUT_MAILTO", "")  # polite pool for OpenAlex / Crossref

_lock = threading.Lock()
_last_hit: dict[str, float] = {}
MIN_INTERVAL = {"api.crossref.org": 0.2, "api.openalex.org": 0.12, "doaj.org": 0.5}


class Http:
    def __init__(self, transport: httpx.BaseTransport | None = None, cache: bool = True):
        headers = {"User-Agent": f"journal-scout/0.1 (mailto:{MAILTO})" if MAILTO else "journal-scout/0.1"}
        self.client = httpx.Client(timeout=30, headers=headers, transport=transport, follow_redirects=True)
        self.cache_on = cache
        if cache:
            CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(CACHE_PATH, check_same_thread=False)
            self.db.execute("create table if not exists c (k text primary key, t real, v text)")

    def get_text(self, url: str, params: dict | None = None) -> str:
        """GET a web page (cached like get_json). Raises for HTTP errors."""
        key = hashlib.sha256(("TEXT " + url + "?" + urlencode(sorted((params or {}).items()))).encode()).hexdigest()
        if self.cache_on:
            row = self.db.execute("select t, v from c where k=?", (key,)).fetchone()
            if row and time.time() - row[0] < CACHE_TTL:
                return json.loads(row[1])
        host = urlparse(url).hostname or ""
        with _lock:
            wait = max(MIN_INTERVAL.get(host, 1.0), 1.0) - (time.time() - _last_hit.get(host, 0))
            if wait > 0:
                time.sleep(wait)
            _last_hit[host] = time.time()
        r = self.client.get(url, params=params)
        r.raise_for_status()
        if self.cache_on:
            with _lock:
                self.db.execute("insert or replace into c values (?,?,?)", (key, time.time(), json.dumps(r.text)))
                self.db.commit()
        return r.text

    def get_json(self, url: str, params: dict | None = None, headers: dict | None = None,
                 secret_params: dict | None = None) -> dict:
        """GET and parse JSON. secret_params (API keys) are sent but kept out of the cache key."""
        params = {k: v for k, v in (params or {}).items() if v is not None}
        key = hashlib.sha256((url + "?" + urlencode(sorted(params.items()))).encode()).hexdigest()
        if self.cache_on:
            row = self.db.execute("select t, v from c where k=?", (key,)).fetchone()
            if row and time.time() - row[0] < CACHE_TTL:
                return json.loads(row[1])
        host = urlparse(url).hostname or ""
        all_params = {**params, **(secret_params or {})}
        for attempt in range(4):
            with _lock:
                wait = MIN_INTERVAL.get(host, 0.05) - (time.time() - _last_hit.get(host, 0))
                if wait > 0:
                    time.sleep(wait)
                _last_hit[host] = time.time()
            try:
                r = self.client.get(url, params=all_params, headers=headers)
            except httpx.TransportError:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
                continue
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(float(r.headers.get("Retry-After", 2 ** attempt)))
                continue
            r.raise_for_status()
            data = r.json()
            if self.cache_on:
                with _lock:
                    self.db.execute("insert or replace into c values (?,?,?)", (key, time.time(), json.dumps(data)))
                    self.db.commit()
            return data
        raise RuntimeError(f"unreachable: {url}")
