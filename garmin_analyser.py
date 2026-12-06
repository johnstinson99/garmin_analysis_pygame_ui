#!/usr/bin/env python3
"""
Garmin Performance Analyser
===========================

Pulls your activities from the official Garmin Connect Personal API using
your own API key, caches them locally, and builds a report comparing your
latest performance with your historical performance.

Commands
--------
  python garmin_analyser.py check     # test your key and show one activity
  python garmin_analyser.py sync      # download new activities to the cache
  python garmin_analyser.py report    # analyse the cache, write report.html
  python garmin_analyser.py run       # sync + report (default)

Your key is read from the GARMIN_API_KEY environment variable or a .env file
next to this script (see .env.example). Create the key in Garmin Connect at
https://connect.garmin.com/app/settings/personalApiToken
"""
from __future__ import annotations

import argparse
import base64
import html as htmlmod
import re
import io
import json
import os
import sys
import time
import webbrowser
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
TOKEN_FILE = DATA_DIR / "token.json"
CACHE_FILE = DATA_DIR / "activities.json"
DEFAULT_REPORT = HERE / "report.html"
DEFAULT_COMPARE = HERE / "compare.html"

# --------------------------------------------------------------------------- #
# People: your own data lives in data/, everyone else's in data/people/<name>/
# --------------------------------------------------------------------------- #
DEFAULT_PERSON = "me"
PERSON = DEFAULT_PERSON
PERSON_COLOURS = ["#2563eb", "#f97316", "#16a34a", "#db2777", "#7c3aed", "#0891b2", "#ca8a04", "#475569"]

# One colour per sport, used by the comparison report and the viewer
SPORT_COLOURS = {
    "Run": "#2563eb", "TrailRun": "#1d4ed8", "TreadmillRun": "#60a5fa", "TrackRun": "#3b82f6",
    "Ride": "#ea580c", "IndoorRide": "#fb923c", "GravelRide": "#c2410c", "MountainBike": "#9a3412",
    "EBikeRide": "#fdba74", "Swim": "#0891b2", "OpenWaterSwim": "#0e7490",
    "Walk": "#16a34a", "Hike": "#65a30d", "HIIT": "#db2777", "Cardio": "#e11d48", "Strength": "#7c3aed",
    "Yoga": "#c084fc", "Pilates": "#a855f7", "Row": "#0d9488", "Elliptical": "#ca8a04",
}
FALLBACK_SPORT_COLOURS = ["#dc2626", "#ca8a04", "#4f46e5", "#059669", "#be185d", "#475569"]


def sport_colour_map(sports) -> dict[str, str]:
    spare = iter(FALLBACK_SPORT_COLOURS * 4)
    return {s: SPORT_COLOURS.get(s) or ("#94a3b8" if s == "Other" else next(spare)) for s in sports}


def slug(name: str | None) -> str:
    s = re.sub(r"[^a-z0-9_-]+", "_", (name or "").strip().lower()).strip("_")
    return s or DEFAULT_PERSON


def person_dir(name: str | None) -> Path:
    s = slug(name)
    return HERE / "data" if s == DEFAULT_PERSON else HERE / "data" / "people" / s


def display_name(name: str | None) -> str:
    s = slug(name)
    if s == DEFAULT_PERSON:
        return os.getenv("GARMIN_NAME") or "Me"
    return os.getenv(f"GARMIN_NAME_{s.upper().replace('-', '_')}") or s.replace("_", " ").title()


def keyed_people() -> list[str]:
    """Everyone with a key in .env: GARMIN_API_KEY (you) and GARMIN_API_KEY_<NAME> (others)."""
    out = [DEFAULT_PERSON] if os.getenv("GARMIN_API_KEY") else []
    for var in sorted(os.environ):
        if var.upper().startswith("GARMIN_API_KEY_") and os.environ[var].strip():
            name = slug(var[len("GARMIN_API_KEY_"):])
            if name not in out:
                out.append(name)
    return out


def api_key_var(name: str | None = None) -> str:
    s = slug(name if name is not None else PERSON)
    return "GARMIN_API_KEY" if s == DEFAULT_PERSON else f"GARMIN_API_KEY_{s.upper().replace('-', '_')}"


def set_person(name: str | None) -> None:
    """Point every data file at one person's folder."""
    global PERSON, DATA_DIR, TOKEN_FILE, CACHE_FILE
    PERSON = slug(name)
    DATA_DIR = person_dir(PERSON)
    TOKEN_FILE = DATA_DIR / "token.json"
    CACHE_FILE = DATA_DIR / "activities.json"


def list_people() -> list[tuple[str, str, Path]]:
    """(slug, display name, activities file) for everyone with downloaded data."""
    out = []
    own = HERE / "data" / "activities.json"
    if own.exists():
        out.append((DEFAULT_PERSON, display_name(DEFAULT_PERSON), own))
    people_root = HERE / "data" / "people"
    if people_root.exists():
        for d in sorted(people_root.iterdir()):
            if (d / "activities.json").exists():
                out.append((d.name, display_name(d.name), d / "activities.json"))
    return out

DEFAULT_BASE_URL = "https://personal.connectapi.garmin.com"


def base_url() -> str:
    return os.getenv("GARMIN_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
TOKEN_PATH = "/personalapitoken-service/personal-api/personal-api-key/token"
ACTIVITIES_PATH = "/activitylist-service/activities/search/activities"
PAGE_SIZE = 100

# Sports where pace (min/km) is more meaningful than speed (km/h)
PACE_SPORTS = {"Run", "TrailRun", "TreadmillRun", "TrackRun", "Walk", "Hike", "Swim", "OpenWaterSwim"}

# Sports where Garmin's VO2 max estimate is meaningful (it is attached to every activity)
VO2_SPORTS = {"Run", "TrailRun", "TreadmillRun", "TrackRun", "Ride", "GravelRide",
              "MountainBike", "IndoorRide"}

# Garmin activityType.typeKey -> friendly sport name (anything else is title-cased)
SPORT_NAMES = {
    "running": "Run", "street_running": "Run", "trail_running": "TrailRun",
    "treadmill_running": "TreadmillRun", "track_running": "TrackRun",
    "indoor_running": "TreadmillRun", "virtual_run": "TreadmillRun",
    "cycling": "Ride", "road_biking": "Ride", "gravel_cycling": "GravelRide",
    "mountain_biking": "MountainBike", "indoor_cycling": "IndoorRide",
    "virtual_ride": "IndoorRide", "e_bike_fitness": "EBikeRide",
    "lap_swimming": "Swim", "open_water_swimming": "OpenWaterSwim",
    "walking": "Walk", "casual_walking": "Walk", "speed_walking": "Walk",
    "hiking": "Hike", "strength_training": "Strength", "yoga": "Yoga",
    "hiit": "HIIT", "indoor_cardio": "Cardio", "pilates": "Pilates",
    "indoor_rowing": "Row", "rowing": "Row", "elliptical": "Elliptical",
}


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def load_dotenv(path: Path = HERE / ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines) so no extra dependency is needed."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _jwt_expiry(token: str) -> int:
    """Read the `exp` claim from a JWT without verifying it (0 if unreadable)."""
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        return int(json.loads(base64.urlsafe_b64decode(payload)).get("exp", 0))
    except Exception:
        return 0


DEBUG = os.getenv("GARMIN_DEBUG", "").lower() in ("1", "true", "yes")


def _mask(value: str | None) -> str:
    if not value:
        return "<none>"
    return f"{value[:6]}…{value[-4:]} ({len(value)} chars)" if len(value) > 12 else "****"


def debug_log(resp: requests.Response, secret: str | None = None) -> None:
    """Print request/response details with keys and tokens masked (only with --debug)."""
    if not DEBUG:
        return
    req = resp.request
    url = req.url
    print(f"\n[debug] {req.method} {url}")
    for k, v in req.headers.items():
        if k.lower() == "authorization":
            scheme, _, cred = v.partition(" ")
            v = f"{scheme} {_mask(cred)}"
        print(f"[debug]   > {k}: {v}")
    ms = resp.elapsed.total_seconds() * 1000
    print(f"[debug] <- {resp.status_code} {resp.reason} in {ms:.0f} ms")
    for k in ("Content-Type", "Content-Length", "Retry-After", "X-RateLimit-Limit",
              "X-RateLimit-Remaining", "Date"):
        if k in resp.headers:
            print(f"[debug]   < {k}: {resp.headers[k]}")
    body = resp.text or ""
    if secret and secret in body:
        body = body.replace(secret, _mask(secret))
    if resp.status_code == 200 and req.url.endswith("/token"):
        body = _mask(body.strip())  # never print the token itself
    more = f" … (+{len(body) - 600} chars)" if len(body) > 600 else ""
    print(f"[debug]   < body: {body[:600]}{more}")


def _send(method, url, **kwargs) -> requests.Response:
    """Make an HTTP call, turning network failures into a readable message."""
    try:
        return method(url, **kwargs)
    except requests.exceptions.SSLError as e:
        reason = f"SSL/certificate problem: {e}"
    except requests.exceptions.ProxyError as e:
        reason = f"proxy problem (check HTTPS_PROXY / company network): {e}"
    except requests.exceptions.ConnectTimeout:
        reason = "connection timed out"
    except requests.exceptions.ReadTimeout:
        reason = "Garmin took too long to respond"
    except requests.exceptions.ConnectionError as e:
        reason = f"couldn't connect (no internet, DNS, firewall or VPN?): {e}"
    host = urlparse(url).netloc
    msg = f"Network error talking to {host}: {reason}"
    if not DEBUG:
        msg = msg.split(": ", 1)[0] + ": " + reason.split(":")[0] + ".\nRe-run with --debug for details."
    sys.exit(msg)


def explain_error(resp: requests.Response) -> str:
    """Turn a Garmin error response into a readable message."""
    try:
        data = resp.json()
    except ValueError:
        data = {}
    parts = [f"HTTP {resp.status_code} {resp.reason}"]
    if isinstance(data, dict):
        if data.get("error"):
            parts.append(str(data["error"]))
        if data.get("message") or data.get("clientMessage"):
            parts.append(str(data.get("message") or data.get("clientMessage")))
        if data.get("errorId"):
            parts.append(f"Garmin error ID: {data['errorId']}")
    if len(parts) == 1:
        parts.append((resp.text or "")[:300])
    hints = {
        400: "Garmin didn't accept the request parameters.",
        401: "The key or token was rejected - check GARMIN_API_KEY or create a new key.",
        403: "Your key isn't allowed to access this endpoint.",
        404: "Endpoint not found - the API path may have changed.",
        406: "Garmin can't return the response format that was asked for (Accept header).",
        429: "Rate limited - wait a few minutes and try again.",
    }
    if resp.status_code in hints:
        parts.append("Hint: " + hints[resp.status_code])
    parts.append("Re-run with --debug for full request/response details.")
    return "\n  ".join(parts)


# --------------------------------------------------------------------------- #
# Garmin Personal API client
# --------------------------------------------------------------------------- #
class GarminClient:
    """Exchanges your Personal API key for a 24-hour bearer token and calls the API."""

    def __init__(self, api_key: str | None):
        if not api_key:
            who = "" if PERSON == DEFAULT_PERSON else f" for {display_name(PERSON)}"
            sys.exit(f"No Garmin API key{who}. Create one at "
                     "https://connect.garmin.com/app/settings/personalApiToken\n"
                     f"and put it in .env as {api_key_var()}=...")
        self.api_key = api_key.strip()
        self.session = requests.Session()
        self.token, self.expires_at = self._load_cached_token()

    # -- tokens ------------------------------------------------------------- #
    def _key_fingerprint(self) -> str:
        return f"{self.api_key[:4]}…{self.api_key[-4:]}"

    def _load_cached_token(self) -> tuple[str | None, int]:
        if TOKEN_FILE.exists():
            try:
                saved = json.loads(TOKEN_FILE.read_text())
                if saved.get("key") == self._key_fingerprint():
                    return saved.get("access_token"), int(saved.get("expires_at", 0))
            except (ValueError, OSError):
                pass
        return None, 0

    def _obtain_token(self) -> None:
        # The token endpoint returns plain text, so don't ask for JSON (that gives a 406).
        resp = None
        for accept in ("*/*", "text/plain", "application/json"):
            resp = _send(requests.post,
                base_url() + TOKEN_PATH,
                headers={"Authorization": f"ApiKey {self.api_key}", "Accept": accept},
                timeout=30,
            )
            debug_log(resp, secret=self.api_key)
            if resp.status_code != 406:
                break
        if resp.status_code in (401, 403):
            sys.exit(f"Garmin rejected your API key ({resp.status_code}). It may be mistyped, "
                     "expired or revoked - create a new one at\n"
                     "https://connect.garmin.com/app/settings/personalApiToken")
        if resp.status_code != 200:
            sys.exit("Token request failed:\n  " + explain_error(resp))
        # The token comes back as plain text; handle a JSON body too, just in case.
        body = resp.text.strip()
        token = body.strip('"')
        if body.startswith("{"):
            data = resp.json()
            token = data.get("access_token") or data.get("accessToken") or data.get("token") or ""
        if not token:
            sys.exit(f"Couldn't read a token from Garmin's response: {body[:300]}")
        self.token = token
        self.expires_at = _jwt_expiry(token) or int(time.time()) + 23 * 3600
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        TOKEN_FILE.write_text(json.dumps({
            "key": self._key_fingerprint(),
            "access_token": self.token,
            "expires_at": self.expires_at,
        }, indent=2))
        try:
            TOKEN_FILE.chmod(0o600)
        except OSError:
            pass

    def _bearer(self) -> str:
        if not self.token or self.expires_at - time.time() < 600:
            self._obtain_token()
        return self.token

    # -- requests ----------------------------------------------------------- #
    def get(self, path: str, params: dict | None = None, _attempt: int = 0):
        resp = _send(self.session.get,
            base_url() + path,
            params=params,
            headers={"Authorization": f"Bearer {self._bearer()}", "Accept": "application/json"},
            timeout=60,
        )
        debug_log(resp, secret=self.token)
        if resp.status_code == 406 and _attempt == 0:
            # retry without a JSON-only Accept header
            resp = _send(self.session.get, base_url() + path, params=params, timeout=60,
                                    headers={"Authorization": f"Bearer {self._bearer()}", "Accept": "*/*"})
            debug_log(resp, secret=self.token)
        if resp.status_code == 401 and _attempt == 0:
            self.token = None  # token revoked/expired early - get a fresh one once
            return self.get(path, params, _attempt + 1)
        if resp.status_code in (429, 500, 502, 503, 504) and _attempt < 5:
            wait = int(resp.headers.get("Retry-After", 0) or 0) or min(60, 5 * 2 ** _attempt)
            print(f"  Garmin returned {resp.status_code} - retrying in {wait}s...")
            time.sleep(wait)
            return self.get(path, params, _attempt + 1)
        if resp.status_code >= 400:
            sys.exit(f"Garmin API error on {path}:\n  " + explain_error(resp))
        if not resp.content:
            return None
        try:
            return resp.json()
        except ValueError:
            sys.exit(f"Garmin returned non-JSON data from {path} "
                     f"(Content-Type: {resp.headers.get('Content-Type')}): {resp.text[:300]}")

    def activities(self, start_date: str | None = None):
        """Yield activity summaries (newest first), optionally only from `start_date` (YYYY-MM-DD)."""
        start = 0
        while True:
            params = {"start": start, "limit": PAGE_SIZE}
            if start_date:
                params["startDate"] = start_date
                params["endDate"] = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
            batch = self.get(ACTIVITIES_PATH, params)
            if isinstance(batch, dict):  # tolerate a wrapped list
                batch = batch.get("activityList") or batch.get("activities") or []
            if not batch:
                break
            yield from batch
            print(f"  fetched {start + len(batch)} activities")
            start += len(batch)


# --------------------------------------------------------------------------- #
# Commands: check / sync
# --------------------------------------------------------------------------- #
def cmd_check(_args) -> None:
    client = GarminClient(os.getenv(api_key_var()))
    client._obtain_token()
    hours = (client.expires_at - time.time()) / 3600
    print(f"API key OK - got an access token valid for about {hours:.0f} hours.")
    latest = client.get(ACTIVITIES_PATH, {"start": 0, "limit": 1}) or []
    if isinstance(latest, dict):
        latest = latest.get("activityList") or latest.get("activities") or []
    if not latest:
        print("The API works, but no activities were returned for your account.")
        return
    a = normalise(latest[0])
    print(f"\nLatest activity: {a['name']} ({a['sport']}) on {a['start_date_local']}")
    print(f"  {a['distance'] / 1000:.2f} km in {a['moving_time'] / 60:.0f} min, "
          f"avg HR {round(a['average_heartrate']) if a['average_heartrate'] else '–'}")
    print("\nFields Garmin returned:", ", ".join(sorted(latest[0].keys())))


def load_cache() -> list[dict]:
    if CACHE_FILE.exists():
        return json.loads(CACHE_FILE.read_text())
    return []


def cmd_sync(args) -> None:
    client = GarminClient(os.getenv(api_key_var()))
    if PERSON != DEFAULT_PERSON:
        print(f"Person: {display_name(PERSON)}")
    cached = [] if args.full else load_cache()
    by_id = {a["activityId"]: a for a in cached}
    start_date = None
    if cached:
        latest = max(normalise(a)["start_date_local"] for a in cached)
        # small overlap so edits to recent activities are picked up
        start_date = (pd.Timestamp(latest) - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
        print(f"Syncing activities since {start_date} ({len(cached)} cached)...")
    else:
        print("Downloading full activity history (first run can take a minute)...")
    new = 0
    for act in client.activities(start_date=start_date):
        if act["activityId"] not in by_id:
            new += 1
        by_id[act["activityId"]] = act
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    acts = sorted(by_id.values(), key=lambda a: normalise(a)["start_date_local"])
    CACHE_FILE.write_text(json.dumps(acts))
    print(f"Done: {new} new, {len(acts)} activities cached in {CACHE_FILE.relative_to(HERE)}")


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def _first(a: dict, *keys):
    for k in keys:
        v = a.get(k)
        if v is not None:
            return v
    return None


def normalise(a: dict) -> dict:
    """Map a Garmin activity summary onto the field names the analysis uses."""
    atype = a.get("activityType") or {}
    type_key = atype.get("typeKey") if isinstance(atype, dict) else str(atype)
    type_key = (type_key or "other").lower()
    sport = SPORT_NAMES.get(type_key, type_key.replace("_", " ").title().replace(" ", ""))
    distance = _first(a, "distance") or 0.0                       # metres
    moving = _first(a, "movingDuration", "duration", "elapsedDuration") or 0.0  # seconds
    speed = _first(a, "averageSpeed")                              # m/s
    if not speed and distance and moving:
        speed = distance / moving
    return {
        "id": a.get("activityId"),
        "name": a.get("activityName") or sport,
        "sport": sport,
        "start_date_local": _first(a, "startTimeLocal", "startTimeGMT") or "1970-01-01 00:00:00",
        "distance": float(distance),
        "moving_time": float(moving),
        "average_speed": float(speed or 0),
        "total_elevation_gain": _first(a, "elevationGain"),
        "average_heartrate": _first(a, "averageHR", "averageHeartRate"),
        "max_heartrate": _first(a, "maxHR", "maxHeartRate"),
        "weighted_average_watts": _first(a, "normPower", "normalizedPower", "avgPower", "averagePower"),
        "training_load": _first(a, "activityTrainingLoad", "trainingLoad"),
        "aerobic_te": _first(a, "aerobicTrainingEffect"),
        "vo2max": _first(a, "vO2MaxValue", "vo2MaxValue"),
        "calories": _first(a, "calories"),
    }


def to_frame(acts: list[dict]) -> pd.DataFrame:
    if not acts:
        sys.exit("No activities cached. Run `python garmin_analyser.py sync` first.")
    df = pd.DataFrame([normalise(a) for a in acts])
    num = ["distance", "moving_time", "average_speed", "total_elevation_gain", "average_heartrate",
           "max_heartrate", "weighted_average_watts", "training_load", "aerobic_te", "vo2max"]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    df["total_elevation_gain"] = df["total_elevation_gain"].fillna(0)
    df["date"] = pd.to_datetime(df["start_date_local"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["km"] = df["distance"] / 1000
    df["hours"] = df["moving_time"] / 3600
    df["kmh"] = (df["average_speed"] * 3.6).where(df["average_speed"] > 0)
    df["pace"] = np.where(df["average_speed"] > 0, 1000 / df["average_speed"].where(df["average_speed"] > 0) / 60, np.nan)
    df["elev_per_km"] = df["total_elevation_gain"] / df["km"].replace(0, np.nan)
    # Efficiency: metres per heartbeat (higher = fitter at the same effort)
    df["m_per_beat"] = (df["average_speed"] * 60 / df["average_heartrate"]).where(df["average_speed"] > 0)
    # Training load: Garmin's own activity training load if present, else time-based estimate
    df["load"] = df["training_load"].fillna(df["hours"] * 50)
    return df.sort_values("date").reset_index(drop=True)

def fmt_pace(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "–"
    m, s = divmod(round(p * 60), 60)
    return f"{m}:{s:02d}/km"


def fmt_dur(h: float) -> str:
    if not np.isfinite(h):
        return "–"
    m = round(h * 60)
    return f"{m // 60}h{m % 60:02d}" if m >= 60 else f"{m}m"


def pct_rank(series: pd.Series, value: float, higher_is_better: bool = True) -> float | None:
    s = series.dropna()
    if not np.isfinite(value) or len(s) < 3:
        return None
    rank = (s < value).mean() if higher_is_better else (s > value).mean()
    return round(rank * 100)


def has_distance(sd: pd.DataFrame) -> bool:
    """True for distance sports (runs, rides...), False for gym/HIIT/yoga-type sessions."""
    return bool((sd["km"] > 0.1).mean() >= 0.5)


DISTANCE_COLS = {"km", "pace", "kmh", "m_per_beat", "total_elevation_gain"}


def latest_vs_history(sd: pd.DataFrame, is_pace: bool, sport: str = "") -> dict:
    """Compare the most recent activity with all-time and last-90-day history."""
    dist = has_distance(sd)
    latest = sd.iloc[-1]
    hist = sd.iloc[:-1]
    recent = hist[hist["date"] >= latest["date"] - pd.Timedelta(days=90)]
    metrics = [
        ("Distance", "km", True, lambda v: f"{v:.2f} km"),
        ("Moving time", "hours", True, fmt_dur),
        ("Pace" if is_pace else "Avg speed", "pace" if is_pace else "kmh",
         not is_pace, fmt_pace if is_pace else (lambda v: f"{v:.1f} km/h")),
        ("Avg heart rate", "average_heartrate", None, lambda v: f"{v:.0f} bpm"),
        ("Efficiency", "m_per_beat", True, lambda v: f"{v:.2f} m/beat"),
        ("Elevation", "total_elevation_gain", True, lambda v: f"{v:.0f} m"),
        ("Avg power", "weighted_average_watts", True, lambda v: f"{v:.0f} W"),
        ("Training load", "training_load", None, lambda v: f"{v:.0f}"),
        ("Aerobic TE", "aerobic_te", None, lambda v: f"{v:.1f}"),
        ("VO2 max", "vo2max", True, lambda v: f"{v:.0f}"),
    ]
    rows = []
    for label, col, hib, fmt in metrics:
        if (not dist and col in DISTANCE_COLS) or (col == "vo2max" and sport not in VO2_SPORTS):
            continue
        v = latest[col]
        if not np.isfinite(v if v is not None else np.nan):
            continue
        all_med = hist[col].median()
        rec_med = recent[col].median()
        pr = pct_rank(hist[col], v, hib) if hib is not None else None
        delta = None
        if np.isfinite(rec_med) and rec_med:
            delta = (v - rec_med) / rec_med * 100
        rows.append({
            "metric": label,
            "latest": fmt(v),
            "median_90d": fmt(rec_med) if np.isfinite(rec_med) else "–",
            "median_all": fmt(all_med) if np.isfinite(all_med) else "–",
            "delta_90d": delta,
            "better": None if (delta is None or hib is None) else (delta > 0) == hib,
            "percentile": pr,
        })
    return {"activity": latest, "rows": rows, "n_hist": len(hist), "n_recent": len(recent)}


def period_summary(sd: pd.DataFrame, start, end, is_pace: bool) -> dict:
    p = sd[(sd["date"] >= start) & (sd["date"] < end)]
    tot_km, tot_h = p["km"].sum(), p["hours"].sum()
    if not has_distance(sd):
        return {
            "Sessions": len(p),
            "Time": fmt_dur(tot_h) if tot_h else "–",
            "Avg HR": f"{p['average_heartrate'].mean():.0f} bpm" if p["average_heartrate"].notna().any() else "–",
            "Training load": f"{p['training_load'].sum():.0f}" if p["training_load"].notna().any() else "–",
            "_vol": tot_h,
        }
    # time-weighted average speed is more honest than averaging per-activity paces
    speed = tot_km / tot_h if tot_h else np.nan
    return {
        "Activities": len(p),
        "Distance": f"{tot_km:.1f} km",
        "Time": fmt_dur(tot_h) if tot_h else "–",
        "Elevation": f"{p['total_elevation_gain'].sum():.0f} m",
        "Avg pace" if is_pace else "Avg speed":
            fmt_pace(60 / speed) if is_pace and speed else (f"{speed:.1f} km/h" if speed == speed else "–"),
        "Avg HR": f"{p['average_heartrate'].mean():.0f} bpm" if p["average_heartrate"].notna().any() else "–",
        "Efficiency": f"{p['m_per_beat'].mean():.2f} m/beat" if p["m_per_beat"].notna().any() else "–",
        "_vol": tot_km,
    }


def form_comparison(sd: pd.DataFrame, now: pd.Timestamp, is_pace: bool) -> list[tuple[str, dict]]:
    d28 = pd.Timedelta(days=28)
    one_year = pd.DateOffset(years=1)
    return [
        ("Last 4 weeks", period_summary(sd, now - d28, now + pd.Timedelta(days=1), is_pace)),
        ("Previous 4 weeks", period_summary(sd, now - 2 * d28, now - d28, is_pace)),
        ("Same 4 weeks last year", period_summary(sd, now - d28 - one_year, now - one_year, is_pace)),
    ]


def training_load(df: pd.DataFrame, now: pd.Timestamp) -> dict:
    daily = df.set_index("date")["load"].resample("D").sum()
    daily = daily.reindex(pd.date_range(daily.index.min(), now.normalize()), fill_value=0)
    acute = daily.ewm(span=7).mean()   # "fatigue"
    chronic = daily.ewm(span=42).mean()  # "fitness"
    ratio = acute.iloc[-1] / chronic.iloc[-1] if chronic.iloc[-1] else np.nan
    if not np.isfinite(ratio):
        zone = "not enough data"
    elif ratio < 0.8:
        zone = "detraining / recovering"
    elif ratio <= 1.3:
        zone = "productive range"
    elif ratio <= 1.5:
        zone = "high - watch for fatigue"
    else:
        zone = "spike - elevated injury risk"
    return {"acute": acute, "chronic": chronic, "ratio": ratio, "zone": zone}


def records(sd: pd.DataFrame, is_pace: bool) -> list[tuple[str, str, str]]:
    out = []
    if sd.empty:
        return out
    if not has_distance(sd):
        r = sd.loc[sd["hours"].idxmax()]
        out.append(("Longest session", fmt_dur(r["hours"]), f"{r['name']} ({r['date']:%d %b %Y})"))
        if sd["training_load"].notna().any():
            r = sd.loc[sd["training_load"].idxmax()]
            out.append(("Highest training load", f"{r['training_load']:.0f}", f"{r['name']} ({r['date']:%d %b %Y})"))
        if sd["average_heartrate"].notna().any():
            r = sd.loc[sd["average_heartrate"].idxmax()]
            out.append(("Highest avg HR", f"{r['average_heartrate']:.0f} bpm", f"{r['name']} ({r['date']:%d %b %Y})"))
        return out
    r = sd.loc[sd["km"].idxmax()]
    out.append(("Longest", f"{r['km']:.2f} km", f"{r['name']} ({r['date']:%d %b %Y})"))
    r = sd.loc[sd["total_elevation_gain"].idxmax()]
    out.append(("Most climbing", f"{r['total_elevation_gain']:.0f} m", f"{r['name']} ({r['date']:%d %b %Y})"))
    thresholds = [5, 10, 21.1] if is_pace else [20, 50, 100]
    for t in thresholds:
        sub = sd[sd["km"] >= t]
        if sub.empty:
            continue
        r = sub.loc[sub["average_speed"].idxmax()]
        val = fmt_pace(r["pace"]) if is_pace else f"{r['kmh']:.1f} km/h"
        out.append((f"Fastest avg, ≥{t:g} km", val, f"{r['name']} ({r['date']:%d %b %Y})"))
    eff = sd.dropna(subset=["m_per_beat"])
    eff = eff[eff["km"] >= (3 if is_pace else 10)]
    if not eff.empty:
        r = eff.loc[eff["m_per_beat"].idxmax()]
        out.append(("Best efficiency", f"{r['m_per_beat']:.2f} m/beat", f"{r['name']} ({r['date']:%d %b %Y})"))
    return out


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
INK, MUTED, GRID = "#1f2933", "#7b8794", "#e4e7eb"
C1, C2, C3 = "#2563eb", "#f97316", "#94a3b8"
# legend sits above the plot, right-aligned, so it never covers data
LEG = dict(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3,
           borderaxespad=0.2, handlelength=1.6)


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold", pad=24)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def chart_weekly(sd: pd.DataFrame, weeks: int, col: str = "km", unit: str = "km",
                 what: str = "distance") -> str:
    w = sd.set_index("date")[col].resample("W-MON", label="left", closed="left").sum()
    w = w[w.index >= w.index.max() - pd.Timedelta(weeks=weeks - 1)]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.bar(w.index, w.values, width=5, color=C3)
    if len(w):
        ax.bar(w.index[-1:], w.values[-1:], width=5, color=C1)
    ax.plot(w.index, w.rolling(4, min_periods=1).mean(), color=C2, lw=2, label="4-week average")
    ax.set_ylabel(unit, color=MUTED)
    ax.legend(**LEG)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    _style(ax, f"Weekly {what} - last {weeks} weeks")
    return _png(fig)


def chart_trend(sd: pd.DataFrame, col: str, title: str, ylabel: str,
                invert: bool = False, pace_axis: bool = False) -> str | None:
    d = sd.dropna(subset=[col])
    d = d[d["km"] >= d["km"].quantile(0.1)]  # drop very short outliers
    if len(d) < 5:
        return None
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.scatter(d["date"], d[col], s=12, color=C3, alpha=0.7, label="each activity")
    roll = d.set_index("date")[col].rolling("90D", min_periods=3).median()
    ax.plot(roll.index, roll.values, color=C1, lw=2.2, label="90-day rolling median")
    last = d.iloc[-1]
    ax.scatter([last["date"]], [last[col]], s=60, color=C2, zorder=5, label="latest")
    lo, hi = d[col].quantile([0.02, 0.98])
    pad = (hi - lo) * 0.1 or 1
    ax.set_ylim(lo - pad, hi + pad)
    if invert:
        ax.invert_yaxis()
    if pace_axis:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: fmt_pace(v).replace("/km", "")))
    ax.set_ylabel(ylabel, color=MUTED)
    ax.legend(**LEG)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    _style(ax, title)
    return _png(fig)


def chart_load(tl: dict, days: int = 180) -> str:
    a, c = tl["acute"].iloc[-days:], tl["chronic"].iloc[-days:]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(c.index, c.values, color=C1, lw=2.2, label="Fitness (42-day)")
    ax.plot(a.index, a.values, color=C2, lw=1.6, label="Fatigue (7-day)")
    ax.fill_between(c.index, c.values * 0.8, c.values * 1.3, color=C1, alpha=0.07,
                    label="productive band (0.8–1.3×)")
    ax.legend(**LEG)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    _style(ax, "Training load - all sports")
    return _png(fig)


def chart_yearly(sd: pd.DataFrame, col: str = "km", unit: str = "km", what: str = "Distance") -> str | None:
    y = sd.groupby(sd["date"].dt.year)[col].sum()
    if len(y) < 2:
        return None
    # year-to-date comparison: same day-of-year cut-off for every year
    today = sd["date"].max()
    ytd = sd[sd["date"].dt.day_of_year <= today.day_of_year].groupby(sd["date"].dt.year)[col].sum()
    fig, ax = plt.subplots(figsize=(10, 3.2))
    x = np.arange(len(y))
    ax.bar(x - 0.2, y.values, 0.4, color=C3, label="Full year")
    ax.bar(x + 0.2, ytd.reindex(y.index).fillna(0).values, 0.4, color=C1,
           label=f"To {today:%d %b}")
    ax.set_xticks(x, [str(i) for i in y.index])
    ax.set_ylabel(unit, color=MUTED)
    ax.legend(**LEG)
    _style(ax, f"{what} by year")
    return _png(fig)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:#1f2933;
     max-width:1040px;margin:32px auto;padding:0 20px;line-height:1.45;background:#fff}
h1{font-size:26px;margin:0 0 4px} h2{font-size:20px;margin:40px 0 8px;border-bottom:2px solid #e4e7eb;padding-bottom:6px}
h3{font-size:15px;margin:22px 0 8px;color:#3e4c59}
.sub{color:#7b8794;margin:0 0 20px}
table{border-collapse:collapse;width:100%;font-size:14px;margin:6px 0 14px}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid #e4e7eb}
th{color:#7b8794;font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.03em}
td.num{font-variant-numeric:tabular-nums}
.up{color:#15803d;font-weight:600}.down{color:#b91c1c;font-weight:600}.neu{color:#7b8794}
.tiles{display:flex;gap:12px;flex-wrap:wrap;margin:10px 0}
.tile{flex:1;min-width:150px;border:1px solid #e4e7eb;border-radius:10px;padding:12px 14px}
.tile .k{font-size:12px;color:#7b8794;text-transform:uppercase;letter-spacing:.03em}
.tile .v{font-size:22px;font-weight:700;margin-top:2px}
img{max-width:100%;margin:6px 0 10px}
.note{font-size:12px;color:#7b8794}
"""


def _delta_cell(row) -> str:
    d = row["delta_90d"]
    if d is None:
        return '<td class="neu">–</td>'
    cls = "neu" if row["better"] is None else ("up" if row["better"] else "down")
    return f'<td class="{cls} num">{d:+.1f}%</td>'


def build_report(df: pd.DataFrame, args) -> str:
    now = df["date"].max()
    sports = df["sport"].value_counts()
    if args.sport:
        chosen = [s for s in args.sport if s in sports.index]
        if not chosen:
            sys.exit(f"No activities for {args.sport}. Available: {', '.join(sports.index)}")
    else:
        chosen = [s for s in sports.index if sports[s] >= 5][: args.top]

    tl = training_load(df, now)
    html = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Garmin performance report</title>"
            f"<style>{CSS}</style></head><body>",
            "<h1>Garmin performance report</h1>",
            f"<p class='sub'>{len(df)} activities from {df['date'].min():%d %b %Y} to {now:%d %b %Y} · "
            f"generated {datetime.now():%d %b %Y %H:%M}</p>"]

    # overall tiles
    last28 = df[df["date"] >= now - pd.Timedelta(days=28)]
    html.append("<div class='tiles'>")
    for k, v in [("Activities (28 d)", len(last28)),
                 ("Time (28 d)", fmt_dur(last28["hours"].sum())),
                 ("Distance (28 d)", f"{last28['km'].sum():.0f} km"),
                 ("Load ratio", f"{tl['ratio']:.2f}" if np.isfinite(tl["ratio"]) else "–")]:
        html.append(f"<div class='tile'><div class='k'>{k}</div><div class='v'>{v}</div></div>")
    html.append("</div>")
    html.append(f"<p>Training-load status: <b>{tl['zone']}</b> (7-day fatigue ÷ 42-day fitness).</p>")
    html.append(f"<img src='data:image/png;base64,{chart_load(tl)}'>")

    for sport in chosen:
        sd = df[df["sport"] == sport].reset_index(drop=True)
        is_pace = sport in PACE_SPORTS
        dist = has_distance(sd)
        html.append(f"<h2>{sport} <span class='sub'>· {len(sd)} activities</span></h2>")

        # Latest vs history
        lv = latest_vs_history(sd, is_pace, sport)
        a = lv["activity"]
        html.append(f"<h3>Latest: {a['name']} - {a['date']:%a %d %b %Y}</h3>")
        html.append("<table><tr><th>Metric</th><th>Latest</th><th>90-day median</th>"
                    "<th>vs 90 d</th><th>All-time median</th><th>Percentile (all-time)</th></tr>")
        for r in lv["rows"]:
            pct = f"{r['percentile']}th" if r["percentile"] is not None else "–"
            html.append(f"<tr><td>{r['metric']}</td><td class='num'><b>{r['latest']}</b></td>"
                        f"<td class='num'>{r['median_90d']}</td>{_delta_cell(r)}"
                        f"<td class='num'>{r['median_all']}</td><td class='num'>{pct}</td></tr>")
        html.append("</table><p class='note'>Green/red = better/worse than your 90-day median. "
                    "Percentile = share of past activities this one beats.</p>")

        # Recent form
        fc = form_comparison(sd, now, is_pace)
        keys = [k for k in fc[0][1] if not k.startswith("_")]
        html.append("<h3>Recent form</h3><table><tr><th></th>" +
                    "".join(f"<th>{k}</th>" for k in keys) + "</tr>")
        for label, s in fc:
            html.append(f"<tr><td><b>{label}</b></td>" +
                        "".join(f"<td class='num'>{s[k]}</td>" for k in keys) + "</tr>")
        html.append("</table>")
        cur, prev, ly = (s["_vol"] for _, s in fc)
        notes = []
        if prev:
            notes.append(f"volume {(cur - prev) / prev * 100:+.0f}% vs the previous 4 weeks")
        if ly:
            notes.append(f"{(cur - ly) / ly * 100:+.0f}% vs the same period last year")
        if notes:
            html.append(f"<p>{'Distance' if dist else 'Training time'}: {', '.join(notes)}.</p>")

        # Charts
        if not dist:
            for img in (chart_weekly(sd, args.weeks, "hours", "hours", "training time"),
                        chart_trend(sd, "average_heartrate", "Average heart rate", "bpm"),
                        chart_trend(sd, "training_load", "Training load per session", "load")
                        if sd["training_load"].notna().sum() >= 5 else None,
                        chart_yearly(sd, "hours", "hours", "Training time")):
                if img:
                    html.append(f"<img src='data:image/png;base64,{img}'>")
            rec = records(sd, is_pace)
            if rec:
                html.append("<h3>Records</h3><table><tr><th>Record</th><th>Value</th><th>Activity</th></tr>")
                html += [f"<tr><td>{k}</td><td class='num'><b>{v}</b></td><td>{n}</td></tr>" for k, v, n in rec]
                html.append("</table>")
            m = sd.set_index("date").resample("MS").agg(
                {"hours": "sum", "id": "count", "average_heartrate": "mean", "training_load": "sum"}).iloc[-12:]
            html.append("<h3>Last 12 months</h3><table><tr><th>Month</th><th>Sessions</th><th>Time</th>"
                        "<th>Avg HR</th><th>Training load</th></tr>")
            for idx, r in m[::-1].iterrows():
                hr = f"{r['average_heartrate']:.0f}" if r["average_heartrate"] == r["average_heartrate"] else "–"
                html.append(f"<tr><td>{idx:%b %Y}</td><td class='num'>{int(r['id'])}</td>"
                            f"<td class='num'>{fmt_dur(r['hours'])}</td><td class='num'>{hr}</td>"
                            f"<td class='num'>{r['training_load']:.0f}</td></tr>")
            html.append("</table>")
            continue

        html.append(f"<img src='data:image/png;base64,{chart_weekly(sd, args.weeks)}'>")
        speed_chart = (chart_trend(sd, "pace", "Pace trend (faster = higher)", "min/km",
                                   invert=True, pace_axis=True) if is_pace
                       else chart_trend(sd, "kmh", "Speed trend", "km/h"))
        for img in (speed_chart,
                    chart_trend(sd, "m_per_beat", "Aerobic efficiency - metres per heartbeat (higher is better)",
                                "m/beat"),
                    chart_trend(sd, "weighted_average_watts", "Normalised power", "W")
                    if sd["weighted_average_watts"].notna().sum() >= 5 else None,
                    chart_trend(sd, "vo2max", "VO2 max estimate", "ml/kg/min")
                    if sport in VO2_SPORTS and sd["vo2max"].notna().sum() >= 5 else None,
                    chart_yearly(sd)):
            if img:
                html.append(f"<img src='data:image/png;base64,{img}'>")

        # Records
        rec = records(sd, is_pace)
        if rec:
            html.append("<h3>Records</h3><table><tr><th>Record</th><th>Value</th><th>Activity</th></tr>")
            html += [f"<tr><td>{k}</td><td class='num'><b>{v}</b></td><td>{n}</td></tr>" for k, v, n in rec]
            html.append("</table>")

        # Monthly table (last 12 months)
        m = sd.set_index("date").resample("MS").agg(
            {"km": "sum", "hours": "sum", "total_elevation_gain": "sum", "id": "count",
             "average_heartrate": "mean"}).iloc[-12:]
        html.append("<h3>Last 12 months</h3><table><tr><th>Month</th><th>Activities</th><th>Distance</th>"
                    f"<th>Time</th><th>Elevation</th><th>{'Avg pace' if is_pace else 'Avg speed'}</th>"
                    "<th>Avg HR</th></tr>")
        for idx, r in m[::-1].iterrows():
            spd = r["km"] / r["hours"] if r["hours"] else np.nan
            spd_s = fmt_pace(60 / spd) if is_pace and spd == spd else (f"{spd:.1f} km/h" if spd == spd else "–")
            hr = f"{r['average_heartrate']:.0f}" if r["average_heartrate"] == r["average_heartrate"] else "–"
            html.append(f"<tr><td>{idx:%b %Y}</td><td class='num'>{int(r['id'])}</td>"
                        f"<td class='num'>{r['km']:.1f} km</td><td class='num'>{fmt_dur(r['hours'])}</td>"
                        f"<td class='num'>{r['total_elevation_gain']:.0f} m</td><td class='num'>{spd_s}</td>"
                        f"<td class='num'>{hr}</td></tr>")
        html.append("</table>")

    html.append("<p class='note'>Efficiency = average speed ÷ average heart rate (metres per heartbeat). "
                "Training load uses Garmin's activity training load where available, otherwise moving time. "
                "Data from the Garmin Connect Personal API.</p></body></html>")
    return "\n".join(html)


def print_console_summary(df: pd.DataFrame, sports: list[str] | None) -> None:
    now = df["date"].max()
    counts = df["sport"].value_counts()
    chosen = sports or [s for s in counts.index if counts[s] >= 5][:3]
    for sport in chosen:
        sd = df[df["sport"] == sport].reset_index(drop=True)
        if len(sd) < 2:
            continue
        lv = latest_vs_history(sd, sport in PACE_SPORTS, sport)
        a = lv["activity"]
        print(f"\n== {sport}: latest '{a['name']}' on {a['date']:%d %b %Y} ==")
        for r in lv["rows"]:
            d = f"{r['delta_90d']:+.1f}% vs 90d" if r["delta_90d"] is not None else ""
            p = f"(beats {r['percentile']}% of history)" if r["percentile"] is not None else ""
            print(f"  {r['metric']:<15} {r['latest']:>14}   {d:<15} {p}")
    tl = training_load(df, now)
    if np.isfinite(tl["ratio"]):
        print(f"\nTraining load ratio {tl['ratio']:.2f} - {tl['zone']}")


def cmd_report(args) -> None:
    df = to_frame(load_cache())
    html = build_report(df, args)
    out = Path(args.out).resolve()
    out.write_text(html, encoding="utf-8")
    print_console_summary(df, args.sport)
    print(f"\nReport written to {out}")
    if args.open:
        webbrowser.open(out.as_uri())


def cmd_run(args) -> None:
    cmd_sync(args)
    cmd_report(args)


def for_everyone(fn, args, people: list[str]) -> list[str]:
    """Run a command once per person; one person's error doesn't stop the others."""
    done = []
    default_out = getattr(args, "out", None) == str(DEFAULT_REPORT)
    for person in people:
        set_person(person)
        if len(people) > 1:
            print(f"\n=== {display_name(person)} ===")
        if default_out:  # report.html for you, report_<name>.html for everyone else
            args.out = str(DEFAULT_REPORT if person == DEFAULT_PERSON else HERE / f"report_{person}.html")
        try:
            fn(args)
            done.append(person)
        except SystemExit as e:
            print(f"  Skipped {display_name(person)}: {e}")
    return done


# --------------------------------------------------------------------------- #
# Comparing people
# --------------------------------------------------------------------------- #
def load_people(names: list[str] | None) -> tuple[pd.DataFrame, list[str]]:
    """All chosen people's activities in one frame, with a 'person' column."""
    people = list_people()
    if names:
        own = {DEFAULT_PERSON, slug(os.getenv("GARMIN_NAME", DEFAULT_PERSON))}
        wanted = {DEFAULT_PERSON if slug(n) in own else slug(n) for n in names}
        missing = wanted - {s for s, _, _ in people}
        if missing:
            have = ", ".join(d for _, d, _ in people) or "nobody yet"
            sys.exit(f"No data for: {', '.join(sorted(missing))}. People with data: {have}")
        people = [p for p in people if p[0] in wanted]
    if len(people) < 2:
        sys.exit("Comparing needs at least two people with data.\n"
                 "Add someone with:  python garmin_analyser.py sync --person alice\n"
                 "(their key goes in .env as GARMIN_API_KEY_ALICE=...), or copy their\n"
                 "activities.json to data/people/alice/activities.json")
    frames, order = [], []
    for s, disp, path in people:
        acts = json.loads(path.read_text())
        if not acts:
            continue
        f = to_frame(acts)
        f["person"] = disp
        frames.append(f)
        order.append(disp)
    df = pd.concat(frames, ignore_index=True).sort_values("date").reset_index(drop=True)
    return df, order


def person_colours(people: list[str]) -> dict[str, str]:
    return {p: PERSON_COLOURS[i % len(PERSON_COLOURS)] for i, p in enumerate(people)}


def compare_rows(sd: pd.DataFrame, people: list[str], sport: str, now: pd.Timestamp) -> list:
    """Rows of (metric, higher_is_better, [(value, text) per person])."""
    is_pace = sport in PACE_SPORTS
    dist = has_distance(sd)
    d28, d90, d365 = (now - pd.Timedelta(days=n) for n in (28, 90, 365))
    rows = []

    def add(label, hib, fn):
        vals = []
        for p in people:
            d = sd[sd["person"] == p]
            try:
                v = fn(d) if len(d) else (np.nan, "–")
            except (ValueError, KeyError, ZeroDivisionError, IndexError):
                v = (np.nan, "–")
            num = float(v[0]) if v[0] is not None else np.nan
            vals.append((num, v[1] if np.isfinite(num) else "–"))
        if any(np.isfinite(v[0]) for v in vals):
            rows.append((label, hib, vals))

    def last(d, since):
        return d[d["date"] >= since]

    def speed(d):
        return d["km"].sum() / d["hours"].sum() if d["hours"].sum() else np.nan

    def fmt_speed(kmh):
        if not np.isfinite(kmh):
            return (np.nan, "–")
        if is_pace:
            return (60 / kmh, fmt_pace(60 / kmh))
        return (kmh, f"{kmh:.1f} km/h")

    add("Activities - last 4 weeks", True, lambda d: (len(last(d, d28)), str(len(last(d, d28)))))
    if dist:
        add("Distance - last 4 weeks", True, lambda d: (last(d, d28)["km"].sum(), f"{last(d, d28)['km'].sum():.1f} km"))
    add("Time - last 4 weeks", True, lambda d: (last(d, d28)["hours"].sum(), fmt_dur(last(d, d28)["hours"].sum())))
    if dist:
        add(("Avg pace" if is_pace else "Avg speed") + " - last 90 days", not is_pace,
            lambda d: fmt_speed(speed(last(d, d90))))
    add("Avg heart rate - last 90 days", None,
        lambda d: (last(d, d90)["average_heartrate"].mean(), f"{last(d, d90)['average_heartrate'].mean():.0f} bpm"))
    if dist:
        add("Efficiency - last 90 days", True,
            lambda d: (last(d, d90)["m_per_beat"].median(), f"{last(d, d90)['m_per_beat'].median():.2f} m/beat"))
    if sport in VO2_SPORTS:
        def vo2(d):
            v = d.dropna(subset=["vo2max"])
            return (v["vo2max"].iloc[-1], f"{v['vo2max'].iloc[-1]:.0f}") if len(v) else (np.nan, "–")
        add("VO2 max - latest", True, vo2)
    add("Training load - last 4 weeks", None,
        lambda d: (last(d, d28)["training_load"].sum(), f"{last(d, d28)['training_load'].sum():.0f}"))
    if dist:
        add("Distance - last 12 months", True,
            lambda d: (last(d, d365)["km"].sum(), f"{last(d, d365)['km'].sum():,.0f} km"))

        def longest(d):
            y = last(d, d365)
            return (y["km"].max(), f"{y['km'].max():.2f} km")
        add("Longest - last 12 months", True, longest)
        t = 5 if is_pace else 20

        def fastest(d):
            y = last(d, d365)
            y = y[y["km"] >= t]
            if y.empty:
                return (np.nan, "–")
            return fmt_speed(y["kmh"].max())
        add(f"Fastest avg ≥{t} km - last 12 months", not is_pace, fastest)
    else:
        add("Time - last 12 months", True,
            lambda d: (last(d, d365)["hours"].sum(), fmt_hours_long(last(d, d365)["hours"].sum())))
    return rows


def fmt_hours_long(h: float) -> str:
    return f"{h:,.0f} h" if h >= 100 else fmt_dur(h)


def chart_people_weekly_panels(sd, people, col, unit, what, weeks) -> str:
    """One panel per person (same axes), weekly bars stacked and coloured by sport."""
    end = sd["date"].max().normalize()
    span = pd.date_range(end - pd.Timedelta(weeks=weeks), end, freq="W-MON")
    sports = list(sd["sport"].value_counts().index)
    if len(sports) > 8:  # keep the legend readable
        keep = sports[:7]
        sd = sd.assign(sport=sd["sport"].where(sd["sport"].isin(keep), "Other"))
        sports = keep + ["Other"]
    colours = sport_colour_map(sports)
    n = len(people)
    fig, axes = plt.subplots(n, 1, figsize=(10, 1.9 * n + 0.9), sharex=True, sharey=True, squeeze=False)
    width = 5.5
    for ax, p in zip(axes[:, 0], people):
        d = sd[sd["person"] == p]
        w = d.pivot_table(index="date", columns="sport", values=col, aggfunc="sum")
        w = w.resample("W-MON", label="left", closed="left").sum() if len(w) else w
        w = w.reindex(span).fillna(0)
        bottom = np.zeros(len(span))
        for s in sports:
            if s in w.columns and w[s].sum() > 0:
                ax.bar(span + pd.Timedelta(days=3.5), w[s].values, width, bottom=bottom, color=colours[s],
                       label=s, linewidth=0)
                bottom += w[s].values
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_ylabel(unit, color=MUTED)
        ax.text(0.005, 0.97, f"{p}  ·  {fmt_hours_long(bottom.sum()) if col == 'hours' else f'{bottom.sum():,.0f} km'}",
                transform=ax.transAxes, va="top", fontsize=10, fontweight="bold", color=INK,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2), zorder=5)
    axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    handles = [plt.Rectangle((0, 0), 1, 1, color=colours[s]) for s in sports if (sd["sport"] == s).any()]
    labels = [s for s in sports if (sd["sport"] == s).any()]
    if len(labels) > 1:
        axes[0, 0].legend(handles, labels, frameon=False, fontsize=9, loc="lower left",
                          bbox_to_anchor=(0, 1.0), ncol=min(8, len(labels)))
    axes[0, 0].set_title(f"Weekly {what} - last {weeks} weeks (same scale for everyone)", loc="left",
                         fontsize=12, color=INK, fontweight="bold", pad=24 if len(labels) > 1 else 8)
    fig.tight_layout()
    return _png(fig)


def chart_people_weekly(sd, people, colours, col, unit, what, weeks) -> str:
    fig, ax = plt.subplots(figsize=(10, 3.4))
    end = sd["date"].max().normalize()
    span = pd.date_range(end - pd.Timedelta(weeks=weeks), end, freq="W-MON")  # Mondays at midnight
    for p in people:
        w = sd[sd["person"] == p].set_index("date")[col].resample("W-MON", label="left", closed="left").sum()
        w = w.reindex(span, fill_value=0)
        ax.plot(w.index, w.values, color=colours[p], lw=1, alpha=0.35)
        ax.plot(w.index, w.rolling(4, min_periods=1).mean(), color=colours[p], lw=2.2, label=p)
    ax.set_ylabel(unit, color=MUTED)
    ax.legend(**LEG)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    _style(ax, f"Weekly {what} - 4-week average (thin line = each week)")
    return _png(fig)


def chart_people_trend(sd, people, colours, col, title, ylabel, invert=False, pace_axis=False) -> str | None:
    fig, ax = plt.subplots(figsize=(10, 3.4))
    drawn, allv = 0, []
    for p in people:
        d = sd[sd["person"] == p].dropna(subset=[col])
        if len(d) < 5:
            continue
        ax.scatter(d["date"], d[col], s=8, color=colours[p], alpha=0.25)
        roll = d.set_index("date")[col].rolling("90D", min_periods=3).median()
        ax.plot(roll.index, roll.values, color=colours[p], lw=2.2, label=p)
        allv.append(d[col])
        drawn += 1
    if drawn < 2:
        plt.close(fig)
        return None
    v = pd.concat(allv)
    lo, hi = v.quantile([0.02, 0.98])
    pad = (hi - lo) * 0.1 or 1
    ax.set_ylim(lo - pad, hi + pad)
    if invert:
        ax.invert_yaxis()
    if pace_axis:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda val, _: fmt_pace(val).replace("/km", "")))
    ax.set_ylabel(ylabel, color=MUTED)
    ax.legend(**LEG)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    _style(ax, title + " - 90-day rolling median")
    return _png(fig)


def chart_people_fitness(df, people, colours, now, days=365) -> str:
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for p in people:
        tl = training_load(df[df["person"] == p], now)
        c = tl["chronic"].iloc[-days:]
        ax.plot(c.index, c.values, color=colours[p], lw=2.2, label=f"{p} ({tl['ratio']:.2f})")
    ax.legend(**LEG)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    _style(ax, "Fitness (42-day training load) - legend shows current load ratio")
    return _png(fig)


def build_compare_report(df: pd.DataFrame, people: list[str], args) -> str:
    now = df["date"].max()
    colours = person_colours(people)
    esc = htmlmod.escape
    counts = df.groupby("sport")["person"].nunique()
    totals = df["sport"].value_counts()
    if args.sport:
        sports = [s for s in args.sport if s in totals.index]
        if not sports:
            sys.exit(f"No activities for {args.sport}. Available: {', '.join(totals.index)}")
    else:  # sports at least two people do, most popular first
        shared = [s for s in totals.index if counts.get(s, 0) >= 2
                  and (df[df["sport"] == s].groupby("person").size() >= 3).sum() >= 2]
        sports = shared[: args.top] or list(totals.index[: args.top])

    css_extra = ".best{background:#dcfce7;font-weight:700}.dot{display:inline-block;width:10px;height:10px;" \
                "border-radius:50%;margin-right:6px;vertical-align:middle}"
    out = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Garmin comparison</title>"
           f"<style>{CSS}{css_extra}</style></head><body>",
           f"<h1>Garmin comparison: {' vs '.join(esc(p) for p in people)}</h1>",
           f"<p class='sub'>{len(df)} activities up to {now:%d %b %Y} · generated "
           f"{datetime.now():%d %b %Y %H:%M}</p>", "<div class='tiles'>"]
    for p in people:
        d = df[(df["person"] == p) & (df["date"] >= now - pd.Timedelta(days=28))]
        tl = training_load(df[df["person"] == p], now)
        out.append(f"<div class='tile' style='border-top:4px solid {colours[p]}'><div class='k'>{esc(p)}</div>"
                   f"<div class='v'>{fmt_dur(d['hours'].sum()) if len(d) else '–'}</div>"
                   f"<div class='note'>{len(d)} activities in 28 days · load ratio "
                   f"{tl['ratio']:.2f} ({tl['zone']})</div></div>")
    out.append("</div>")
    out.append(f"<img src='data:image/png;base64,{chart_people_fitness(df, people, colours, now)}'>")
    out.append("<p class='note'>Training load is relative to each person's own heart-rate zones, so compare "
               "trends rather than absolute numbers.</p>")
    out.append(f"<img src='data:image/png;base64,"
               f"{chart_people_weekly_panels(df, people, 'hours', 'h', 'training time by sport', args.weeks)}'>")

    for sport in sports:
        sd = df[df["sport"] == sport]
        is_pace = sport in PACE_SPORTS
        dist = has_distance(sd)
        per = sd.groupby("person").size()
        out.append(f"<h2>{esc(sport)} <span class='sub'>· " +
                   " · ".join(f"{esc(p)} {int(per.get(p, 0))}" for p in people) + "</span></h2>")
        out.append("<table><tr><th>Metric</th>" + "".join(
            f"<th><span class='dot' style='background:{colours[p]}'></span>{esc(p)}</th>" for p in people) + "</tr>")
        for label, hib, vals in compare_rows(sd, people, sport, now):
            nums = [v for v, _ in vals]
            best = None
            if hib is not None and sum(np.isfinite(n) for n in nums) >= 2:
                cand = [(n, i) for i, n in enumerate(nums) if np.isfinite(n)]
                best = (max(cand) if hib else min(cand))[1]
            out.append(f"<tr><td>{label}</td>" + "".join(
                f"<td class='num{' best' if i == best else ''}'>{t}</td>" for i, (_, t) in enumerate(vals)) + "</tr>")
        out.append("</table><p class='note'>Green = best in the group (where better is clear-cut). "
                   "Pace and speed are time-weighted.</p>")
        charts = [chart_people_weekly_panels(sd, people, "km" if dist else "hours", "km" if dist else "h",
                                             "distance" if dist else "training time", args.weeks)]
        if dist:
            charts.append(chart_people_trend(sd, people, colours, "pace", "Pace (faster = higher)", "min/km",
                                             invert=True, pace_axis=True) if is_pace
                          else chart_people_trend(sd, people, colours, "kmh", "Speed", "km/h"))
            charts.append(chart_people_trend(sd, people, colours, "m_per_beat",
                                             "Aerobic efficiency (metres per heartbeat)", "m/beat"))
        charts.append(chart_people_trend(sd, people, colours, "average_heartrate", "Average heart rate", "bpm"))
        if sport in VO2_SPORTS:
            charts.append(chart_people_trend(sd, people, colours, "vo2max", "VO2 max", "ml/kg/min"))
        out += [f"<img src='data:image/png;base64,{c}'>" for c in charts if c]

    out.append("<p class='note'>Each person's data comes from their own Garmin Connect Personal API key "
               "or their own exported activities file.</p></body></html>")
    return "\n".join(out)


def cmd_compare(args) -> None:
    df, people = load_people(args.people)
    html = build_compare_report(df, people, args)
    out = Path(args.out).resolve()
    out.write_text(html, encoding="utf-8")
    print(f"Compared {', '.join(people)} ({len(df)} activities)")
    print(f"Report written to {out}")
    if args.open:
        webbrowser.open(out.as_uri())


def cmd_people(_args) -> None:
    people = list_people()
    if not people:
        print("No data yet. Run `python garmin_analyser.py sync` first.")
        return
    print(f"{'Name':<16}{'--person':<14}{'Activities':>11}  {'From':<12}{'To':<12}Key in .env")
    for s, disp, path in people:
        acts = json.loads(path.read_text())
        dates = sorted(normalise(a)["start_date_local"][:10] for a in acts) or ["–"]
        key = api_key_var(s)
        print(f"{disp:<16}{s:<14}{len(acts):>11}  {dates[0]:<12}{dates[-1]:<12}"
              f"{key}{'' if os.getenv(key) else ' (not set)'}")


# --------------------------------------------------------------------------- #
def main(argv=None) -> None:
    load_dotenv()
    p = argparse.ArgumentParser(description="Analyse your Garmin performance.")
    sub = p.add_subparsers(dest="cmd")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--debug", action="store_true",
                        help="print every API request and response (key/token masked)")
    common.add_argument("--person", default=None,
                        help="whose data to use, e.g. --person alice (default: you)")
    sub.add_parser("check", parents=[common], help="test your API key and show your latest activity")

    def add_sync(sp):
        sp.add_argument("--full", action="store_true", help="re-download all history")

    def add_report(sp):
        sp.add_argument("--sport", nargs="+", help="sport types to include, e.g. Run Ride")
        sp.add_argument("--top", type=int, default=3, help="how many sports to include by default")
        sp.add_argument("--weeks", type=int, default=26, help="weeks shown in the weekly chart")
        sp.add_argument("--out", default=str(DEFAULT_REPORT), help="report file path")
        sp.add_argument("--open", action="store_true", help="open the report in your browser")

    add_sync(sub.add_parser("sync", parents=[common], help="download new activities"))
    add_report(sub.add_parser("report", parents=[common], help="build the report from cached data"))
    r = sub.add_parser("run", parents=[common], help="sync then report")
    add_sync(r)
    add_report(r)
    sub.add_parser("people", parents=[common], help="list everyone with downloaded data")
    c = sub.add_parser("compare", parents=[common], help="compare two or more people")
    c.add_argument("--people", nargs="+", help="who to compare (default: everyone with data)")
    c.add_argument("--sport", nargs="+", help="sport types to include, e.g. Run Ride")
    c.add_argument("--top", type=int, default=3, help="how many sports to include by default")
    c.add_argument("--weeks", type=int, default=26, help="weeks shown in the weekly chart")
    c.add_argument("--out", default=str(DEFAULT_COMPARE), help="report file path")
    c.add_argument("--open", action="store_true", help="open the report in your browser")

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("check", "sync", "report", "run", "people", "compare", "-h", "--help"):
        argv = ["run", *argv]  # no command given: sync + report
    args = p.parse_args(argv)
    global DEBUG
    DEBUG = DEBUG or args.debug
    set_person(args.person)
    if DEBUG:
        print(f"[debug] Python {sys.version.split()[0]}, requests {requests.__version__}, "
              f"pandas {pd.__version__}")
        print(f"[debug] script folder: {HERE}")
        print(f"[debug] .env found: {(HERE / '.env').exists()}, "
              f"{api_key_var()}: {_mask(os.getenv(api_key_var()))}")
        print(f"[debug] API base URL: {base_url()}")
    fn = {"check": cmd_check, "sync": cmd_sync, "report": cmd_report, "run": cmd_run,
          "people": cmd_people, "compare": cmd_compare}[args.cmd]
    if args.cmd in ("check", "sync", "run", "report") and args.person is None:
        # No --person: do it for everyone - with a key (check/sync/run) or with data (report)
        people = keyed_people() if args.cmd != "report" else [s for s, _, _ in list_people()]
        if args.cmd == "run":
            people = list(dict.fromkeys(people + [s for s, _, _ in list_people()]))  # plus shared files
        if len(people) <= 1:
            set_person(people[0] if people else None)
            fn(args)
        else:
            if args.cmd == "run":  # people without a key (shared files) just get a report
                keyed = set(keyed_people())
                want_open, args.open = args.open, False  # open only the comparison, not one tab each
                for_everyone(lambda a: cmd_run(a) if PERSON in keyed else cmd_report(a), args, people)
                args.open = want_open
            else:
                for_everyone(fn, args, people)
        if args.cmd == "run" and len(list_people()) >= 2:
            print("\n=== Comparison ===")
            cmd_compare(argparse.Namespace(people=None, sport=args.sport, top=args.top, weeks=args.weeks,
                                           out=str(DEFAULT_COMPARE), open=args.open))
        return
    fn(args)


if __name__ == "__main__":
    main()
