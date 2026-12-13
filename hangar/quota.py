"""Colab compute-unit quota tracker backed by `colab usage` with non-blocking TTL cache.

Never blocks `/hangar/status`: `snapshot()` returns the latest cached reading immediately and
kicks off a background refresh when older than `QUOTA_TTL_S` (default 60s). Tracks daily and
per-session CU consumption in `$HANGAR_HOME/colab-quota.json`.
"""
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

from . import config

QUOTA_TTL_S = float(os.environ.get("HANGAR_QUOTA_TTL_S", 60))
QUOTA_TIMEOUT_S = float(os.environ.get("HANGAR_QUOTA_TIMEOUT_S", 12))

_BALANCE_RX = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", re.I)
_RATE_RX = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)/hr", re.I)
_ACTIVE_RX = re.compile(r"Active assignments:\s*([0-9]+)", re.I)

_lock = threading.Lock()
_refreshing = False
_cached = None
_last_attempt = 0.0


def _ledger_path():
    return config.HOME / "colab-quota.json"


def _colab_bin():
    explicit = os.environ.get("COLAB_BIN", "").strip()
    if explicit and os.access(explicit, os.X_OK):
        return explicit
    local = Path.home() / ".local/bin/colab"
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    return shutil.which("colab")


def parse_usage(text):
    """Parse `colab usage` stdout into (balance_cu, usage_rate_cu_hr, active_assignments) or None."""
    b = _BALANCE_RX.search(text or "")
    r = _RATE_RX.search(text or "")
    a = _ACTIVE_RX.search(text or "")
    if not (b and r and a):
        return None
    return float(b.group(1)), float(r.group(1)), int(a.group(1))


def _load_ledger():
    p = _ledger_path()
    try:
        data = json.loads(p.read_text())
        if isinstance(data, dict):
            return data
    except (OSError, ValueError):
        pass
    return {}


def _save_ledger(data):
    p = _ledger_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(p)
    except OSError:
        pass


def _update_ledger(balance_cu, rate_cu_hr, active_assignments, now=None):
    now = time.time() if now is None else now
    today = time.strftime("%Y-%m-%d", time.localtime(now))
    data = _load_ledger()

    if data.get("day") != today:
        data["day"] = today
        data["used_today_cu"] = 0.0
        data["day_start_cu"] = balance_cu
    else:
        prev = data.get("last_balance_cu")
        if isinstance(prev, (int, float)) and prev > balance_cu:
            data["used_today_cu"] = round(float(data.get("used_today_cu", 0.0)) + (prev - balance_cu), 4)

    prev_active = int(data.get("last_active_assignments", 0))
    if active_assignments > 0:
        if prev_active == 0 or not isinstance(data.get("session_start_cu"), (int, float)):
            data["session_start_cu"] = balance_cu
        used_session = max(0.0, round(float(data["session_start_cu"]) - balance_cu, 4))
    else:
        data["session_start_cu"] = None
        used_session = 0.0

    data["last_balance_cu"] = balance_cu
    data["last_active_assignments"] = active_assignments
    data["updated_at"] = round(now)
    _save_ledger(data)

    est_hours_left = round(balance_cu / rate_cu_hr, 1) if rate_cu_hr > 0 else None
    return {
        "available": True,
        "balance_cu": round(balance_cu, 2),
        "usage_rate_cu_hr": round(rate_cu_hr, 2),
        "active_assignments": active_assignments,
        "used_today_cu": round(float(data.get("used_today_cu", 0.0)), 2),
        "used_session_cu": round(used_session, 2),
        "est_hours_left": est_hours_left,
        "updated_at": round(now),
        "error": None,
    }


def _fetch_now():
    binary = _colab_bin()
    if not binary:
        return None
    cmd = [binary]
    auth = os.environ.get("COLAB_AUTH", "").strip()
    if auth:
        cmd.extend(["--auth", auth])
    cmd.append("usage")
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=QUOTA_TIMEOUT_S)
    except Exception as exc:
        return {
            "available": False,
            "balance_cu": None,
            "usage_rate_cu_hr": None,
            "active_assignments": 0,
            "used_today_cu": 0.0,
            "used_session_cu": 0.0,
            "est_hours_left": None,
            "updated_at": round(time.time()),
            "error": str(exc),
        }
    if res.returncode != 0:
        err = (res.stderr or res.stdout or f"colab usage exited {res.returncode}").strip().splitlines()[-1][:200]
        return {
            "available": False,
            "balance_cu": None,
            "usage_rate_cu_hr": None,
            "active_assignments": 0,
            "used_today_cu": 0.0,
            "used_session_cu": 0.0,
            "est_hours_left": None,
            "updated_at": round(time.time()),
            "error": err,
        }
    parsed = parse_usage(res.stdout)
    if parsed is None:
        return {
            "available": False,
            "balance_cu": None,
            "usage_rate_cu_hr": None,
            "active_assignments": 0,
            "used_today_cu": 0.0,
            "used_session_cu": 0.0,
            "est_hours_left": None,
            "updated_at": round(time.time()),
            "error": "could not parse colab usage output",
        }
    return _update_ledger(*parsed)


def refresh_async(force=False):
    """Trigger a non-blocking refresh of Colab quota if stale (or forced)."""
    global _refreshing, _last_attempt
    if not _colab_bin():
        return
    now = time.time()
    with _lock:
        if _refreshing:
            return
        if not force and _last_attempt and (now - _last_attempt) < QUOTA_TTL_S:
            return
        _refreshing = True
        _last_attempt = now

    def worker():
        global _refreshing, _cached
        try:
            result = _fetch_now()
            if result is not None:
                with _lock:
                    if not result["available"] and _cached and _cached.get("available"):
                        _cached = {**_cached, "error": result["error"], "updated_at": result["updated_at"]}
                    else:
                        _cached = result
        finally:
            with _lock:
                _refreshing = False

    threading.Thread(target=worker, daemon=True, name="hangar-colab-quota").start()


def snapshot():
    """Return latest cached Colab quota dict (or None if colab CLI is unavailable), refreshing in background."""
    if not _colab_bin():
        return None
    refresh_async(force=False)
    with _lock:
        return dict(_cached) if _cached is not None else None
