"""Loading-panel paths read from the package-local ``.env`` file."""

import json
import os
from pathlib import Path


ENV_PATH = Path(__file__).resolve().parent / ".env"
LOADING_PATH_KEYS = (
    "MICRO_MANAGER_CONFIG_PATH",
    "TRANSFORMER_MODEL_PATH",
    "LIGHTFIELD_EXPERIMENT_PATH",
    "VANDERMONDE_MODEL_PATH",
)


def _env_file_values(path=ENV_PATH):
    """Read simple KEY=VALUE entries without requiring python-dotenv."""
    path = Path(path)
    if not path.is_file():
        return {}

    values = {}
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def discover_vandermonde_path(search_dirs=None):
    """Find the strongest local pixel-to-stage model without touching hardware.

    Multi-objective schema-v2 files are preferred over legacy single-objective
    files, then files containing more objective entries and newer timestamps.
    """
    directories = list(search_dirs or ())
    directories.append(Path.home() / "Desktop" / "config")
    candidates = []
    seen = set()
    for directory in directories:
        directory = Path(directory).expanduser()
        if not directory.is_dir():
            continue
        for candidate in directory.glob("*vandermonde*.json"):
            resolved = candidate.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            try:
                data = json.loads(candidate.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError, TypeError):
                continue
            objectives = data.get("objectives")
            if isinstance(objectives, dict) and objectives:
                rank = (2, len(objectives), candidate.stat().st_mtime)
            elif "C" in data and "degree" in data:
                rank = (1, 1, candidate.stat().st_mtime)
            else:
                continue
            candidates.append((rank, resolved))
    return str(max(candidates)[1]) if candidates else ""


def load_loading_paths(path=ENV_PATH):
    """Return configured paths, using a safe local calibration fallback."""
    file_values = _env_file_values(path)
    values = {
        key: os.environ.get(key, file_values.get(key, ""))
        for key in LOADING_PATH_KEYS
    }
    if not values["VANDERMONDE_MODEL_PATH"]:
        search_dirs = []
        cfg = values["MICRO_MANAGER_CONFIG_PATH"]
        if cfg:
            search_dirs.append(Path(cfg).expanduser().parent)
        values["VANDERMONDE_MODEL_PATH"] = discover_vandermonde_path(search_dirs)
    return values


LOADING_PATHS = load_loading_paths()

