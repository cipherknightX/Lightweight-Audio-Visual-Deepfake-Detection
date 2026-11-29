"""
conftest.py – pytest configuration for the av_deepfake_detector project.
Ensures the repo root is on sys.path for all tests.
"""

import os
import sys
from pathlib import Path

# Add repo root to sys.path so imports like `from contracts import ...` work
_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Ensure Numba cache directory is in workspace
if "NUMBA_CACHE_DIR" not in os.environ:
    _numba_cache = _REPO_ROOT / ".numba_cache"
    _numba_cache.mkdir(exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(_numba_cache)
