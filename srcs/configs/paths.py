"""Paths for a source checkout or a launcher-managed installation."""

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_state_dir = os.environ.get("ORBIT_STUDIO_STATE_DIR")
STATE_ROOT = Path(_state_dir).resolve() if _state_dir else PROJECT_ROOT
RUNTIME_DIR = STATE_ROOT / "runtime" if _state_dir else PROJECT_ROOT / "stage2_web" / "runtime"
