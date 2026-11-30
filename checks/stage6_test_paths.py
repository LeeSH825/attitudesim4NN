"""Check every externally selectable test output before creating a node."""
import os
from pathlib import Path
from checks.stage0_runtime import safe_state


def check_paths():
    safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
    for key in ("ORBIT_STUDIO_INSTALL_ROOT","ORBIT_STUDIO_CLUSTER_KEY_DIR","ORBIT_STUDIO_CLUSTER_CACHE_DIR",
                "BSK_SUPPORT_DATA_CACHE","ORBIT_STAGE6_SHOTS"):
        if os.environ.get(key):
            safe_state(Path(os.environ[key]))
    return safe_state(os.environ["TEMP"])
