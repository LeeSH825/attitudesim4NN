"""Read the revision supplied by git archive without starting a process."""
import json
import re


def archive_commit(root):
    try:
        info = json.loads((root / "orbit-build.json").read_bytes())
    except (OSError, ValueError):
        return None
    if isinstance(info, dict) and info.get("format") == "orbit-studio-build/1":
        commit = info.get("commit")
        if isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit):
            return commit
    return None
