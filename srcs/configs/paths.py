"""Paths for a source checkout or a launcher-managed installation."""

from dataclasses import dataclass
import json
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_state_dir = os.environ.get("ORBIT_STUDIO_STATE_DIR")
STATE_ROOT = Path(_state_dir).resolve() if _state_dir else PROJECT_ROOT
RUNTIME_DIR = STATE_ROOT / "runtime" if _state_dir else PROJECT_ROOT / "stage2_web" / "runtime"


@dataclass(frozen=True)
class StorageLayout:
    runtime: Path
    state: Path
    generation: Path | None = None
    training: Path | None = None
    analysis: Path | None = None
    cache_override: Path | None = None

    @property
    def jobs(self):
        return (self.generation or self.runtime) / "jobs"

    @property
    def uploads(self):
        return (self.generation or self.runtime) / "uploads"

    @property
    def batches(self):
        return (self.generation or self.runtime) / "batches"

    @property
    def flight(self):
        return (self.generation or self.runtime) / "flight"

    @property
    def collections(self):
        return (self.generation or self.runtime) / "collections"

    @property
    def training_jobs(self):
        return (self.training or self.runtime) / "stage9"

    @property
    def runs(self):
        return (self.training or self.state) / "runs"

    @property
    def experiments(self):
        return (self.analysis or self.runtime) / "experiments.sqlite3"

    def cache(self, kind):
        custom = self.training if kind == "training_result" else self.generation
        return self.cache_override or (custom / "transfer-cache" if custom else self.runtime / "cluster" / "cache")

    def named_roots(self):
        roots = [("generation", self.generation), ("training", self.training),
                 ("runtime", self.runtime), ("state", self.state)]
        return sorted(((name, path) for name, path in roots if path), key=lambda item: -len(item[1].parts))

    def worker_env(self):
        values = {key: str(path) if path else None for key, path in vars(self).items()}
        return {**os.environ, "ORBIT_STUDIO_WORKER_LAYOUT": json.dumps(values)}


def storage_layout(runtime=RUNTIME_DIR, active=None, state=STATE_ROOT):
    active = active or {}
    paths = {key: Path(active[key]) if active.get(key) else None for key in ("generation", "training", "analysis")}
    override = os.environ.get("ORBIT_STUDIO_CLUSTER_CACHE_DIR")
    return StorageLayout(Path(runtime).resolve(), Path(state).resolve(), **paths,
                         cache_override=Path(override) if override else None)


_layout = None


def set_layout(layout):
    global _layout
    _layout = layout


def current_layout():
    global _layout
    if _layout is None:
        inherited = os.environ.get("ORBIT_STUDIO_WORKER_LAYOUT")
        if inherited:
            _layout = StorageLayout(**{k: Path(v) if v else None for k, v in json.loads(inherited).items()})
        else:
            _layout = storage_layout()
    return _layout


def layout_for(store):
    layout = getattr(store, "layout", None)
    return layout if isinstance(layout, StorageLayout) else storage_layout(store.folder)
