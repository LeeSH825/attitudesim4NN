"""서버 시작 시 읽는 분산 모드 설정."""

from dataclasses import dataclass
import math
import os
from pathlib import Path

from srcs.configs.paths import PROJECT_ROOT, RUNTIME_DIR, STATE_ROOT, current_layout

from .membership import in_network


SOURCE_KEY_ERROR = "소스 실행에는 ORBIT_STUDIO_CLUSTER_KEY_DIR를 지정하세요."


@dataclass(frozen=True)
class ClusterSettings:
    enabled: bool = False
    key_dir: Path | None = None
    heartbeat_s: float = 10.0


def read_cluster_settings(data_dir=None) -> ClusterSettings:
    mode = os.environ.get("ORBIT_STUDIO_CLUSTER_MODE", "")
    # 시험·CI 전용
    if mode == "off":
        return ClusterSettings()
    if mode not in ("", "on"):
        raise ValueError("ORBIT_STUDIO_CLUSTER_MODE에는 빈 값, off 또는 on을 지정하세요.")
    configured = os.environ.get("ORBIT_STUDIO_CLUSTER_KEY_DIR")
    path = None
    if configured:
        path = Path(configured)
    elif os.environ.get("ORBIT_STUDIO_STATE_DIR") and STATE_ROOT != PROJECT_ROOT:
        path = STATE_ROOT / "cluster-keys"
    elif in_network(data_dir if data_dir is not None else RUNTIME_DIR):
        raise ValueError(SOURCE_KEY_ERROR)
    resolved = path.resolve() if path is not None else None
    # A settings-only read is also used by the mode parser. The server supplies its actual RunStore.
    if path is not None and data_dir is not None:
        protected = [PROJECT_ROOT, Path(data_dir), STATE_ROOT / "data", STATE_ROOT / "runs",
                     STATE_ROOT / "runtime", RUNTIME_DIR]
        layout = current_layout()
        protected.extend(p for p in (layout.generation, layout.training, layout.analysis) if p is not None)
        if not path.is_absolute() or resolved != path or any(
            resolved.is_relative_to(p.resolve()) or p.resolve().is_relative_to(resolved) for p in protected
        ):
            raise ValueError("ORBIT_STUDIO_CLUSTER_KEY_DIR는 프로젝트·상태 데이터와 분리된 전용 폴더여야 합니다.")
        if path.exists():
            from .keys import PrivateAccessError, check_private
            try:
                check_private(path, directory=True)
            except PrivateAccessError:
                raise ValueError("ORBIT_STUDIO_CLUSTER_KEY_DIR의 소유자와 전용 접근 권한을 확인하세요.") from None
    try:
        interval = float(os.environ.get("ORBIT_STUDIO_CLUSTER_HEARTBEAT_S", "10"))
    except ValueError:
        interval = 0.0
    if not math.isfinite(interval) or interval < 0.2:
        raise ValueError("ORBIT_STUDIO_CLUSTER_HEARTBEAT_S에는 0.2 이상의 유한한 초를 지정하세요.")
    return ClusterSettings(True, resolved, interval)
