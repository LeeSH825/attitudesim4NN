"""서버 시작 시 읽는 분산 모드 설정."""

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class ClusterSettings:
    enabled: bool = False


def read_cluster_settings() -> ClusterSettings:
    mode = os.environ.get("ORBIT_STUDIO_CLUSTER_MODE", "")
    if mode in ("", "off"):
        return ClusterSettings()
    if mode == "on":
        return ClusterSettings(enabled=True)
    raise ValueError("ORBIT_STUDIO_CLUSTER_MODE에는 빈 값, off 또는 on을 지정하세요.")
