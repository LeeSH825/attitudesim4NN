"""웹 서버와 실행기가 함께 사용하는 로컬 생성·학습 제출 함수."""

import numpy as np

from .configuration import build_config, resolve_attitude_repeat


def generation_configuration(store, document, catalog_path, ground_station_catalog_path):
    settings = document.copy()
    name = settings.pop("name", "")
    if not isinstance(name, str) or len(name) > 128:
        raise ValueError("실행 이름은 128자 이내의 문자열이어야 합니다.")
    upload_id = settings.pop("upload_id", None)
    if settings.get("orbit_source") == "external":
        file = store.upload_path(upload_id)
        data = np.load(file, mmap_mode="r", allow_pickle=False)
        duration = len(data) - 1
        if settings.setdefault("duration_s", duration) != duration:
            raise ValueError(f"선택한 CSV의 시간 범위에 맞춰 실행 시간을 {duration}초로 설정하세요.")
    elif upload_id is not None:
        raise ValueError("궤도 CSV를 사용하려면 외부 궤도 모드를 선택하세요.")
    cfg = build_config(settings, catalog_path=catalog_path, ground_station_catalog_path=ground_station_catalog_path)
    if settings.get("orbit_source") == "external":
        resolve_attitude_repeat(cfg, initial_state=(data[0, :3], data[0, 3:]))
    return name.strip() or cfg["spacecraft"]["model_tag"], cfg


def submit_generation(store, document, catalog_path, ground_station_catalog_path, *, job_id=None, cluster=None,
                      validate_config=None):
    name, cfg = generation_configuration(store, document, catalog_path, ground_station_catalog_path)
    if cluster is None:
        return store.submit(name, document, cfg)
    if validate_config is not None:
        validate_config(cfg)
    return store.submit(name, document, cfg, job_id=job_id, cluster=cluster)


def submit_training(store, payload):
    return store.training.submit(payload)


def create_training_group(store, payload):
    return store.training.create_group(payload)
