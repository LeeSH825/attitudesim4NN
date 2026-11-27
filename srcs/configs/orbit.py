"""BEE-1012 시나리오의 시작 시각, 기간, 초기 궤도 입력."""

from .paths import PROJECT_ROOT


BEE1012_TLE_PATH = PROJECT_ROOT / "data" / "tle" / "bee1012_tle_history_20261124.tle"

TLE_CONFIG = {
    "path": BEE1012_TLE_PATH,  # 상대 경로는 프로젝트 폴더 기준
    # 수신 시에만 갱신하고 그 사이에는 설정한 힘으로 궤도를 전파한다.
    "selection": "on_tle_arrival",
    "index": 0,                # "index"를 선택했을 때 사용할 기록 번호 (0부터 시작)
}

SCENARIO_CONFIG = {
    "epoch_utc_iso": "2026-10-09T02:03:38Z",  # BEE-1012 첫 TLE의 공개 시각 (Space-Track)
    "duration_s": 28 * 86_400,
    "orbit_source": "tle",     # "tle", "elements", "cartesian"
    # "elements"를 선택할 때 사용하는 궤도 요소 예시
    "orbit": {
        "altitude_m": 570_000,  # 장반경에서 지구 적도 반지름을 뺀 값 [m]
        "eccentricity": 0.0,
        "inclination_deg": 97.6704101007,
        "raan_deg": 40.0,
        "arg_periapsis_deg": 0.0,
        "true_anomaly_deg": 0.0,
    },
    # "cartesian"을 선택하면 시작 시각의 지구중심 J2000 상태를 입력한다.
    # {"r_I_m": (x, y, z), "v_I_m_s": (vx, vy, vz)}
    "cartesian": None,
}
