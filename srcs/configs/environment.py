"""BEE-1012의 2a 궤도 전파, 자기장, SPICE 위치 조회 및 기록 설정."""

DYNAMICS_CONFIG = {
    "earth_gravity": "j2",  # "j2", "point_mass" 또는 지구 중력 설정 함수
    "third_bodies": (),     # 예: ("moon", "sun")
    "atmospheric_drag": None,  # 지수 대기의 기준 고도·밀도와 척도 높이. README.md 참조
    "solar_radiation_pressure": False,  # 일정 유효면적, 지구 그림자 적용
    "force_models": (),     # 사용자 정의 힘 모델 설치 함수들
}

MAGNETIC_FIELD_CONFIG = {
    "model": "wmm2025",     # "wmm2025", "centered_dipole" 또는 모델 생성 함수
}

EPHEMERIS_CONFIG = {
    "targets": (),           # 추가로 조회할 SPICE 천체 (중력과 독립)
    "record_positions": (),  # 위치를 결과에 추가할 천체. 자동으로 조회 대상에 포함
}

SAMPLING_CONFIG = {
    "integration_step_s": 1.0,  # 1초를 정수 번으로 나누는 내부 적분 간격. 출력은 1 Hz
}
