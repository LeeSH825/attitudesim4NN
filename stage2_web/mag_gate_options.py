"""학습 요청과 결과 화면에서 쓰는 자력계 배율 선택지."""

from srcs.training.options import MAG_GATE_FORMS, MAG_GATE_TRAININGS, given_mag_gate_settings


def web_mag_gate(payload, *, frozen, sigmoid=False):
    if "mag_gate_file" in payload or "mag_gate_sha256" in payload:
        raise ValueError("웹 학습에서는 배율 파일을 지정할 수 없습니다. 방법 B·C는 실행 중에 배율을 학습합니다.")
    form = payload.get("mag_gate", "none")
    if form not in MAG_GATE_FORMS:
        raise ValueError("자력계 배율은 없음 또는 꼴 1~3에서 선택하세요.")
    settings = given_mag_gate_settings(payload)
    if form == "none":
        if "mag_gate_training" in payload:
            raise ValueError("배율 학습 방법을 지정하려면 자력계 배율을 선택하세요.")
        if settings:
            raise ValueError("자력계 배율 설정을 바꾸려면 자력계 배율을 선택하세요.")
        return {}
    if not frozen:
        raise ValueError("자력계 배율은 보정 NN을 고정한 Split-KalmanNet에서만 고를 수 있습니다.")
    if sigmoid:
        raise ValueError("자력계 배율은 이득 배율 0–1 전달 방식과 함께 쓸 수 없습니다.")
    training = payload.get("mag_gate_training")
    if training not in MAG_GATE_TRAININGS:
        raise ValueError("배율 학습 방법 A, B, C 중 하나를 선택하세요.")
    return dict(mag_gate=form, mag_gate_training=training, **settings)


def mag_gate_label(record):
    form = record.get("mag_gate", "none")
    if form == "none":
        return ""
    method = {"attitude": "A", "frozen": "B", "finetune": "C"}[record["mag_gate_training"]]
    return f"자력계 배율 꼴 {MAG_GATE_FORMS.index(form)} · 방법 {method}"
