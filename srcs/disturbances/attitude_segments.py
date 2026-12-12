"""자료의 자세 설정으로 무작위 생성기의 자세 구간별 칸 중 열린 칸을 정하고, 참값의 지상국 통과 기록으로
자세 구간표(평소 자세 중·회전 중·지상국 지향 중)를 만든다.

자세 유도(srcs/attitude/guidance.py)는 평소 자세(태양 지향 또는 지구 지향) 위에 지상국 통과마다 진입·복귀
기동을 넣는다. 기동 구간은 visibility_guidance.access_schedule이 정한다: 통과 시작부터 기동 시간 동안 지상국 쪽으로,
통과 끝 기동 시간 전부터 끝까지 평소 자세 쪽으로 돈다(짧은 통과는 두 기동이 통과 길이를 나눠 갖는다).
참값 manifest에는 실제로 지향한 통과 구간(intervals_s)과 기동 시간(slew_s)이 남아 있어 같은 규칙으로 다시 만든다.
"""

from ..attitude.timed import _tolerance
from ..attitude.visibility_guidance import access_schedule
from ..configs.attitude import ATTITUDE_CONFIG
from .events import SegmentedSettings
from .settings import ATTITUDE_KINDS, lock_attitudes, uses_attitude_rates

SOURCE = ("Truth manifest attitude.station_visibility: intervals_s (passes used for pointing) and slew_s, "
          "with the entry/return slew rule of srcs/attitude/visibility_guidance.access_schedule. "
          "A pass that reaches the mission end has no return slew.")
# «평소 자세 중» 칸만 열리고 그 값이 임무 전체의 발생률이 되는 자세: 회전·지상국 지향 구간이 없는 자세
# (태양 지향만, 지구 지향만, GRACE-FO 측정 자세)와 구간표를 기록에서 만들 수 없는 자세(예약 지향, 반작용휠).
USUAL_ONLY = ("sun",)
POINTING_MODELS = ("sun_pointing", "earth_pointing", "scheduled_pointing", "reaction_wheels")


def open_attitudes(config):
    """생성 설정(또는 참값 environment/run.json의 config)의 자세에 있는 자세 구간 종류. 나머지 칸은 0으로 잠긴다."""
    attitude = config.get("attitude") or {}
    model = attitude.get("model", ATTITUDE_CONFIG["model"])  # 자세 유도(resolve_attitude_config)와 같은 기본값
    schedule = attitude.get("schedule_s", config.get("schedule_s"))
    if model == "sun_pointing" and schedule is not None and len(schedule):
        model = "scheduled_pointing"  # 자세 유도와 같이 전환 일정이 있으면 예약 지향이다.
    if model not in POINTING_MODELS:
        raise ValueError("지향 모드를 알 수 없어 자세 구간별 칸을 정할 수 없습니다.")
    # 태양 지향·지구 지향에 지상국 고도각 지향을 켜면 세 칸이 열린다(«평소 자세 중» = 태양 또는 지구 지향 중).
    if model in ("sun_pointing", "earth_pointing") and attitude.get("station_visibility") is not None:
        return ATTITUDE_KINDS
    return USUAL_ONLY


def station_pass_segments(intervals, slew_s, duration_s):
    """지상국 통과 구간과 기동 시간으로 [0, 임무 끝]을 빈틈없이 나눈 구간표."""
    start, stop = 0., float(duration_s)
    passes = [(float(a), float(b)) for a, b in intervals]
    if not passes:
        # 통과가 없으면 자세 유도도 평소 자세만 한다.
        return [{"kind": "sun", "start_s": start, "end_s": stop}]
    # 지향에 쓴 마지막 통과가 임무 끝까지 이어질 때만 마지막 표본에서 지상국이 보인다(guidance의 final_visible).
    final_visible = passes[-1][1] >= stop - _tolerance(stop)
    schedule = access_schedule(passes, start, stop, float(slew_s), final_visible)
    bounds = [float(t) for pair in zip(schedule.starts, schedule.ends) for t in pair]
    edges = [start, *bounds, stop]
    segments = []
    for phase, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        if not b > a:
            continue
        if phase % 2:
            kind = "slew"
        else:
            kind = "station" if schedule.targets[phase // 2] == "station" else "sun"
        if segments and segments[-1]["kind"] == kind:
            segments[-1]["end_s"] = b
        else:
            segments.append({"kind": kind, "start_s": a, "end_s": b})
    return segments


def truth_segments(manifest, config, duration_s):
    """저장된 참값 자료(manifest.json, environment/run.json의 config)에서 구간표를 구한다. 못 구하면 오류다."""
    if open_attitudes(config) != ATTITUDE_KINDS:
        raise ValueError("이 참값의 자세 설정에는 회전·지상국 지향 구간이 없어 «평소 자세 중» 칸만 쓸 수 있습니다.")
    recorded = (manifest.get("attitude") or {}).get("station_visibility")
    if not isinstance(recorded, dict) or "intervals_s" not in recorded or "slew_s" not in recorded:
        raise ValueError("이 참값 자료에는 지상국 통과 구간 기록이 없어 자세 구간표를 만들 수 없습니다. "
                         "참값을 다시 생성하거나 세 칸에 같은 값을 넣으세요.")
    return station_pass_segments(recorded["intervals_s"], recorded["slew_s"], duration_s)


def prepared_settings(settings, manifest, config, duration_s):
    """센서 자료를 만들 때: 잠긴 칸을 검사하고, 세 칸이 다른 생성기가 남으면 참값의 구간표를 붙여 넘긴다."""
    settings = lock_attitudes(settings, open_attitudes(config))
    if uses_attitude_rates(settings):
        settings = SegmentedSettings(settings, truth_segments(manifest, config, duration_s), SOURCE)
    return settings
