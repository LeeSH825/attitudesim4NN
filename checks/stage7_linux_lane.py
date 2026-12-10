"""Run the stage 7 regression groups in fresh interpreters with isolated state."""
import argparse
import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from checks.stage0_runtime import LANE_ROOT, PROJECT, safe_state, sanitize_diagnostic
from checks.stage7_platform import platform_info
from checks.stage7_test_units import NO_USER_MANAGER


# (name, unittest modules, full-only)
GROUPS = [
    ("disturbance", "test_disturbance_config test_disturbance_apply test_disturbance_field test_disturbance_identity "
                    "test_disturbance_web test_disturbance_readers test_disturbance_assets", False),
    ("disturbance-node", "test_disturbance_node_e2e", False),
    ("disturbance-browser", "test_disturbance_browser", True),
    ("comparison", "test_experiment_comparison test_comparison_curves test_disturbance_compare_views", False),
    ("comparison-browser", "test_comparison_browser", True),
    ("batch-management", "test_batch_history test_batch_delete test_batch_web test_batch_scale_history", False),
    ("batch-browser", "test_batch_browser", True),
    ("filter-browser", "test_training_curves_browser test_filter_internals_browser", True),
    ("evaluation", "test_valid_evaluation test_remote_eval_jobs test_remote_eval_cluster test_remote_eval_protocol test_remote_eval_assemble test_filter_internals test_training_curves", False),
    ("evaluation-e2e", "test_remote_eval_e2e test_existing_model_evaluation test_remote_eval_browser", True),
    ("storage", "test_storage_layout test_storage_move test_storage_web test_storage_cluster", False),
    ("storage-e2e", "test_storage_e2e test_storage_browser", True),
    ("web", "test_stage9_groups test_web_publish test_release_web test_dev_stage_labels test_tle_server_settings "
            "test_web_multi_profile test_earth_pointing test_station_contacts test_launcher_login test_batch_scale test_cluster_imports test_large_collections", False),
    ("release", "test_release_launcher test_update_client", False),
    ("stage0", "test_stage0_services test_stage0_cluster", False),
    ("stage1", "test_stage1_cluster_logic test_stage1_cluster_e2e test_cluster_leave_logic test_cluster_rejoin_e2e", False),
    ("stage2", "test_stage2_inventory_logic test_stage2_inventory_e2e", False),
    ("stage3", "test_stage3_transfer_logic test_stage3_transfer_e2e", False),
    ("stage4", "test_stage4_jobs_logic test_stage4_ledger test_stage4_generation test_stage4_ownership_logic "
               "test_stage4_jobs_e2e test_stage4_ownership_e2e", False),
    ("stage6", "test_stage6_operations_logic test_stage6_preflight_logic test_stage6_restore_logic "
               "test_stage6_results_logic test_stage6_placement_logic test_stage6_browser_retry_logic", False),
    ("stage5", "test_stage5_training_logic test_training_readiness", False),
    ("stage7", "test_stage7_linux_logic test_stage7_provider_posix test_stage7_linux_e2e "
               "test_stage7_tools test_stage7_unit_runner_logic test_stage7_two_machine test_stage7_compare", False),
    ("stage8", "test_stage8_single_mode_logic test_stage8_single_mode_e2e", False),
    ("http", "test_experiment_routes test_web_stage3", False),
    ("options", "test_start_modes test_gyro_uncapped test_calibration_math test_calibration_options test_calibration_remote test_experiment_calibration_csv "
                "test_split_context test_split_context_training test_split_context_web test_split_injection "
                "test_injection_training test_web_training_options test_mag_gate test_mag_disturbance_loss "
                "test_mag_gate_web test_compare_options_eval "
                "test_compare_options_smoke test_injection_tools", False),
    ("baseline", "test_stage0_baseline_real", True),
    ("training", "test_stage5_training_e2e", True),
    ("results", "test_stage6_results_e2e test_stage6_restore_e2e test_stage6_update_e2e test_stage6_browser_e2e test_stage8_browser_e2e", True),
]

_CASE = re.compile(r"^(?:\w+) \(([\w.]+)\)")
_SKIPPED = re.compile(r"\.\.\. skipped (.+)$")
_FAILURE = re.compile(r"^(FAIL|ERROR): (\w+) \(([\w.]+)\)", re.M)


def unittest_result(output):
    ran = re.search(r"^Ran (\d+) tests? in [\d.]+s", output, re.M)
    final = re.search(r"^(?:OK|FAILED)(?: \(([^)\n]*)\))?\s*\Z", output, re.M)
    totals = dict(re.findall(r"([\w ]+)=(\d+)", final[1] or "")) if final else {}
    totals = {key.strip(): int(value) for key, value in totals.items()}
    skipped = []
    successes = 0
    current = None
    for line in output.splitlines():
        case = _CASE.match(line)
        if case:
            current = case[1]
        if current and (line == "ok" or line.endswith(" ... ok")):
            successes += 1
            current = None
        match = _SKIPPED.search(line)
        if match:
            try:
                reason = ast.literal_eval(match[1])
            except (SyntaxError, ValueError):
                reason = ""
            skipped.append({"id": current, "reason": reason})
    failed_ids = [identity if identity.endswith("." + method) else identity + "." + method
                  for _, method, identity in _FAILURE.findall(output)]
    count = int(ran[1]) if ran else 0
    failures, errors, skips = (totals.get(key, 0) for key in ("failures", "errors", "skipped"))
    complete = bool(ran and final and (count or skips or errors)
                    and len(skipped) == skips and len(failed_ids) == failures + errors
                    and all(s["id"] and isinstance(s["reason"], str) and s["reason"].strip() for s in skipped))
    # One method can contribute several skipped or failed subtests.
    passed = successes if failures or errors or skips else count
    return dict(run=count, passed=passed, failures=failures, errors=errors,
                skipped=skips, skipped_tests=skipped, failed_ids=failed_ids, complete=complete)


def invoke(arguments, env):
    return subprocess.run([sys.executable, "-B", "-m", *arguments], cwd=PROJECT, env=env,
                          stdin=subprocess.DEVNULL, capture_output=True, encoding="utf8", errors="replace")


def save_output(path, result):
    with path.open("a", encoding="utf8") as log:
        for stream in ("stdout", "stderr"):
            value = getattr(result, stream)
            # Includes URL-safe login/invite/challenge tokens and encoded grants/signatures.
            value = re.sub(r"-----BEGIN [^\n]*PRIVATE KEY-----.*?(?:-----END [^\n]*PRIVATE KEY-----|\Z)",
                           "<private key>", value, flags=re.S)
            value = re.sub(r"[A-Za-z0-9+/=_-]{43,}", "<redacted>", value)
            log.write(f"[{stream}]\n{sanitize_diagnostic(value)}\n")


def run_group(name, command, base, report):
    temp = base / name / "temp"
    temp.mkdir(parents=True)
    state = temp.parent / "state"
    env = {**os.environ, **dict.fromkeys(("TEMP", "TMP", "TMPDIR"), str(temp)),
           "ORBIT_STUDIO_STATE_DIR": str(state), "ORBIT_STUDIO_CLUSTER_MODE": "off",
           "ORBIT_STAGE0_REAL": "1" if name == "baseline" else "0",
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "NO_COLOR": "1",
           "MPLCONFIGDIR": str(temp / "mpl"), "TORCH_HOME": str(temp / "torch")}
    started = time.monotonic()
    output = temp.parent / "output.txt"
    group = {"name": name, "command": ["python", "-B", "-m", *command],
             "output": output.relative_to(PROJECT).as_posix()}
    if name == "http":
        arguments = ["checks.prepare_http_sample", str(state)]
        result = invoke(arguments, env)
        save_output(output, result)
        group["prepare"] = {"command": ["python", "-B", "-m", arguments[0], "$ORBIT_STUDIO_STATE_DIR"],
                            "returncode": result.returncode}
        if result.returncode == 0:
            try:
                summary = json.loads(result.stdout.splitlines()[-1])
                sample = {k: summary[k] for k in ("manifest_sha256", "split_sha256")}
                if all(isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v) for v in sample.values()):
                    report["http_sample"] = sample
            except (IndexError, KeyError, TypeError, ValueError):
                pass
        if result.returncode or "http_sample" not in report:
            group.update(unittest_result(""), returncode=result.returncode or 1, seconds=time.monotonic() - started)
            group["failed_ids"] = ["checks.prepare_http_sample"]
            group["prepare"]["error"] = "sample_generation_failed" if result.returncode else "sample_hashes_missing"
            return group
    result = invoke(command, env)
    save_output(output, result)
    group.update(unittest_result(result.stderr), returncode=result.returncode, seconds=time.monotonic() - started)
    if result.returncode:
        print_failures(name, result.stderr)
    return group


def print_failures(name, output, lines=15):
    """실패한 묶음의 시험 이름과 트레이스백 마지막 줄들을 CI 로그에 남긴다."""
    blocks = re.split(r"^={20,}$", output, flags=re.M)
    for block in blocks:
        block = re.split(r"^-{20,}\nRan \d+ tests? in ", block.strip("\n"), maxsplit=1, flags=re.M)[0]
        head = _FAILURE.match(block)
        if not head:
            continue
        body = block.rstrip("\n").split("\n")
        tail = [line for line in body[1:] if not re.fullmatch(r"-{20,}", line)][-lines:]
        print(f"[{name}] {head[1]}: {head[3]}", *("    " + line for line in tail), sep="\n", flush=True)


def main(argv=None):
    from checks.cluster_harness import report_destination, write_report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", choices=("ci", "full"), required=True)
    parser.add_argument("--require-systemd", action="store_true",
                        help="systemd 사용자 관리자 부재로 시험을 건너뛰면 실패합니다.")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    path = report_destination(args.report)
    started = time.monotonic()
    report = {"set": args.set, "require_systemd": args.require_systemd,
              "platform": None, "groups": [], "passed": False}
    write_report(path, report)
    try:
        safe_state(LANE_ROOT / "run")
        safe_state(os.environ["BSK_SUPPORT_DATA_CACHE"])
        LANE_ROOT.mkdir(parents=True, exist_ok=True)
        base = Path(tempfile.mkdtemp(dir=LANE_ROOT, prefix="run-"))
        report["platform"] = platform_info()
    except (KeyError, OSError, ValueError, ImportError, RuntimeError) as exc:
        report.update(preparation_error=type(exc).__name__, seconds=time.monotonic() - started)
        write_report(path, report)
        return 1
    for name, modules, full_only in GROUPS:
        if full_only and args.set != "full":
            continue
        command = ["unittest", "-v", *["checks." + module for module in modules.split()]]
        group_start = time.monotonic()
        try:
            group = run_group(name, command, base, report)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            group = dict(unittest_result(""), name=name, command=["python", "-B", "-m", *command],
                         returncode=None, launch_error=type(exc).__name__, seconds=time.monotonic() - group_start)
        missing_manager = [s["id"] for s in group["skipped_tests"] if s["reason"] == NO_USER_MANAGER]
        group["ok"] = group["complete"] and group["returncode"] == 0
        if args.require_systemd and missing_manager:
            group.update(ok=False, required_systemd_skips=missing_manager)
            print(f"{name}: {NO_USER_MANAGER} (--require-systemd)", flush=True)
        report["groups"].append(group)
        print(f"{name}: {group['passed']}/{group['run']} passed, {group['skipped']} skipped, "
              f"{group['seconds']:.1f}s, exit {group['returncode']}", flush=True)
        # Keep completed groups visible even if a later interpreter is interrupted.
        write_report(path, report)
    report["passed"] = all(g["ok"] for g in report["groups"])
    report["seconds"] = time.monotonic() - started
    write_report(path, report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
