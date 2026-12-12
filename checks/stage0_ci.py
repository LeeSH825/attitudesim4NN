"""Validate the test workflow, fetch its model inputs, or stage small failure logs."""

import argparse
import io
import json
import logging
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

from checks.stage0_runtime import PROJECT, safe_state, sanitize_diagnostic

# Default-equivalence tests compare the training options with the code before each option was added.
BASE_COMMITS = ("6f1b968956b153223d6b445e9d7b98bdbc7e91bd", "03731505d395341f4ad4f67a1ebd6623082e3c72",
                "ee8906c5edf0e081a3f668bb440de070b0f14642", "ca685e6b9c317a83474ff25d4e8cea3e3ff0f9a5",
                "584ecf26849dc7e180aa452a839fcd43e4e69ce9", "9ac2fff85c141d617f66dca1a385c5a2d9c3060d",
                "0e1f2d808be2b9ef95d880b0bf28b826126984ca", "274c1764ef61ff0ab989aacc0ddd010c9c4b8456",
                "166a9d90d01e81143a8cf57dd8309a1eb881a76f", "d21b47d8ccf76872853aa9d974cfb250d948844a",
                "1208baca281e2bd5a71e752ed0aba007c15071fb", "026e6cc6be5d30ac85c15729b462e4beb9d100f1",
                "7636ac07b08dd18c6e713fe5f135152e31929991", "7ecc608e710edcac395981d09b9a84e259d89b41",
                "a4dad903c2252c2c952a9cb8e54596d569b5d097")
BATCH_BASE = "584ecf26849dc7e180aa452a839fcd43e4e69ce9"
BATCH_TESTS = "checks.test_batch_history checks.test_batch_delete checks.test_batch_web checks.test_batch_scale_history"
TRAINING_OPTION_MODULES = ("checks.test_start_modes checks.test_gyro_uncapped checks.test_gyro_brossard checks.test_calibration_math checks.test_calibration_options checks.test_calibration_remote "
                           "checks.test_experiment_calibration_csv",
                           "checks.test_split_context checks.test_split_context_training checks.test_split_context_web "
                           "checks.test_split_injection checks.test_injection_training checks.test_web_training_options "
                           "checks.test_mag_gate checks.test_mag_disturbance_loss checks.test_mag_gate_web checks.test_calibration_clean_mag",
                           "checks.test_mag_gate_inputs checks.test_mag_gate_input_training checks.test_mag_gate_pretraining checks.test_mag_gate_settings",
                           "checks.test_rule_gate checks.test_rule_filter checks.test_rule_plan checks.test_rule_gate_tool",
                           "checks.test_trusted_acquisition checks.test_trusted_training",
                           "checks.test_compare_options_eval checks.test_compare_options_smoke checks.test_injection_tools",
                           "checks.test_sensor_timing checks.test_split_timing checks.test_irregular_training checks.test_timing_options checks.test_grid_equivalence checks.test_forced_grid",
                           "checks.test_arrival_timing checks.test_gyro_history checks.test_gracefo_import checks.test_gracefo_extraction",
                           "checks.test_recorded_start_filters checks.test_recorded_start_training checks.test_recorded_start_web checks.test_recorded_start_comparison",
                           "checks.test_gracefo_noise checks.test_gracefo_profiles checks.test_gracefo_replay checks.test_gracefo_synth",
                           "checks.test_gracefo_sim_profiles checks.test_disturbance_sample_times checks.test_gracefo_synth_disturbances",
                           "checks.test_generation_rates checks.test_filter_sample_rates",
                           "checks.test_filter_scales checks.test_gracefo_jobs checks.test_gracefo_pairs checks.test_gracefo_web checks.test_gracefo_test_evaluation checks.test_final_evaluation checks.test_training_partitions")


def check_workflow():
    import yaml

    source = (PROJECT / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    for token in yaml.scan(source):
        if isinstance(token, (yaml.tokens.AnchorToken, yaml.tokens.AliasToken)):
            raise ValueError(f"워크플로 {token.start_mark.line + 1}행에 YAML 앵커 또는 별칭이 있습니다.")
    # BaseLoader preserves the Actions trigger "on" and input strings verbatim.
    workflow = yaml.load(source, Loader=yaml.BaseLoader)
    assert set(workflow["on"]) == {"push", "pull_request", "workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["env"]["PYTHONUTF8"] == "1"
    commands = {
        "fast": ["checks.stage0_ci workflow", "checks.test_dev_stage_labels", "checks.test_tle_server_settings",
                 "checks.stage0_ci support-data",
                 "checks.test_stage9_groups checks.test_web_publish checks.test_release_web checks.test_web_multi_profile "
                 "checks.test_earth_pointing checks.test_station_contacts checks.test_launcher_login checks.test_batch_scale checks.test_cluster_imports checks.test_large_collections",
                 "checks.test_stage0_services checks.test_stage0_cluster",
                 "checks.test_stage1_cluster_logic checks.test_stage1_cluster_e2e checks.test_cluster_leave_logic checks.test_cluster_rejoin_e2e",
                 "checks.test_stage2_inventory_logic checks.test_stage2_inventory_e2e",
                 "checks.test_stage3_transfer_logic checks.test_stage3_transfer_e2e",
                 "checks.test_stage4_jobs_logic checks.test_stage4_generation checks.test_stage4_jobs_e2e checks.test_stage4_ownership_e2e",
                 "checks.test_stage6_operations_logic checks.test_stage6_preflight_logic checks.test_stage6_restore_logic checks.test_stage6_results_logic",
                 "checks.test_storage_layout checks.test_storage_move checks.test_storage_web checks.test_storage_cluster",
                 "checks.stage0_ci batch-base", BATCH_TESTS,
                 "checks.stage0_ci base-copies",
                 "checks.test_disturbance_config checks.test_disturbance_apply checks.test_disturbance_field checks.test_disturbance_identity checks.test_disturbance_web checks.test_disturbance_readers checks.test_disturbance_assets checks.test_disturbance_shape checks.test_disturbance_stats",
                 "checks.test_experiment_comparison checks.test_comparison_curves checks.test_disturbance_compare_views",
                 "checks.test_remote_eval_jobs checks.test_remote_eval_cluster checks.test_remote_eval_protocol",
                 "checks.test_stage8_single_mode_logic", "checks.test_stage5_training_logic", "checks.cluster_harness --mode fast --nodes 1,2,3,5 --scenario all --seed 41"],
        "http-regression": ["checks.stage0_ci support-data", "checks.prepare_http_sample",
                            "checks.test_experiment_routes checks.test_web_stage3"],
        "browser": ["playwright install chromium","checks.stage0_ci support-data","checks.test_batch_browser checks.test_storage_browser checks.test_stage8_browser_e2e", "checks.test_stage6_placement_logic checks.test_stage6_browser_e2e checks.test_stage6_browser_retry_logic",
                    "checks.test_disturbance_browser checks.test_comparison_browser", "checks.stage0_ci base-copies", "checks.test_training_forms_browser checks.test_recorded_start_browser",
                    "checks.test_gracefo_jobs_browser checks.test_gracefo_pairs_browser checks.test_gracefo_web_browser checks.test_gracefo_test_browser checks.test_gracefo_sim_browser", "checks.test_remote_eval_browser"],
        "real-baseline": ["checks.stage0_ci support-data", "checks.stage0_baseline --compare", "checks.test_stage8_single_mode_e2e", "checks.test_storage_e2e", "checks.test_stage5_training_e2e",
                          "checks.stage0_ci base-copies", "checks.test_disturbance_node_e2e", "checks.test_remote_eval_e2e checks.test_existing_model_evaluation", "checks.test_stage6_results_e2e checks.test_stage6_restore_e2e checks.test_stage6_update_e2e"],
        "training-options": ["checks.stage0_ci base-copies", "checks.stage0_ci support-data", *TRAINING_OPTION_MODULES,
                             "checks.test_valid_evaluation checks.test_remote_eval_assemble"],
    }
    assert set(workflow["jobs"]) == set(commands) | {"linux"}
    assert workflow["defaults"]["run"]["shell"] == "pwsh"
    for name, job in workflow["jobs"].items():
        if name == "browser":
            assert job["strategy"]["matrix"]["os"] == ["windows-latest", "ubuntu-latest"]
            assert job["runs-on"] == "${{ matrix.os }}"
        else:
            assert job["runs-on"] == ("ubuntu-latest" if name == "linux" else "windows-latest"), name
        steps = job["steps"]
        assert steps[0]["uses"] == "actions/checkout@v5"
        assert steps[0]["with"]["persist-credentials"] == "false"
        assert steps[1]["uses"] == "actions/setup-python@v6"
        assert steps[1]["with"]["python-version"] == "3.13"
        assert "RUNNER_TEMP" in steps[2]["run"] and "ORBIT_STUDIO_STATE_DIR" in steps[2]["run"]
        deps = "-r requirements-dev.txt" if name == "browser" else "PyYAML==6.0.3"
        if name == "linux":
            assert job["defaults"]["run"]["shell"] == "bash"
            manager = steps[3]["run"]
            for text in ('sudo loginctl enable-linger "$USER"', "/bus", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS",
                         "systemctl --user show-environment", "GITHUB_ENV"):
                assert text in manager, text
            expected = [manager, "pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu",
                        "pip install -r requirements.txt PyYAML==6.0.3", "checks.stage0_ci workflow",
                        "checks.test_dev_stage_labels", "checks.test_tle_server_settings",
                        "checks.stage0_ci support-data", "checks.test_storage_layout checks.test_storage_move checks.test_storage_web checks.test_storage_cluster",
                        "checks.stage0_ci batch-base", BATCH_TESTS,
                        "checks.test_stage8_single_mode_logic", "checks.stage0_ci base-copies",
                        "checks.stage7_linux_lane --set ci --require-systemd --report",
                        commands["fast"][-1]]
        else:
            expected = ["pip install -r requirements.txt " + deps, *commands[name]]
        for command, step in zip(expected, steps[3:-2], strict=True):
            assert command in step["run"], (name, command)
        assert steps[-2]["if"] == "failure()" and "collect-logs" in steps[-2]["run"]
        assert steps[-1]["if"] == "failure()" and steps[-1]["uses"] == "actions/upload-artifact@v6"
    print(f"Validated {len(commands)} Windows jobs and 2 Linux jobs and their ordered steps.")


def base_copies(commits=BASE_COMMITS):
    targets = {commit: PROJECT / ".tmp" / f"base-{commit[:7]}" for commit in commits}
    missing = [commit for commit, target in targets.items() if not target.is_dir()]
    absent = [commit for commit in missing if subprocess.run(
        ["git", "cat-file", "-e", commit + "^{commit}"], cwd=PROJECT, capture_output=True).returncode]
    if absent:
        # A shallow CI checkout holds only the tested commit.
        subprocess.run(["git", "fetch", "--no-tags", "--depth=1", "origin", *absent], cwd=PROJECT, check=True)
    for commit in missing:
        target = targets[commit]
        target.parent.mkdir(exist_ok=True)
        archive = subprocess.run(["git", "archive", "--format=tar", commit], cwd=PROJECT,
                                 stdout=subprocess.PIPE, check=True).stdout
        staging = Path(tempfile.mkdtemp(dir=target.parent, prefix=target.name + "-"))
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(staging, filter="data")
        staging.rename(target)
    for target in targets.values():
        print(f"{target.name}: {sum(path.is_file() for path in target.rglob('*'))} files")


def support_data():
    safe_state(os.environ["BSK_SUPPORT_DATA_CACHE"])
    from Basilisk.utilities.supportDataTools.dataFetcher import DataFile, get_path
    import pooch

    # Pooch's INFO download messages include the absolute cache directory.
    pooch.utils.get_logger().setLevel(logging.WARNING)

    for entry in (DataFile.MagneticFieldData.WMM, DataFile.LocalGravData.GGM03S_J2_only,
                  DataFile.EphemerisData.de430, DataFile.EphemerisData.naif0012,
                  DataFile.EphemerisData.de_403_masses, DataFile.EphemerisData.pck00010):
        size = get_path(entry).stat().st_size
        if not size:
            raise ValueError(f"Empty Basilisk support file: {entry.value}")
        print(f"{entry.value} ({size} bytes)")


def _diagnostic_text(file):
    size = file.stat().st_size
    if file.suffix == ".json":
        if size > 4 * 1024 * 1024:
            return json.dumps({"omitted_bytes": size})
        try:
            document = json.loads(file.read_bytes())
        except (ValueError, UnicodeError):
            return json.dumps({"error": "Incomplete diagnostic JSON", "bytes": size})
        if file.name == "summary.json" and isinstance(document, dict):
            document.pop("preview", None)
            document.pop("attitude_preview", None)
        # Redact string tokens before re-encoding, preserving JSON escaping.
        def redact(value):
            if isinstance(value, str):
                return sanitize_diagnostic(value)
            if isinstance(value, list):
                return [redact(item) for item in value]
            if isinstance(value, dict):
                return {redact(key): redact(item) for key, item in value.items()}
            return value

        content = json.dumps(redact(document), ensure_ascii=False, indent=2)
        return content if len(content.encode("utf-8")) <= 65536 else json.dumps({"omitted_bytes": size})
    with file.open("rb") as stream:
        stream.seek(max(0, size - 65536))
        return sanitize_diagnostic(stream.read().decode("utf-8", errors="replace"))


def collect_logs():
    state = safe_state(os.environ["ORBIT_STUDIO_STATE_DIR"])
    temp = safe_state(os.environ["TEMP"])
    dest = safe_state(Path(os.environ["RUNNER_TEMP"]) / "orbit-diagnostics")
    dest.mkdir()
    allowed = {"worker.log", "error.json", "summary.json", "web_result.json"}
    count = 0
    roots = [state, temp]
    if os.name == "posix" and (PROJECT / ".tmp").is_dir():
        roots.extend((PROJECT / ".tmp" / "stage7-lane").glob("run-*"))
    for root in roots:
        safe_state(root)
        for file in root.rglob("*"):
            if file.name not in allowed or root not in file.resolve().parents or not file.is_file():
                continue
            content = _diagnostic_text(file)
            count += 1
            (dest / f"{count:02d}-{file.name}").write_text(content, encoding="utf-8")
            if count == 64:
                return


if __name__ == "__main__":
    tasks = {"workflow": check_workflow, "support-data": support_data, "base-copies": base_copies,
             "collect-logs": collect_logs, "batch-base": lambda: base_copies([BATCH_BASE])}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tasks)
    tasks[parser.parse_args().task]()
