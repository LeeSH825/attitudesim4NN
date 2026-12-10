"""작은 TRAIN·VALID 투영에서 센서 선택지별 학습, 복원, 평가를 확인한다."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from itertools import product
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from srcs.datasets.metadata import sha256_file, write_json
from srcs.training.artifacts import code_sha256
from srcs.training.options import FEATURE_SOURCES, GYRO_MODES, INJECTIONS, MAG_MODES, diagnostic_reason, nondefault_options
from .compare_options_source import comparison_layout, evaluation_source


PROJECT = Path(__file__).resolve().parents[1]
MODES = tuple(product(GYRO_MODES, MAG_MODES))
FEATURE_CASES = (
    *(("legacy", [source], "none", "legacy") for source in FEATURE_SOURCES),
    ("legacy", list(FEATURE_SOURCES), "none", "legacy"),
    ("legacy", ["hidden", "calibrator"], "batch_roll", "legacy"),
    ("legacy", ["hidden"], "none", "spread"),
    ("affine", ["hidden"], "none", "legacy"),
    ("affine", ["hidden", "calibrator", "window", "physical"], "none", "legacy"),
)


def _read(path):
    return json.loads(path.read_bytes())


def _receipt(path):
    try:
        value = _read(path)
        return value if isinstance(value, dict) else {}
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        return {}


def _rename_incomplete(folder):
    if folder.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        folder.rename(folder.with_name(f".{folder.name}.incomplete-{stamp}"))
    folder.mkdir(parents=True)


def _execute(folder, module, args, env):
    cmd = [sys.executable, "-B", "-m", module, *map(str, args)]
    with (folder / "run.log").open("wb") as log:
        code = subprocess.run(cmd, cwd=PROJECT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                              stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode
    if code:
        error = folder / "error.json"
        reason = _read(error)["error"] if error.is_file() else f"프로세스 종료 코드 {code}"
        raise ValueError(f"{reason} ({folder / 'run.log'})")


def _verify_models(folder, threads):
    import torch
    from checks.compare_default_training import compare_values
    from srcs.filters.split_gain import load_gain
    from srcs.sensors.calibration import load_sensor
    from srcs.training.gain import _advance, _sensor_outputs
    from stage2_web.stage9_checkpoints import inspect_checkpoint, stage9_models

    torch.set_num_threads(threads)
    run = inspect_checkpoint(folder, identifier=folder.name, web=False)
    reason = diagnostic_reason(run.options)
    if reason:
        try:
            stage9_models(run)
        except ValueError as exc:
            if reason not in str(exc):
                raise ValueError("웹에서 진단용 실행의 거부 이유가 누락됐습니다.") from exc
        else:
            raise ValueError("웹에서 진단용 실행을 일반 모델로 열었습니다.")
    sensor, gain = stage9_models(run, allow_diagnostic=bool(reason))
    seconds = 33 if run.options.get("injection") == "attention" else 8
    gyro = torch.linspace(-0.002, 0.004, 2 * seconds * 10 * 3, dtype=torch.float64).reshape(2, seconds * 10, 3)
    mag = torch.linspace(-20., 30., 2 * seconds * 3, dtype=torch.float64).reshape(2, seconds, 3)
    with torch.no_grad():
        direct = load_sensor(run.path)
        packet = {"g": gyro, "m": mag}
        compare_values(sensor(packet), direct(packet), "복원된 센서 출력")
        if gain is not None:
            q = torch.tensor([[1., 0., 0., 0.]], dtype=torch.float64).expand(2, -1)
            inputs = dict(g=gyro, m=mag, BI=mag + 1, mag_dt_s=torch.ones_like(mag[..., 0]), active_start=0)
            labels = dict(gyro=gyro + 0.001, mag=mag - 0.1)

            def attitude(model, calibration):
                outputs = _sensor_outputs(model, calibration, inputs)
                _, posterior, records = _advance(model, model.initial_state(q), inputs, outputs,
                                                  labels=labels, trace=True)
                return (posterior, *(r[key] for r in records for key in ("projected_gyro", "projected_mag")))

            restored = load_gain(run.path, allow_diagnostic=bool(reason))
            compare_values(attitude(gain, sensor), attitude(restored, direct), "복원된 자세와 투영 특징")


def _train_job(folder, request, prepared, dependency, env):
    data, roots, _, source = prepared
    file = "pretrain_selected.pt" if dependency is None else "best.pt"
    model = folder / "model"
    result = folder / "result.json"
    spec = dict(source=source, request=request, dataset=str(data), member_roots=roots, output=str(model),
                result_path=str(result), record_checkpoint_sha256=True)
    if dependency:
        spec["pretrained_path"] = str(dependency)
    if (folder / "worker.json").is_file() and result.is_file() and (model / file).is_file():
        cfg = _receipt(model / "config.json")
        dataset = cfg.get("dataset")
        sources_match = isinstance(dataset, dict) and all(dataset.get(key) == sha256_file(data / name)
                           for key, name in (("manifest_sha256", "manifest.json"), ("split_sha256", "split_lock.json")))
        if (sources_match and cfg.get("code_sha256") == code_sha256() and _receipt(folder / "worker.json") == spec and
                _receipt(result).get("checkpoint_sha256") == sha256_file(model / file)):
            return model / file, True
    _rename_incomplete(folder)
    write_json(folder / "worker.json", spec)
    _execute(folder, "stage2_web.stage9_worker", [folder], env)
    if _read(result)["checkpoint_sha256"] != sha256_file(model / file):
        raise ValueError("워커가 선택한 체크포인트의 SHA-256이 다릅니다.")
    return model / file, False


def _eval_job(folder, checkpoint, runtime, collection, nv, threads, env, windows_sha):
    digest = sha256_file(checkpoint)
    result_path = folder / f"{checkpoint.parent.name}-{digest[:12]}" / "result.json"
    receipt = folder / "verified.json"
    expected = dict(checkpoint_sha256=digest, max_windows=nv, windows_sha256=windows_sha,
                    inference_code_sha256=code_sha256(),
                    verification_code={name: sha256_file(PROJECT / name) for name in (
                        "checks/compare_default_training.py", "checks/compare_options_eval.py", "checks/compare_options_smoke.py",
                        "checks/compare_options_segments.py", "checks/compare_options_source.py",
                        "stage2_web/stage9_checkpoints.py", "stage2_web/valid_evaluation.py")},
                    config_sha256=sha256_file(checkpoint.parent / "config.json"))
    if result_path.is_file() and receipt.is_file():
        result = _receipt(result_path)
        verified = _receipt(receipt)
        hashes = result.get("output_sha256", {})
        relative = result.get("input")
        segment_file = (folder / (relative if isinstance(relative, str) else "missing") / "segments.json").resolve()
        if (segment_file.is_relative_to(folder / "sources") and segment_file.is_file()
                and verified == dict(expected, segments_sha256=sha256_file(segment_file),
                                     result_sha256=sha256_file(result_path))
                and result.get("state") == "complete" and result.get("checkpoint_sha256") == digest
                and isinstance(hashes, dict) and hashes.keys() == {"attitude.npz", "sensor.npz"} and
                all((result_path.parent / key).is_file() and sha256_file(result_path.parent / key) == val
                    for key, val in hashes.items())):
            return result, True
    _rename_incomplete(folder)
    _execute(folder, "checks.compare_options_smoke", ["_verify_eval", checkpoint.parent, threads, "eval",
             "--runtime", runtime, "--collection", collection, "--out", folder, "--max-windows", nv,
             "--threads", threads, checkpoint.parent], env)
    result = _read(result_path)
    if result["state"] != "complete" or result["checkpoint_sha256"] != digest:
        raise ValueError("평가 결과의 체크포인트를 확인하세요.")
    segment_file = folder / result["input"] / "segments.json"
    write_json(receipt, dict(expected, segments_sha256=sha256_file(segment_file), result_sha256=sha256_file(result_path)))
    return result, False


def write_report(out, report):
    write_json(out / "smoke.json", report)
    with (out / "smoke.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("경우", "작업", "상태", "건너뜀", "경과(초)", "VALID RMS(도)", "웹 경로 최대 차이(rad)", "사유"))
        for row in report["results"]:
            for key, task in row["tasks"].items():
                reason = task.get("agreement_skip_reason")
                writer.writerow((row["case"], key, task["state"], task.get("skipped", False),
                                 task.get("seconds"), task.get("rms_deg"),
                                 "해당 없음" if reason else task.get("agreement_max_rad"), reason or task.get("error")))


def smoke(runtime, collection, profile, out, *, train_windows=8, valid_windows=4, threads=2, parallel=1,
          modes=MODES, pretrain_updates=3, rounds=6, suite="calibration"):
    out, runtime = Path(out).resolve(), Path(runtime).resolve()
    if any(type(n) is not int or n <= 0 for n in (threads, parallel, pretrain_updates, rounds)):
        raise ValueError("스레드, 동시 실행 수, 학습 예산은 양의 정수여야 합니다.")
    if type(valid_windows) is not int or valid_windows < 2:
        raise ValueError("웹 추론 일치 확인을 위해 VALID 창을 두 개 이상 지정하세요.")
    if suite not in ("calibration", "features", "injection"):
        raise ValueError("실행 확인 묶음은 calibration, features 또는 injection이어야 합니다.")
    layout = comparison_layout(runtime)
    prepared = evaluation_source(layout, out, collection=collection,
                                 smoke_subset=dict(train_windows=train_windows, valid_windows=valid_windows))
    source = prepared[3]
    if source["validation_windows"] < 2:
        raise ValueError("묶음에 웹 추론 일치 확인용 VALID 창이 두 개 이상 필요합니다.")
    if profile not in source["profiles"]:
        raise ValueError("묶음에 저장된 프로파일을 선택하세요.")
    temp = out / ".tmp"
    temp.mkdir(exist_ok=True)
    env = dict(layout.worker_env(), ORBIT_STUDIO_STATE_DIR=str(temp / "state"), TMP=str(temp), TEMP=str(temp),
               TMPDIR=str(temp), OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(threads))
    total = math.ceil(source["train_windows"] / 4) * ((source["window_s"] - 60) // 10)
    budget = min(rounds, total)
    identity = {name: sha256_file(prepared[0] / name) for name in ("manifest.json", "split_lock.json")}
    windows_sha = sha256_file(prepared[0] / "windows.json")

    common = dict(profile=profile, batch=4, threads=threads, cache_mib=128,
                  source_id=collection, source_kind="collection")

    def run_job(base, row, kind, options, *, parent=None, features=False):
        tasks = row["tasks"]
        start = monotonic()
        try:
            request = dict(common, **nondefault_options(options, features=features),
                           name=f"{row['case']} {kind}", features=features)
            if kind == "sensor":
                request.update(mode="sensor", pretrain_updates=pretrain_updates)
            elif parent is None:
                for key in ("split", "eval_split"):
                    tasks[key] = dict(state="blocked", error="센서 사전학습 실패")
                return None
            else:
                request.update(mode="frozen", pretrain_updates=None, passes=1, rounds=budget,
                               warmup=0, validate_every=min(3, budget), pretrained=str(parent),
                               pretrained_sha256=sha256_file(parent))
            checkpoint, skipped = _train_job(base / kind, request, prepared, parent, env)
            tasks[kind] = dict(state="complete", skipped=skipped, seconds=monotonic() - start,
                               checkpoint_sha256=sha256_file(checkpoint))
        except (OSError, KeyError, ValueError, RuntimeError) as exc:
            tasks[kind] = dict(state="failed", seconds=monotonic() - start, error=str(exc))
            tasks[f"eval_{kind}"] = dict(state="blocked", error=f"{kind} 학습 실패")
            return None
        start = monotonic()
        try:
            result, skipped = _eval_job(base / f"eval_{kind}", checkpoint, runtime, collection,
                                        valid_windows, threads, env, windows_sha)
            measured = dict(state="complete", skipped=skipped, seconds=monotonic() - start,
                            rms_deg=result["rms_deg"], agreement_max_rad=result["agreement_max_rad"])
            if result.get("agreement_skip_reason"):
                measured["agreement_skip_reason"] = result["agreement_skip_reason"]
            tasks[f"eval_{kind}"] = measured
        except (OSError, KeyError, ValueError, RuntimeError) as exc:
            tasks[f"eval_{kind}"] = dict(state="failed", seconds=monotonic() - start, error=str(exc))
        return checkpoint

    def calibration(mode):
        gyro, mag = mode
        name = f"{gyro}__{mag}"
        options = dict(gyro_nn=gyro, mag_nn=mag)
        row = dict(options, case=name, tasks={})
        parent = run_job(out / name, row, "sensor", options)
        run_job(out / name, row, "split", options, parent=parent)
        return row

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        if suite == "calibration":
            rows = list(pool.map(calibration, modes))
        else:
            rows, parents = [], {}
            for gyro in (("legacy", "affine") if suite == "features" else ("legacy",)):
                name = f"{gyro}__sensor"
                row = dict(case=name, gyro_nn=gyro, mag_nn="legacy", tasks={})
                parents[gyro] = run_job(out / name, row, "sensor", dict(gyro_nn=gyro))
                rows.append(row)

            def feature_case(case):
                gyro, sources, control, norm, injection = case
                name = "__".join((gyro, "+".join(sources), control, norm))
                options = dict(gyro_nn=gyro, feature_sources=sources, feature_control=control, feature_norm=norm)
                if suite == "injection":
                    name += "__" + injection
                    options["injection"] = injection
                row = dict(options, case=name, mag_nn="legacy", tasks={})
                run_job(out / name, row, "split", options, parent=parents[gyro], features=True)
                return row

            if suite == "features":
                cases = ((*case, "film") for case in FEATURE_CASES)
            else:
                cases = (("legacy", [source], "none", "legacy", injection)
                         for injection in INJECTIONS for source in ("hidden", "oracle_vector"))
            rows.extend(pool.map(feature_case, cases))

    report = dict(profile=profile, suite=suite, code_sha256=code_sha256(), input_sha256=identity,
                  valid_windows=source["validation_windows"], results=rows)
    write_report(out, report)
    print("경우    작업    결과    경과(s)    VALID RMS(도)    웹 경로 최대 차이(rad)")
    for row in rows:
        for key, item in row["tasks"].items():
            state = "skipped" if item.get("skipped") else item["state"]
            delta = "해당 없음" if item.get("agreement_skip_reason") else item.get("agreement_max_rad", "-")
            print(f"{row['case']}    {key:11} {state:9} {item.get('seconds', 0):8.2f}    "
                  f"{item.get('rms_deg', '-')}    {delta}", item.get("error", ""))
    return report


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_verify_eval":
        import runpy
        _verify_models(Path(sys.argv[2]), int(sys.argv[3]))
        sys.argv = ["checks.compare_options_eval", *sys.argv[4:]]
        runpy.run_module("checks.compare_options_eval", run_name="__main__")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("calibration", "features", "injection"), default="calibration",
                        help="보정 모델, 전달 특징 또는 전달 방식의 학습·복원·평가를 확인합니다.")
    for name in ("runtime", "collection", "profile", "out"):
        parser.add_argument(f"--{name}", required=True)
    for name, n in (("train-windows", 8), ("valid-windows", 4), ("threads", 2), ("parallel", 1)):
        parser.add_argument(f"--{name}", type=int, default=n)
    report = smoke(**vars(parser.parse_args()))
    return int(any(k["state"] != "complete" for row in report["results"] for k in row["tasks"].values()))


if __name__ == "__main__":
    sys.exit(main())

