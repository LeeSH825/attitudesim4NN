"""작은 TRAIN·VALID 투영에서 센서 선택지별 학습, 복원, 평가를 확인한다."""

import argparse
from concurrent.futures import ThreadPoolExecutor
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
from srcs.training.options import GYRO_MODES, MAG_MODES, nondefault_options
from .compare_options_source import evaluation_source


PROJECT = Path(__file__).resolve().parents[1]
MODES = tuple(product(GYRO_MODES, MAG_MODES))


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
    from srcs.filters.split_gain import load_gain
    from srcs.sensors.calibration import load_sensor
    from stage2_web.stage9_checkpoints import inspect_checkpoint, stage9_models

    torch.set_num_threads(threads)
    run = inspect_checkpoint(folder, identifier=folder.name, web=False)
    sensor, gain = stage9_models(run)
    gyro = torch.linspace(-0.002, 0.004, 240, dtype=torch.float64).reshape(1, 80, 3)
    mag = torch.linspace(-20., 30., 24, dtype=torch.float64).reshape(1, 8, 3)
    with torch.no_grad():
        def output(model):
            return model({"g": gyro, "m": mag})
        direct = load_sensor(run.path)
        for a, b in zip(output(sensor), output(direct), strict=True):
            if a is None or b is None:
                if a is not b:
                    raise ValueError("복원한 센서의 은닉 특징이 다릅니다.")
            else:
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        if gain is not None:
            q = torch.tensor([[1., 0., 0., 0.]], dtype=torch.float64)
            def attitude(model):
                return model(model.initial_state(q), gyro, mag, mag + 1)[1]
            torch.testing.assert_close(attitude(gain), attitude(load_gain(run.path)), rtol=0, atol=0)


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
        if (sources_match and _receipt(folder / "worker.json") == spec and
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
                    config_sha256=sha256_file(checkpoint.parent / "config.json"))
    if result_path.is_file() and receipt.is_file():
        result = _receipt(result_path)
        verified = _receipt(receipt)
        hashes = result.get("output_sha256", {})
        relative = result.get("input")
        segment_file = (folder / (relative if isinstance(relative, str) else "missing") / "segments.json").resolve()
        if (segment_file.is_relative_to(folder / "sources") and segment_file.is_file()
                and verified == dict(expected, segments_sha256=sha256_file(segment_file))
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
    write_json(receipt, dict(expected, segments_sha256=sha256_file(segment_file)))
    return result, False


def smoke(runtime, collection, profile, out, *, train_windows=8, valid_windows=4, threads=2, parallel=1,
          modes=MODES, pretrain_updates=3, rounds=6):
    out, runtime = Path(out).resolve(), Path(runtime).resolve()
    if any(type(n) is not int or n <= 0 for n in (threads, parallel, pretrain_updates, rounds)):
        raise ValueError("스레드, 동시 실행 수, 학습 예산은 양의 정수여야 합니다.")
    if type(valid_windows) is not int or valid_windows < 2:
        raise ValueError("웹 추론 일치 확인을 위해 VALID 창을 두 개 이상 지정하세요.")
    prepared = evaluation_source(runtime, out, collection=collection,
                                 smoke_subset=dict(train_windows=train_windows, valid_windows=valid_windows))
    source = prepared[3]
    if source["validation_windows"] < 2:
        raise ValueError("묶음에 웹 추론 일치 확인용 VALID 창이 두 개 이상 필요합니다.")
    if profile not in source["profiles"]:
        raise ValueError("묶음에 저장된 프로파일을 선택하세요.")
    temp = out / ".tmp"
    temp.mkdir(exist_ok=True)
    env = dict(os.environ, ORBIT_STUDIO_STATE_DIR=str(temp / "state"), TMP=str(temp), TEMP=str(temp),
               TMPDIR=str(temp), OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(threads))
    total = math.ceil(source["train_windows"] / 4) * ((source["window_s"] - 60) // 10)
    budget = min(rounds, total)
    identity = {name: sha256_file(prepared[0] / name) for name in ("manifest.json", "split_lock.json")}
    windows_sha = sha256_file(prepared[0] / "windows.json")

    def one(mode):
        gyro, mag = mode
        options = nondefault_options(dict(gyro_nn=gyro, mag_nn=mag))
        name = f"{gyro}__{mag}"
        base = out / name
        common = dict(profile=profile, features=False, batch=4, threads=threads, cache_mib=128,
                      source_id=collection, source_kind="collection", **options)
        row = dict(gyro_nn=gyro, mag_nn=mag, tasks={})
        parent = None
        for kind in ("sensor", "split"):
            start = monotonic()
            try:
                if kind == "sensor":
                    request = dict(common, name=f"{name} sensor", mode="sensor", pretrain_updates=pretrain_updates)
                else:
                    request = dict(common, name=f"{name} split", mode="frozen", pretrain_updates=None, passes=1,
                                   rounds=budget, warmup=0, validate_every=min(3, budget),
                                   pretrained=str(parent), pretrained_sha256=sha256_file(parent))
                checkpoint, skipped = _train_job(base / kind, request, prepared, parent, env)
                row["tasks"][kind] = dict(state="complete", skipped=skipped, seconds=monotonic() - start,
                                          checkpoint_sha256=sha256_file(checkpoint))
                if kind == "sensor":
                    parent = checkpoint
            except (OSError, KeyError, ValueError, RuntimeError) as exc:
                row["tasks"][kind] = dict(state="failed", seconds=monotonic() - start, error=str(exc))
                row["tasks"][f"eval_{kind}"] = dict(state="blocked", error=f"{kind} 학습 실패")
                if kind == "sensor":
                    for k in ("split", "eval_split"):
                        row["tasks"][k] = dict(state="blocked", error="센서 사전학습 실패")
                break
            start = monotonic()
            try:
                result, skipped = _eval_job(base / f"eval_{kind}", checkpoint, runtime, collection,
                                            valid_windows, threads, env, windows_sha)
                row["tasks"][f"eval_{kind}"] = dict(state="complete", skipped=skipped, seconds=monotonic() - start,
                                                      rms_deg=result["rms_deg"], agreement_max_rad=result["agreement_max_rad"])
            except (OSError, KeyError, ValueError, RuntimeError) as exc:
                row["tasks"][f"eval_{kind}"] = dict(state="failed", seconds=monotonic() - start, error=str(exc))
        return row

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        rows = list(pool.map(one, modes))
    report = dict(profile=profile, code_sha256=code_sha256(), input_sha256=identity,
                  valid_windows=source["validation_windows"], results=rows)
    write_json(out / "smoke.json", report)
    print("gyro_nn     mag_nn     작업         결과       경과(s)    VALID RMS(도)    최대 차이(rad)")
    for row in rows:
        for key, item in row["tasks"].items():
            state = "skipped" if item.get("skipped") else item["state"]
            print(f"{row['gyro_nn']:11} {row['mag_nn']:10} {key:11} {state:9} "
                  f"{item.get('seconds', 0):8.2f}    {item.get('rms_deg', '-')}    {item.get('agreement_max_rad', '-')}",
                  item.get("error", ""))
    return report


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_verify_eval":
        import runpy
        _verify_models(Path(sys.argv[2]), int(sys.argv[3]))
        sys.argv = ["checks.compare_options_eval", *sys.argv[4:]]
        runpy.run_module("checks.compare_options_eval", run_name="__main__")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "collection", "profile", "out"):
        parser.add_argument(f"--{name}", required=True)
    for name, n in (("train-windows", 8), ("valid-windows", 4), ("threads", 2), ("parallel", 1)):
        parser.add_argument(f"--{name}", type=int, default=n)
    report = smoke(**vars(parser.parse_args()))
    return int(any(k["state"] != "complete" for row in report["results"] for k in row["tasks"].values()))


if __name__ == "__main__":
    sys.exit(main())

