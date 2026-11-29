"""Child-only observation and fault injection for the distributed training harness."""
from contextlib import contextmanager
from contextvars import ContextVar
import io
import json
import os
from pathlib import Path
import sys
import threading
import time


def read(path):
    return json.loads(path.read_bytes())


def append(path, value):
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


class CountedReader:
    """Count actual nonempty reads, including rereads, on one test-observed handle."""

    def __init__(self, stream, record):
        self.stream, self.record = stream, record
        self.calls = self.size = 0

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def read(self, *args, **kwargs):
        block = self.stream.read(*args, **kwargs)
        if block:
            self.calls += 1
            self.size += len(block)
        return block

    def readinto(self, buffer):
        count = self.stream.readinto(buffer)
        if count:
            self.calls += 1
            self.size += count
        return count

    def finish(self):
        if self.calls:
            self.record(self.calls, self.size)
            self.calls = self.size = 0

    def close(self):
        try:
            self.stream.close()
        finally:
            self.finish()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def copy_reads(root):
    """Observe file content reads separately from projection or TrainingData access."""
    from stage2_web.cluster import cache, cache_validation, provider, transfer
    lock = threading.Lock()
    def save(phase, aid, rel, calls, size):
        with lock:
            append(root / "copy-reads.jsonl", dict(phase=phase, asset_id=aid, path=rel, reads=calls, bytes=size))

    if root.name == "5":
        send = provider._Handler._send_body
        def payload(handler, stream, length, digest, kind, peer, aid):
            frame = sys._getframe(1)
            if kind != "payload" or frame.f_locals.get("item", {}).get("kind") != "dataset":
                return send(handler, stream, length, digest, kind, peer, aid)
            rel = frame.f_locals["row"]["path"]
            reader = CountedReader(stream, lambda n, size: save("provider_payload", aid, rel, n, size))
            try:
                return send(handler, reader, length, digest, kind, peer, aid)
            finally:
                reader.finish()
        provider._Handler._send_body = payload
        return

    scope = ContextVar("observed_copy_reads", default=None)
    open_file = io.open
    def observed_open(file, mode="r", *args, **kwargs):
        stream = open_file(file, mode, *args, **kwargs)
        identify = scope.get()
        if mode == "rb" and identify and isinstance(file, (str, Path)):
            info = identify(Path(file))
            if info:
                return CountedReader(stream, lambda n, size: save(*info, n, size))
        return stream
    io.open = observed_open
    receive = transfer.TransferManager._file
    def received(manager, item, index, spec, path, offset):
        token = scope.set(lambda p: ("received_hash", item["asset_id"], spec["path"]) if p == path else None)
        try:
            return receive(manager, item, index, spec, path, offset)
        finally:
            scope.reset(token)
    transfer.TransferManager._file = received
    verify = cache_validation.verify_tree
    def verified(tree, manifest, lease):
        staged = tree.name == "tree"
        aid = tree.parent.name if staged else tree.name
        objects = tree.parents[2] / "objects" if staged else tree.parent
        def identify(path):
            if path.is_relative_to(tree):
                return "cache_validation", aid, path.relative_to(tree).as_posix()
            if path.is_relative_to(objects):
                parts = path.relative_to(objects).parts
                if len(parts) > 1:
                    return "cache_validation", parts[0], "/".join(parts[1:])
            return None
        token = scope.set(identify)
        try:
            return verify(tree, manifest, lease)
        finally:
            scope.reset(token)
    cache_validation.verify_tree = cache.verify_tree = verified


def generate(directory, cfg, external_states, report):
    from datetime import datetime
    from zipfile import ZipFile
    from checks.test_stage3_noise_only import truth_window
    from srcs.datasets import write_dataset

    data = directory / "data"
    data.mkdir()
    stage = cfg.get("stage3") or {}
    result = {"duration_s": cfg["duration_s"]}
    if stage.get("enabled"):
        epoch = datetime.fromisoformat(cfg["epoch_utc_iso"])
        offset = epoch.toordinal() % 1000
        def truth(left, right):
            arrays = truth_window(left, right)
            for key in ("B_I_uT", "mag_true_B_uT"):
                arrays[key] = arrays[key] + offset
            return arrays
        names = stage.get("profiles") or [v["profile"] for v in stage["sensors"].values()]
        profiles = {name: dict(rng_id=i+1, gyro_asd_deg_s_sqrt_hz=.09, mag_output_rms_uT=.75)
                    for i, name in enumerate(sorted(set(names)))}
        manifest = write_dataset(data / "stage3", truth, cfg["duration_s"], profiles={"profiles": profiles},
                                 window_s=stage["window_s"], seed=stage["seed"], epoch_utc=cfg["epoch_utc_iso"],
                                 window_policy=stage["window_policy"], physical_parent_id="test-" + str(offset))
        result["stage3"] = {"window_s": stage["window_s"], "saved_windows": len(manifest["records"]),
                            "profiles": sorted(profiles)}
    with ZipFile(directory / "results.zip", "w") as z:
        z.write(directory / "configuration.json", "configuration.json")
    return result


def purpose():
    frame = sys._getframe(1)
    while frame:
        name = frame.f_code.co_name
        if name in ("fit_norm", "loss_scales"):
            return "normalization"
        if name in ("validate", "score"):
            return "validation"
        if name == "_validate_data":
            return "input_check"
        frame = frame.f_back
    return "optimization"


def loaders(root, source):
    from srcs.training import TrainingData
    for name in ("window", "_read_window", "acquisition"):
        original = getattr(TrainingData, name)
        def observe(self, window_id, name=name, original=original):
            row = self._records.get(int(window_id), {})
            asset = source.get("asset_id") or self.path.name
            if not source and self._member_roots:
                marker = root / "selected-input.json"
                asset = read(marker)["asset"] if marker.exists() else None
            data = dict(asset_id=asset, member=row.get("source_dataset"), window=row.get("source_window_id", int(window_id)),
                        split=self._splits.get(int(window_id)), purpose=purpose(), entry=name, pid=os.getpid())
            append(root / "access.jsonl", data)
            try:
                result = original(self, window_id)
            except PermissionError:
                append(root / "denied.jsonl", data)
                raise
            if name == "_read_window":
                append(root / "consumed.jsonl", data)
            return result
        setattr(TrainingData, name, observe)


def projections(root):
    from stage2_web import stage9_jobs, stage9_sources
    from stage2_web.cluster import cache_validation

    original = stage9_sources.training_source
    document = cache_validation.collection_document
    @contextmanager
    def tracked(store, kind, key, *, stage=None):
        # Mark the projection before the original code chooses eligible members.
        if isinstance(key, str) and key.startswith("asset:"):
            append(root / "projection.jsonl", {"asset_id": key[6:], "entry": "training_source", "kind": kind})
        with original(store, kind, key, stage=stage) as opened:
            yield opened
    def member_document(*args, **kwargs):
        doc = document(*args, **kwargs)
        frame = sys._getframe(1)
        if frame.f_code.co_name == "training_source":
            aid = frame.f_locals["key"][6:]
            for member in doc["members"]:
                for row in member["windows"]:
                    append(root / "projection.jsonl", dict(asset_id=aid, member=member["id"], window=row["id"],
                           split=member["split"], purpose="projection", entry="training_source"))
                if member["split"] == "TEST" and (root / "remap-test").is_file():
                    member["split"] = "TRAIN"
        return doc
    cache_validation.collection_document = member_document
    stage9_jobs.training_source = stage9_sources.training_source = tracked


def install(root, mode):
    worker = "stage2_web.stage9_worker" in sys.orig_argv
    if not worker:
        if "stage2_web.server" in sys.orig_argv:
            from checks.stage5_privacy import observe_enrollment
            observe_enrollment(root)
        if "stage2_web.server" in sys.orig_argv and root.name in ("3", "5"):
            copy_reads(root)
        if "stage2_web.server" in sys.orig_argv and root.name=="1":
            from checks.stage5_transfer_cases import observe_model_transfers
            observe_model_transfers(root/"model-inspection.jsonl")
        if "stage2_web.runs" in sys.orig_argv and mode == "fast":
            from stage2_web import jobs
            jobs.run_job = generate
        if "stage2_web.server" in sys.orig_argv and root.name == "3":
            projections(root)
            loaders(root, {})
        return
    directory = Path(sys.orig_argv[-1])
    doc = read(directory / "worker.json")
    cfg = doc["request"]
    method = {"sensor":"c2", "raw":"c3", "frozen":"c5" if cfg["features"] else "c4",
              "joint":"c7" if cfg["features"] else "c6"}[cfg["mode"]]
    append(root / "training-starts.jsonl", dict(local_id=directory.name, method=method, pid=os.getpid()))
    loaders(root, doc["source"])
    if (root / ("fail-" + method)).is_file():
        os._exit(74)
    deadline = time.monotonic() + 150
    while (root / ("hold-" + method)).is_file():
        if time.monotonic() > deadline:
            os._exit(75)
        time.sleep(.05)
    if root.name == "3" and (root / "call-guard").is_file():
        from srcs.training import TrainingData
        guard = root / "call-guard"
        guard.unlink()
        try:
            TrainingData(doc["dataset"], cfg["profile"], cache_mib=0).window(5)
        except PermissionError:
            pass
    if mode == "fast":
        from checks.stage5_worker_stub import run
        try:
            run(directory)
        except Exception:
            import traceback
            traceback.print_exc()
            os._exit(1)
        os._exit(0)
