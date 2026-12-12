"""Validate full asset contents before publication and during crash recovery."""
import ast
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import math
import re
import stat
import zipfile

from .artifacts import (ORIGINAL_COLLECTION, ORIGINAL_RUN, SCHEMAS, TEST_ARRAYS, TEST_COLLECTION, TEST_DATASET, TEST_RESULT, TEST_WINDOWS_MANIFEST,
                        is_digest, read_provenance, validate_path)
from . import disturbance_files
from .training_curve import GATE_BUNDLES, gate_artifacts


MAX_FILES = 200_000
MAX_BYTES = 128 << 30
MAX_FILE = 8 << 30
# A collection document keeps every member's windows, about 1.4 KB each: 28 MB for 20,000.
MAX_JSON = MAX_MANIFEST = 64 << 20
MAX_NPY_ENTRIES = 256
MAX_MODEL = 512 << 20
MAX_ARRAY_BYTES = 512 << 20
MAX_NPZ_BYTES = 2 << 30
MAX_NPY_HEADER = 16 << 10
_transfer_stop = ContextVar("transfer_stop", default=None)


class TransferInterrupted(Exception):
    """Unwind through verification without classifying its partial tree as invalid."""


@contextmanager
def cancel_on_stop(event):
    token = _transfer_stop.set(event)
    try:
        check_running()
        yield
    finally:
        _transfer_stop.reset(token)


def check_running():
    event = _transfer_stop.get()
    if event is not None and event.is_set():
        raise TransferInterrupted


class CacheValidationError(ValueError):
    def __init__(self, reason, member_id=None):
        self.reason = reason
        self.member_id = member_id
        super().__init__(reason)


def model_origin(manifest, origin):
    """Bind the original run identifier to the verified checkpoint and completion marker."""
    from .artifacts import validate_model_id
    from .grants import node_id

    try:
        run_id = validate_model_id(origin["run_id"])
        nid = origin["node_id"]
        if not node_id(nid):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise CacheValidationError("protocol_error") from None
    web = run_id.startswith("web_stage9/")
    selected = "pretrain_selected.pt" if manifest["schema"] == "stage9-sensor/1" else "best.pt"
    files = {f["path"]: f for f in manifest["files"]}
    expected = {"config.json", selected}
    if web:
        expected.add("web_result.json")
    if selected == "best.pt":
        if not web and "validation.jsonl" in files:
            expected.add("validation.jsonl")
        for bundle in GATE_BUNDLES:
            if bundle[0] in files:
                expected.update(bundle)
    if files.keys() != expected:
        raise CacheValidationError("protocol_error")
    return dict(node_id=nid, run_id=run_id, web=web, marker=web, sha256=files[selected]["sha256"])


def check_limits(manifest):
    files = manifest["files"]
    if manifest.get("kind") == "original_copy":
        names = {row["path"] for row in files}
        if manifest["schema"] == ORIGINAL_COLLECTION:
            if names not in ({"manifest.json"}, {"manifest.json", "batch.json"}) or not manifest["dependencies"]:
                raise CacheValidationError("missing_dependency")
        elif manifest["schema"] == ORIGINAL_RUN:
            fixed = {"request.json", "configuration.json", "summary.json", "data/manifest.json", "data/attitude.npz",
                     "data/environment/run.json", "data/environment/environment.npz"}
            required = fixed | {"data/stage3/manifest.json", "data/stage3/split_lock.json"}
            if (manifest["dependencies"] or not required <= names or any(
                    not path.startswith("data/stage3/") for path in names - fixed - {"data/wheels.npz"})):
                raise CacheValidationError("unsupported_path")
        else:
            raise CacheValidationError("protocol_error")
    if manifest.get("kind") == "test_windows":
        names = {row["path"] for row in files}
        if manifest["schema"] == TEST_DATASET:
            valid = {"manifest.json", "split_lock.json"} <= names
        else:
            valid = (manifest["schema"] == TEST_COLLECTION and "collection.json" in names
                     and all(path == "collection.json" or path.startswith("members/") for path in names))
        if not valid or manifest["dependencies"]:
            raise CacheValidationError("protocol_error")
    if manifest.get("kind") == "test_evaluation_result":
        names = {row["path"] for row in files}
        if (manifest["schema"] != TEST_RESULT or "result.json" not in names or len(names) < 2
                or set(manifest["dependencies"]) != {"training_result"}
                or any(not re.fullmatch(r"identity/(?:(?:manifest|split_lock|collection)\.json|"
                                        r"members/[^/]+/(?:manifest|split_lock|protocol)\.json)", path)
                       for path in names - {"result.json", f"identity/{TEST_WINDOWS_MANIFEST}"})):
            raise CacheValidationError("protocol_error")
    if manifest.get("kind") == "test_evaluation_arrays":
        if (manifest["schema"] != TEST_ARRAYS or not files or set(manifest["dependencies"]) != {"test_evaluation_result"}
                or any(not re.fullmatch(r"(?:member-(?:0|[1-9][0-9]*)/)?(?:attitude|sensor)\.npz", row["path"])
                       for row in files)):
            raise CacheValidationError("protocol_error")
    if manifest.get("kind") == "evaluation_result":
        names = {row["path"] for row in files}
        if (names not in ({"result.json", "attitude.npz"}, {"result.json", "attitude.npz", "sensor.npz"})
                or set(manifest["dependencies"]) != {"training_result"}):
            raise CacheValidationError("protocol_error")
    if manifest.get("kind") == "training_result" and any(f["bytes"] > MAX_MODEL for f in files):
        raise CacheValidationError("limit_exceeded")
    if manifest.get("kind") == "trajectory" and (len(files) != 1 or files[0]["bytes"] > MAX_ARRAY_BYTES):
        raise CacheValidationError("limit_exceeded")
    if (len(files) > MAX_FILES or sum(row["bytes"] for row in files) > MAX_BYTES
            or any(row["bytes"] > (MAX_JSON if row["path"].lower().endswith(".json") else MAX_FILE)
                   for row in files)):
        raise CacheValidationError("limit_exceeded")


def plain(path):
    """lstat also rejects Windows junctions (including dangling junctions)."""
    check_running()
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise CacheValidationError("unsupported_path")
    return st


def confined(base, relative):
    validate_path(relative)
    current = base
    plain(current)
    for component in relative.split("/"):
        current = current / component
        try:
            plain(current)
        except FileNotFoundError:
            break
    return base / relative


def tree_files(root):
    """Never descend into an uninspected directory."""
    if not stat.S_ISDIR(plain(root).st_mode):
        raise CacheValidationError("unsupported_path")
    todo, files = [root], set()
    while todo:
        for path in todo.pop().iterdir():
            mode = plain(path).st_mode
            if stat.S_ISDIR(mode):
                todo.append(path)
            elif stat.S_ISREG(mode):
                files.add(path.relative_to(root).as_posix())
            else:
                raise CacheValidationError("unsupported_path")
    return files


def file_digest(path):
    with path.open("rb") as stream:
        if _transfer_stop.get() is None:
            return hashlib.file_digest(stream, "sha256").hexdigest()
        digest = hashlib.sha256()
        while True:
            check_running()
            chunk = stream.read(1 << 20)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)


def check_npz(path):
    from numpy.lib import format as npy

    try:
        # ZipFile eagerly reads the whole central directory. Bound it before opening.
        with path.open("rb") as raw:
            end = zipfile._EndRecData(raw)
            if (not end or end[zipfile._ECD_ENTRIES_TOTAL] > MAX_NPY_ENTRIES
                    or end[zipfile._ECD_SIZE] > (1 << 20)):
                raise ValueError
            with zipfile.ZipFile(raw) as archive:
                entries = archive.infolist()
                if (not 0 < len(entries) <= MAX_NPY_ENTRIES
                        or len({entry.filename for entry in entries}) != len(entries)
                        or sum(entry.file_size for entry in entries) > MAX_NPZ_BYTES):
                    raise ValueError
                for entry in entries:
                    if (not entry.filename.endswith(".npy") or entry.is_dir()
                            or entry.file_size > MAX_ARRAY_BYTES + MAX_NPY_HEADER):
                        raise ValueError
                    with archive.open(entry) as stream:
                        version = npy.read_magic(stream)
                        if version not in ((1, 0), (2, 0), (3, 0)):
                            raise ValueError
                        length_bytes = stream.read(2 if version == (1, 0) else 4)
                        length = int.from_bytes(length_bytes, "little")
                        if length > MAX_NPY_HEADER:
                            raise ValueError
                        encoding = "utf-8" if version == (3, 0) else "latin1"
                        header = ast.literal_eval(stream.read(length).decode(encoding).strip())
                        if (not isinstance(header, dict) or header.keys() != {"shape", "fortran_order", "descr"}
                                or type(header["fortran_order"]) is not bool):
                            raise ValueError
                        shape = header["shape"]
                        if not isinstance(shape, tuple) or any(type(n) is not int or n < 0 for n in shape):
                            raise ValueError
                        dtype = npy.descr_to_dtype(header["descr"])
                        size = math.prod(shape) * dtype.itemsize
                        if (dtype.hasobject or len(shape) > 64
                                or size > MAX_ARRAY_BYTES or stream.tell() + size != entry.file_size):
                            raise ValueError
    except (ValueError, TypeError, EOFError, zipfile.BadZipFile, RuntimeError, OverflowError,
            NotImplementedError, RecursionError, SyntaxError):
        raise CacheValidationError("limit_exceeded") from None


def check_trajectory(path):
    """Read only a bounded NPY header and cross-check the exact file length."""
    from numpy.lib import format as npy

    try:
        size = plain(path).st_size
        if size > MAX_ARRAY_BYTES:
            raise ValueError
        with path.open("rb") as stream:
            version = npy.read_magic(stream)
            if version not in ((1, 0), (2, 0), (3, 0)):
                raise ValueError
            width = 2 if version == (1, 0) else 4
            length_bytes = stream.read(width)
            length = int.from_bytes(length_bytes, "little")
            if len(length_bytes) != width or not 0 < length <= MAX_NPY_HEADER:
                raise ValueError
            encoding = "utf8" if version == (3, 0) else "latin1"
            header = ast.literal_eval(stream.read(length).decode(encoding).strip())
            if (not isinstance(header, dict) or set(header) != {"shape", "descr", "fortran_order"}
                    or header["fortran_order"] is not False or header["descr"] != "<f8"):
                raise ValueError
            shape = header["shape"]
            if (not isinstance(shape, tuple) or len(shape) != 2 or any(type(n) is not int for n in shape)
                    or shape[1] != 6 or shape[0] < 2 or stream.tell() + shape[0] * 48 != size):
                raise ValueError
    except (TypeError, ValueError, OverflowError, EOFError, SyntaxError, RecursionError):
        raise CacheValidationError("invalid_trajectory") from None


def _entries(record, optional, disturbed):
    for field in ("truth", "field"):
        if not optional or field in record:
            yield record[field], record.get(field + "_sha256")
    profiles = record.get("profiles", {}) if optional else record["profiles"]
    for profile in profiles.values():
        if isinstance(profile, str):
            yield profile, None
        else:
            yield profile["path"], profile.get("sha256")
    if disturbed and not optional:
        yield from disturbance_files.window_entries(record)


def _check_entries(record, hashes, *, optional=False, disturbed=False):
    names = set()
    for path, expected in _entries(record, optional, disturbed):
        validate_path(path)
        if (path not in hashes or path in names or not path.lower().endswith(".npz")
                or path.lower().startswith("orbit_export/")):
            raise CacheValidationError("unsupported_path")
        if expected is not None and expected != hashes[path]:
            raise CacheValidationError("source_mismatch")
        names.add(path)
    return names


def _dataset(root, doc, hashes, schema, *, full=False):
    if schema not in SCHEMAS["dataset"] or doc.get("schema") != schema or doc.get("status") != "READY":
        raise CacheValidationError("protocol_error")
    disturbed = "disturbances" in doc
    if disturbed:
        path, digest = disturbance_files.summary_entry(doc)
        if hashes.get(path) != digest:
            raise CacheValidationError("source_mismatch")
    for field, name in (("split_sha256", "split_lock.json"), ("protocol_sha256", "protocol.json"),
                        ("source_profiles_sha256", "profiles.json")):
        if doc.get(field) is not None and doc[field] != hashes.get(name):
            raise CacheValidationError("split_mismatch" if name == "split_lock.json" else "source_mismatch")
    lock = json.loads((root / "split_lock.json").read_bytes()) if "split_lock.json" in hashes else {}
    locked_test = set(lock.get("test", []))
    if any((r["id"] in locked_test) != (r["split"] == "TEST") for r in doc["records"]):
        raise CacheValidationError("split_mismatch")
    seen = set()
    for record in doc["records"]:
        check_running()
        idx = record["id"]
        if type(idx) is not int or idx < 0:
            raise CacheValidationError("protocol_error")
        if record["split"] == "TEST" and not full:
            withheld = {path for path, _ in _entries(record, True, disturbed)}
            withheld.add(record.get("receipt", f"windows/{idx:04d}/receipt.json"))
            if withheld.intersection(hashes) or any(path.startswith(f"windows/{idx:04d}/") for path in hashes):
                raise CacheValidationError("source_mismatch")
            continue
        guard = record["split"] == "GUARD"
        names = _check_entries(record, hashes, optional=guard, disturbed=disturbed)
        if (not guard and set(record["profiles"]) != set(doc["profile_sigmas"])) or names.intersection(seen):
            raise CacheValidationError("source_mismatch")
        receipt = record.get("receipt", f"windows/{idx:04d}/receipt.json")
        validate_path(receipt)
        if ((disturbed or full) and not guard) or "receipt" in record or "receipt_sha256" in record or receipt in hashes:
            if receipt not in hashes or receipt in seen or receipt in names:
                raise CacheValidationError("unsupported_path")
            if record.get("receipt_sha256") is not None and record["receipt_sha256"] != hashes[receipt]:
                raise CacheValidationError("source_mismatch")
            other = json.loads((root / receipt).read_bytes())
            if (disturbed and not guard and other.get("disturbance") != record["disturbance"]
                    or _check_entries(other, hashes, optional=guard, disturbed=disturbed) != names):
                raise CacheValidationError("source_mismatch")
            seen.add(receipt)
        seen.update(names)
    if full:
        metadata = {"manifest.json", "split_lock.json", "protocol.json", "profiles.json", "generation_source.json"}
        if disturbed:
            metadata.add(disturbance_files.summary_entry(doc)[0])
        if hashes.keys() - metadata != seen:
            raise CacheValidationError("unsupported_path")
        return None
    try:
        provenance = read_provenance((root / "orbit_export/provenance.json").read_bytes())
        return next(iter(provenance["restrictions"]), None)
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return "provenance_missing"


def collection_document(root, expected_id=None, *, filename="manifest.json"):
    doc = json.loads((root / filename).read_bytes())
    key = doc.get("id")
    if (doc.get("schema") != "scenario-collection-v1" or not isinstance(key, str)
            or not re.fullmatch("[0-9a-f]{32}", key) or (expected_id is not None and key != expected_id)):
        raise CacheValidationError("protocol_error")
    return doc


def test_window_entries(doc, member, read, exists):
    """Resolve selected windows and the hashes recorded in both manifest and receipts."""
    if doc.get("schema") not in SCHEMAS["dataset"] or doc.get("status") != "READY":
        raise CacheValidationError("protocol_error")
    disturbed = "disturbances" in doc
    expected = {"manifest.json": None, "split_lock.json": doc.get("split_sha256")}
    for name, field in (("protocol.json", "protocol_sha256"), ("profiles.json", "source_profiles_sha256")):
        if doc.get(field) or exists(name):
            expected[name] = doc.get(field)
    if disturbed:
        name, digest = disturbance_files.summary_entry(doc)
        expected[name] = digest
    records = {}
    for row in doc["records"]:
        idx = row["id"]
        if type(idx) is not int or idx < 0 or idx in records:
            raise CacheValidationError("protocol_error")
        records[idx] = row
    if member is None:
        ids = read("split_lock.json")["test"]
        if set(ids) != {idx for idx, r in records.items() if r["split"] == "TEST"}:
            raise CacheValidationError("split_mismatch")
    else:
        ids = []
        for window in member["windows"]:
            idx = window["id"]
            row = records[idx]
            if (row["split"] == "GUARD" or (doc["schema"] == "bee-profile-data-v2" and row["split"] != "TEST")
                    or (row["start_s"], row["end_s"]) != (window["start_s"], window["end_s"])):
                raise CacheValidationError("split_mismatch")
            ids.append(idx)
    selected = set(ids)
    if len(ids) != len(selected) or any(type(idx) is not int for idx in ids):
        raise CacheValidationError("split_mismatch")
    if member is None and not selected:
        raise CacheValidationError("split_mismatch")
    withheld = set()
    for idx, row in records.items():
        if idx not in selected:
            withheld.update(path.casefold() for path, _ in _entries(row, True, disturbed))
            withheld.add(row.get("receipt", f"windows/{idx:04d}/receipt.json").casefold())
            if disturbed and row.get("disturbance"):
                withheld.update(path.casefold() for path, _ in disturbance_files.window_entries(row))
    if withheld.intersection(path.casefold() for path in expected):
        raise CacheValidationError("unsupported_path")
    def add(path, digest):
        validate_path(path)
        parts = path.casefold().split("/")
        if (path in expected or path.casefold() in withheld or parts[0] == "orbit_export"
                or len(parts) >= 2 and parts[0] == "windows" and parts[1].isdecimal() and int(parts[1]) not in selected):
            raise CacheValidationError("unsupported_path")
        expected[path] = digest
    for idx in ids:
        check_running()
        row = records[idx]
        names = set()
        for path, digest in _entries(row, False, disturbed):
            if not path.lower().endswith(".npz"):
                raise CacheValidationError("unsupported_path")
            add(path, digest)
            names.add(path)
        receipt = validate_path(row.get("receipt", f"windows/{idx:04d}/receipt.json"))
        if not receipt.lower().endswith(".json"):
            raise CacheValidationError("unsupported_path")
        if exists(receipt) or "receipt" in row or "receipt_sha256" in row:
            add(receipt, row.get("receipt_sha256"))
            other = read(receipt)
            arrays = list(_entries(other, False, disturbed))
            if ({p for p, _ in arrays} != names or len(arrays) != len(names)
                    or disturbed and other["disturbance"] != row["disturbance"]):
                raise CacheValidationError("source_mismatch")
            for path, digest in arrays:
                if digest:
                    if expected[path] and expected[path] != digest:
                        raise CacheValidationError("source_mismatch")
                    expected[path] = digest
    return expected


def _test_windows(root, schema, hashes):
    expected = {}
    def add_member(prefix, member):
        def read(name):
            if prefix + name not in hashes:
                raise CacheValidationError("source_mismatch")
            return json.loads((root / (prefix + name)).read_bytes())
        files = test_window_entries(read("manifest.json"), member, read, lambda name: prefix + name in hashes)
        if member is not None:
            for name, field in (("manifest.json", "manifest_sha256"), ("split_lock.json", "split_sha256"),
                                ("protocol.json", "protocol_sha256")):
                if (name == "manifest.json" or member.get(field) is not None) and hashes.get(prefix + name) != member[field]:
                    raise CacheValidationError("source_mismatch")
        expected.update((prefix + name, digest) for name, digest in files.items())
    if schema == TEST_DATASET:
        add_member("", None)
    else:
        doc = collection_document(root, filename="collection.json")
        seen = set()
        test_members = set()
        expected["collection.json"] = None
        for member in doc["members"]:
            key = validate_path(member["id"])
            if "/" in key or key.casefold() in seen:
                raise CacheValidationError("unsupported_path")
            seen.add(key.casefold())
            if member["split"] == "TEST":
                test_members.add(key)
                add_member(f"members/{key}/", member)
        if not any(m["windows"] for m in doc["members"] if m["split"] == "TEST"):
            raise CacheValidationError("split_mismatch")
        if {p.name for p in (root / "members").iterdir()} != test_members:
            raise CacheValidationError("unsupported_path")
    if expected.keys() != hashes.keys() or any(d is not None and d != hashes[name] for name, d in expected.items()):
        raise CacheValidationError("source_mismatch")


def test_output_hashes(doc):
    if (doc.get("state") != "complete" or doc.get("split") != "TEST"
            or doc.get("source_kind") not in ("dataset", "collection") or not doc.get("members")):
        raise CacheValidationError("source_mismatch")
    outputs = {}
    for index, member in enumerate(doc["members"]):
        folder = "." if doc["source_kind"] == "dataset" else f"member-{index}"
        arrays = member["output_sha256"]
        if (member.get("directory") != folder or (folder == "." and index != 0)
                or not isinstance(arrays, dict) or not all(is_digest(digest) for digest in arrays.values())
                or set(arrays) not in ({"attitude.npz"}, {"attitude.npz", "sensor.npz"})):
            raise CacheValidationError("source_mismatch")
        if len(doc["members"]) == 1 and any(k in doc and doc[k] != member[k] for k in ("directory", "output_sha256")):
            raise CacheValidationError("source_mismatch")
        outputs.update((name if folder == "." else f"{folder}/{name}", digest) for name, digest in arrays.items())
    return outputs


def check_test_result(doc, hashes):
    from .grants import node_id
    if (not isinstance(doc.get("id"), str) or not re.fullmatch("[0-9a-f]{32}", doc["id"])
            or not isinstance(doc.get("evaluated_by"), dict) or not node_id(doc["evaluated_by"].get("node_id"))
            or type(doc.get("windows")) is not int or doc["windows"] < 1
            or not all(is_digest(doc.get(key)) for key in ("manifest_sha256", "checkpoint_sha256"))):
        raise CacheValidationError("source_mismatch")
    for key in ("rms_deg", "split_rms_deg", "mekf_rms_deg"):
        value = doc.get(key)
        if key != "rms_deg" and value is None:
            continue
        if type(value) not in (int, float) or not 0 <= value < math.inf:
            raise CacheValidationError("source_mismatch")
    test_output_hashes(doc)
    names = hashes.keys() - {f"identity/{TEST_WINDOWS_MANIFEST}"}
    if doc["source_kind"] == "dataset":
        valid = names == {"result.json", "identity/manifest.json", "identity/split_lock.json"}
    else:
        valid = ("identity/collection.json" in names and "result.json" in names
                 and all(path.startswith("identity/members/") for path in names - {"result.json", "identity/collection.json"})
                 and any(path.endswith("/manifest.json") for path in names))
    if not valid:
        raise CacheValidationError("source_mismatch")


def evaluation_source(config):
    data, source = config.get("dataset"), config.get("training_source")
    from srcs.training.options import RECORDED_STARTS, SCALE_FIELDS

    expected = dict(fingerprint=source.get("fingerprint") if isinstance(source, dict) else None,
                    manifest_sha256=data.get("manifest_sha256") if isinstance(data, dict) else None,
                    split_sha256=data.get("split_sha256") if isinstance(data, dict) else None)
    expected.update({key: config[key] for key in SCALE_FIELDS if key in config})
    if config.get("start") in RECORDED_STARTS:
        expected.update(start=config["start"], initial_state=config["initial_state"],
                        mode="split" if "sensor_nn" in config else "sensor")
    return expected


def check_evaluation_source(doc, expected):
    from .artifacts import is_digest
    from ..model_evaluation import matches_recorded_start

    if not matches_recorded_start(doc, expected):
        raise CacheValidationError("source_mismatch")
    for key in ("fingerprint", "manifest_sha256", "split_sha256"):
        if not is_digest(doc.get(key)) or doc[key] != expected.get(key):
            raise CacheValidationError("source_mismatch")


def check_evaluation_result(doc, hashes):
    arrays = {key: digest for key, digest in hashes.items() if key != "result.json"}
    if ("result.json" not in hashes or set(arrays) not in ({"attitude.npz"}, {"attitude.npz", "sensor.npz"})
            or not isinstance(doc, dict) or doc.get("state") != "complete" or doc.get("output_sha256") != arrays):
        raise CacheValidationError("source_mismatch")


def verify_tree(root, manifest, lease):
    check_limits(manifest)
    files = manifest["files"]
    hashes = {row["path"]: row["sha256"] for row in files}
    if tree_files(root) != hashes.keys() or (manifest["kind"] in ("dataset", "collection") and "manifest.json" not in hashes):
        raise CacheValidationError("unsupported_path")
    signatures = []
    for row in files:
        path = root / row["path"]
        st = plain(path)
        if st.st_size != row["bytes"] or file_digest(path) != row["sha256"]:
            raise CacheValidationError("hash_mismatch")
        if path.suffix.lower() == ".npz":
            check_npz(path)
        current = plain(path)
        if (current.st_size, current.st_mtime_ns, current.st_ino) != (st.st_size, st.st_mtime_ns, st.st_ino):
            raise CacheValidationError("hash_mismatch")
        signatures.append((row["path"], st.st_size, st.st_mtime_ns))
    restriction = None
    try:
        deps = manifest["dependencies"]
        if manifest["kind"] == "trajectory" and not deps and set(hashes) == {"trajectory.npy"}:
            check_trajectory(root / "trajectory.npy")
        elif manifest["kind"] == "training_result" and not deps:
            selected = "pretrain_selected.pt" if manifest["schema"] == "stage9-sensor/1" else "best.pt"
            expected = {"config.json", selected}
            if "config.json" not in hashes:
                raise CacheValidationError("protocol_error")
            cfg = json.loads((root / "config.json").read_bytes())
            try:
                gates = gate_artifacts(cfg)
            except ValueError:
                raise CacheValidationError("hash_mismatch") from None
            for bundle, digest in gates.items():
                if selected != "best.pt" or digest != hashes.get(bundle[0]):
                    raise CacheValidationError("hash_mismatch")
                expected.update(bundle)
            if selected == "best.pt" and "validation.jsonl" in hashes and "web_result.json" not in hashes:
                expected.add("validation.jsonl")
            if set(hashes) not in (expected, expected | {"web_result.json"}):
                raise CacheValidationError("protocol_error")
            for name in hashes:
                if name.endswith(".json") and not isinstance(json.loads((root / name).read_bytes()), dict):
                    raise CacheValidationError("protocol_error")
        elif manifest["kind"] == "evaluation_result" and set(deps) == {"training_result"}:
            doc = json.loads((root / "result.json").read_bytes())
            check_evaluation_result(doc, hashes)
            with lease(deps["training_result"], "training_result") as (folder, model, _):
                check_evaluation_source(doc, evaluation_source(json.loads((folder / "config.json").read_bytes())))
                if doc.get("checkpoint_sha256") != model["origin"]["sha256"]:
                    raise CacheValidationError("source_mismatch")
        elif manifest["schema"] == ORIGINAL_RUN and manifest["kind"] == "original_copy":
            prefix = "data/stage3/"
            folder = root / prefix
            raw = json.loads((folder / "manifest.json").read_bytes())
            _dataset(folder, raw, {p[len(prefix):]: h for p, h in hashes.items() if p.startswith(prefix)},
                     raw["schema"], full=True)
            parent = json.loads((root / "data/manifest.json").read_bytes())
            if ("wheels" in parent) != ("data/wheels.npz" in hashes):
                raise CacheValidationError("source_mismatch")
            if raw.get("source_manifest_sha256") and raw["source_manifest_sha256"] != hashes["data/manifest.json"]:
                raise CacheValidationError("source_mismatch")
            environment = json.loads((root / "data/environment/run.json").read_bytes())
            if environment.get("environment_npz_sha256", hashes["data/environment/environment.npz"]) != hashes["data/environment/environment.npz"]:
                raise CacheValidationError("source_mismatch")
        elif manifest["kind"] == "dataset" and not deps:
            restriction = _dataset(root, json.loads((root / "manifest.json").read_bytes()), hashes, manifest["schema"])
        elif manifest["kind"] == "test_windows":
            _test_windows(root, manifest["schema"], hashes)
        elif manifest["kind"] == "test_evaluation_result":
            doc = json.loads((root / "result.json").read_bytes())
            check_test_result(doc, hashes)
            with lease(deps["training_result"], "training_result") as (_, model, _):
                if doc.get("checkpoint_sha256") != model["origin"]["sha256"]:
                    raise CacheValidationError("source_mismatch")
        elif manifest["kind"] == "test_evaluation_arrays":
            with lease(deps["test_evaluation_result"], "test_evaluation_result") as (folder, _, _):
                doc = json.loads((folder / "result.json").read_bytes())
                if test_output_hashes(doc) != hashes:
                    raise CacheValidationError("source_mismatch")
        elif manifest["kind"] == "collection" or manifest["schema"] == ORIGINAL_COLLECTION:
            original = manifest["schema"] == ORIGINAL_COLLECTION
            doc = collection_document(root)
            if original and ("source_batch_id" in doc) != ("batch.json" in hashes):
                raise CacheValidationError("source_mismatch")
            if original and "batch.json" in hashes:
                batch = json.loads((root / "batch.json").read_bytes())
                if ("cluster" in batch or batch.get("status") != "done" or batch.get("id") != doc["source_batch_id"]
                        or batch.get("collection_id") != doc["id"]):
                    raise CacheValidationError("source_mismatch")
            members = [m for m in doc["members"] if original or m["split"] != "TEST"]
            if not deps or len(members) != len(deps) or {m["id"] for m in members} != deps.keys():
                raise CacheValidationError("missing_dependency")
            for member in members:
                name = member["id"]
                validate_path(name)
                if "/" in name:
                    raise CacheValidationError("unsupported_path")
                try:
                    with lease(deps[name], "original_copy" if original else "dataset") as (member_root, _, subdeps):
                        if original:
                            if subdeps:
                                raise CacheValidationError("missing_dependency", name)
                            member_root = confined(member_root, "data/stage3")
                        for key, path in (("manifest_sha256", "manifest.json"), ("protocol_sha256", "protocol.json"),
                                          ("split_sha256", "split_lock.json")):
                            if key != "manifest_sha256" and member.get(key) is None:
                                continue
                            target = confined(member_root, path)
                            if not target.is_file() or file_digest(target) != member[key]:
                                reason = "split_mismatch" if key == "split_sha256" else "source_mismatch"
                                raise CacheValidationError(reason, name)
                except FileNotFoundError:
                    raise CacheValidationError("missing_dependency", name) from None
        else:
            raise CacheValidationError("unsupported_kind")
    except CacheValidationError:
        raise
    except disturbance_files.InvalidDisturbanceRecord:
        raise CacheValidationError("source_mismatch") from None
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, RecursionError):
        raise CacheValidationError("protocol_error") from None
    return signatures, restriction
