"""Portable asset manifests and dataset provenance. Importing this module has no I/O side effects."""
from hashlib import sha256
import json
import math
import re

from .ledger import canonical_json


FORMAT = "orbit-studio-asset/1"
PROVENANCE = "orbit-studio-provenance/1"
TEST_DATASET = "orbit-studio-test-windows-dataset/1"
TEST_COLLECTION = "orbit-studio-test-windows-collection/1"
TEST_WINDOWS_MANIFEST = "test_windows.asset.json"
TEST_RESULT = "orbit-studio-test-evaluation/2"
TEST_ARRAYS = "orbit-studio-test-arrays/1"
ORIGINAL_RUN = "orbit-studio-original-run/1"
ORIGINAL_COLLECTION = "orbit-studio-original-collection/1"
EVALUATION_DEPENDENCY = {"evaluation_result": "training_result", "test_evaluation_result": "training_result",
                         "test_evaluation_arrays": "test_evaluation_result"}
EVALUATION_RESULTS = tuple(EVALUATION_DEPENDENCY)
SCHEMAS = {
    "dataset": {"bee-profile-data-v1", "bee-profile-data-v2"},
    "collection": {"scenario-collection-v1"},
    "training_result": {"stage9-sensor/1", "stage9-split/1"},
    "evaluation_result": {"orbit-studio-evaluation/1"},
    "test_windows": {TEST_DATASET, TEST_COLLECTION},
    "original_copy": {ORIGINAL_RUN, ORIGINAL_COLLECTION},
    "test_evaluation_result": {TEST_RESULT},
    "test_evaluation_arrays": {TEST_ARRAYS},
    "training_curve": {"orbit-studio-training-curve/1"},
    "generation_result": {"orbit-studio-generation/1"},
    "trajectory": {"orbit-studio-trajectory-npy/1"},
}
_DIGEST = re.compile("[0-9a-f]{64}")
_COMPONENT = re.compile("[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", re.I | re.ASCII)
_ENVIRONMENT = {"orbit_source", "attitude_model", "magnetic_model", "spacecraft"}
_PROV_FIELDS = {"format", "physical_parent_id", "output_fingerprint", "scenario_id", "spacecraft_tag",
                "satellite_id", "orbit_keys", "epoch_utc", "end_utc", "duration_s", "environment", "restrictions"}


class ChangedDuringScan(RuntimeError):
    """A file signature changed before the scan could publish a consistent result."""


class UnsupportedPath(ValueError):
    pass


def validate_path(path):
    if not isinstance(path, str) or len(path) > 512:
        raise UnsupportedPath("unsupported_path")
    parts = path.split("/")
    if len(parts) == 5 and parts[:3] == ["data", "stage3", "windows"]:
        validate_path("/".join(parts[2:]))
        return path
    if len(parts) == 5 and parts[0] == "members":
        validate_path(parts[1])
        validate_path("/".join(parts[2:]))
        return path
    if len(parts) == 3 and parts[0] == "windows" and re.fullmatch("[0-9]{4}", parts[1]) and parts[2].endswith(".npz"):
        if not parts[2].isascii() and is_gracefo_profile(parts[2][:-4]):
            return path
    if len(parts) > 16 or any(not _COMPONENT.fullmatch(p) or p.endswith(".") or _DEVICE.fullmatch(p) for p in parts):
        raise UnsupportedPath("unsupported_path")
    return path


def is_gracefo_profile(name):
    from srcs.sensors.profiles import GRACEFO_SATELLITES

    return isinstance(name, str) and name in GRACEFO_SATELLITES


def validate_model_id(identifier):
    """A local Stage9Run.id can contain Unicode and spaces; only transmitted file names use validate_path."""
    from srcs.datasets.windows import profile_filename

    if not isinstance(identifier, str) or len(identifier) > 512:
        raise ValueError("invalid_model_id")
    for component in identifier.split("/"):
        profile_filename(component)
    return identifier


def model_run_id(item):
    key = item["local_id"]
    if item.get("scope") == "training":
        if not re.fullmatch("[0-9a-f]{32}", key):
            raise ValueError("invalid_model_id")
        key = "web_stage9/" + key
    return validate_model_id(key)


def is_digest(value):
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


def asset_manifest(kind, schema, files, dependencies=None):
    """Serialize only transferable content identity. Input file enumeration may be unordered."""
    if not isinstance(kind, str) or not isinstance(schema, str) or schema not in SCHEMAS.get(kind, ()):
        raise ValueError("asset_schema")
    dependencies = {} if dependencies is None else dependencies
    if not isinstance(dependencies, dict) or any(not isinstance(k, str) or not k or not is_digest(v)
                                                  for k, v in dependencies.items()):
        raise ValueError("asset_dependencies")
    if not isinstance(files, (tuple, list)) or not files:
        raise ValueError("asset_files")
    names = set()
    for row in files:
        if not isinstance(row, dict) or row.keys() != {"bytes", "path", "sha256"}:
            raise ValueError("asset_files")
        name = validate_path(row["path"]).lower()
        if name in names:
            raise UnsupportedPath("unsupported_path")
        names.add(name)
        if type(row["bytes"]) is not int or row["bytes"] < 0 or not is_digest(row["sha256"]):
            raise ValueError("asset_files")
    return canonical_json({"format": FORMAT, "kind": kind, "schema": schema,
                           "files": sorted(files, key=lambda f: f["path"].encode("utf-8")),
                           "dependencies": dependencies})


def _read_document(data):
    if not isinstance(data, bytes):
        raise ValueError("expected_bytes")
    try:
        return json.loads(data)
    except RecursionError:
        raise ValueError("invalid_document") from None


def read_asset_manifest(data: bytes, expected_asset_id=None):
    doc = _read_document(data)
    if (not isinstance(doc, dict) or doc.keys() != {"format", "schema", "kind", "files", "dependencies"}
            or doc["format"] != FORMAT or not isinstance(doc["dependencies"], dict)
            or asset_manifest(doc["kind"], doc["schema"], doc["files"], doc["dependencies"]) != data):
        raise ValueError("invalid_asset_manifest")
    if expected_asset_id is not None and sha256(data).hexdigest() != expected_asset_id:
        raise ValueError("asset_id_mismatch")
    return doc


def _duration(value):
    if type(value) is int:
        return value
    if type(value) is float and math.isfinite(value):
        return int(value) if value.is_integer() else repr(value)
    raise ValueError("invalid_duration")


def provenance_bytes(root, manifest, lock, source):
    from ..collections import CollectionConflictError, member_origin_fields

    try:
        fields = member_origin_fields(root, manifest, lock, source)
        limits = [] if fields["_origins"] else ["provenance_missing"]
    except CollectionConflictError:
        fields = {}
        limits = ["provenance_conflict"]
    doc = {"format": PROVENANCE, "physical_parent_id": fields.get("source_parent_id"),
           "output_fingerprint": fields.get("output_fingerprint"), "scenario_id": fields.get("scenario_id"),
           "spacecraft_tag": fields.get("spacecraft"), "satellite_id": fields.get("satellite_id"),
           "orbit_keys": fields.get("_orbit_keys", []), "epoch_utc": fields.get("epoch_utc"),
           "end_utc": fields.get("end_utc"), "duration_s": _duration(manifest["duration_s"]),
           "environment": {k: fields.get(k) for k in _ENVIRONMENT}, "restrictions": limits}
    data = canonical_json(doc)
    read_provenance(data)
    return data


def read_provenance(data: bytes):
    doc = _read_document(data)
    if not isinstance(doc, dict) or doc.keys() != _PROV_FIELDS or doc["format"] != PROVENANCE:
        raise ValueError("invalid_provenance")
    env = doc["environment"]
    if not isinstance(env, dict) or env.keys() != _ENVIRONMENT:
        raise ValueError("invalid_provenance")
    for v in (*env.values(), *(doc[k] for k in ("physical_parent_id", "output_fingerprint", "scenario_id",
                                                 "spacecraft_tag", "epoch_utc", "end_utc"))):
        if v is not None and (not isinstance(v, str) or not v):
            raise ValueError("invalid_provenance")
    sat, duration = doc["satellite_id"], doc["duration_s"]
    if (type(sat) not in (str, int, type(None)) or type(duration) not in (str, int)
            or _duration(float(duration) if isinstance(duration, str) else duration) != duration
            or (duration <= 0 if type(duration) is int else float(duration) <= 0) or doc["restrictions"] not in ([], ["provenance_missing"], ["provenance_conflict"])):
        raise ValueError("invalid_provenance")
    tag, parent, output = (doc[k] for k in ("spacecraft_tag", "physical_parent_id", "output_fingerprint"))
    keys = ([f"tag:{tag.casefold()}"] if tag else []) + ([f"norad:{sat}"] if sat is not None else [])
    if (doc["orbit_keys"] != keys or env["spacecraft"] != tag
            or (output is not None and (not output.startswith("output:") or not is_digest(output[7:])))
            or doc["scenario_id"] != (output or (f"parent:{parent}" if parent else None))
            or bool(doc["restrictions"]) == bool(doc["scenario_id"]) or canonical_json(doc) != data):
        raise ValueError("invalid_provenance")
    return doc


def provenance_member_fields(prov):
    """Restore collection grouping fields. Window-level origins still come from the scientific manifest."""
    read_provenance(canonical_json(prov))
    parent, output = prov["physical_parent_id"], prov["output_fingerprint"]
    duration = prov["duration_s"]
    return {"source_parent_id": parent, "scenario_id": prov["scenario_id"], "spacecraft": prov["spacecraft_tag"],
            "satellite_id": prov["satellite_id"], "epoch_utc": prov["epoch_utc"], "end_utc": prov["end_utc"],
            "duration_s": float(duration) if isinstance(duration, str) else duration,
            "_origins": ([f"parent:{parent}"] if parent else []) + ([output] if output else []),
            "_orbit_keys": list(prov["orbit_keys"]), **prov["environment"]}


def scan_item(ctx, scope, local_id):
    """Inspect one explicitly selected item on the background inventory worker."""
    from .artifact_scanners import scan_item as inspect
    return inspect(ctx, scope, local_id)
