"""Run collection requests against originals and publish the same split as a local save."""
from contextlib import nullcontext
import re

from srcs.configs.paths import layout_for
from srcs.datasets.collection_split import split_options

from .. import collections
from ..filter_data import saved_file
from ..runs import read_json, write_json
from . import grants, jobs
from .artifact_scanners import _public_error
from .errors import ClusterError


SOURCE_KEYS = ("id", "source", "window_count", "manifest_sha256", "split_sha256")
BATCH_KEYS = ("batch_id", "batch_index", "batch_name")
MEMBER_KEYS = ("id", "label", "split", "window_count", "spacecraft", "attitude_model", "disturbance_windows")
PREVIEW_KEYS = ("ratios", "seed", "group_overlaps", "counts", "groups", "assignments", "can_save",
                "warnings", "preview_token", "split_order", "disturbance_windows_by_split")
ORIGINS = ("workbench", "project", "sample")


def _local_id(value):
    return jobs._id(value) or (isinstance(value, str) and re.fullmatch(r"(?:project|sample)-(?:600|3600)s", value))


def validate(spec):
    params = spec["params"]
    jobs._require(spec["inputs"] == {} and isinstance(params, dict))
    action = params.get("action")
    if action == "list":
        jobs._fields(params, ("action",))
        return
    jobs._require(action in ("preview", "create"))
    required = ("action", "members", "name", "ratios", "seed", "group_overlaps")
    jobs._fields(params, required + (("preview_token",) if action == "create" else ()), ("split_order",))
    jobs._require(isinstance(params["name"], str) and len(params["name"].strip()) <= 100
                  and params.get("split_order", "seeded") in ("seeded", "chronological"))
    if action == "create":
        jobs._require(bool(params["name"].strip()) and grants.is_digest(params["preview_token"]))
    try:
        split_options(params)
    except ValueError as exc:
        raise ClusterError("collection_invalid", error=str(exc)) from None
    members = params["members"]
    jobs._require(isinstance(members, list) and members)
    seen = set()
    for item in members:
        jobs._fields(item, ("origin_node_id", "local_id", "manifest_sha256", "split_sha256"), ("asset_id",))
        if item["origin_node_id"] != spec["target_node_id"] or not _local_id(item["local_id"]):
            raise ClusterError("collection_source_mismatch")
        jobs._require(item["local_id"] not in seen and grants.is_digest(item["manifest_sha256"])
                      and (item["split_sha256"] is None or grants.is_digest(item["split_sha256"]))
                      and ("asset_id" not in item or grants.is_digest(item["asset_id"])))
        seen.add(item["local_id"])


def validate_result(result, action):
    if len(jobs.canonical_bytes(result)) > jobs.MAX_COLLECTION_RESULT_BYTES:
        raise ClusterError("collection_result_too_large", 413)
    required = ("node_id", "local_id")
    if action == "list":
        jobs._fields(result, (*required, "sources"))
        jobs._require(isinstance(result["sources"], list))
        for row in result["sources"]:
            jobs._fields(row, (*SOURCE_KEYS, "origin_node_id"), (*BATCH_KEYS, "label", "asset_id"))
            jobs._require(_local_id(row["id"]) and row["source"] in ORIGINS and jobs._uint(row["window_count"])
                          and row["origin_node_id"] == result["node_id"] and grants.is_digest(row["manifest_sha256"])
                          and (row["split_sha256"] is None or grants.is_digest(row["split_sha256"]))
                          and ("asset_id" not in row or grants.is_digest(row["asset_id"])))
    elif action == "preview":
        jobs._fields(result, (*required, "preview"))
        preview = result["preview"]
        jobs._fields(preview, ("members", *PREVIEW_KEYS[:-1]), PREVIEW_KEYS[-1:])
        jobs._require(grants.is_digest(preview["preview_token"]) and type(preview["can_save"]) is bool
                      and isinstance(preview["members"], list) and isinstance(preview["groups"], list))
        for member in preview["members"]:
            jobs._fields(member, ("id", "split", "window_count"), MEMBER_KEYS)
            jobs._require(_local_id(member["id"]) and member["split"] in collections.SPLITS
                          and jobs._uint(member["window_count"]))
        for group in preview["groups"]:
            jobs._fields(group, ("id", "split", "dataset_ids", "first_utc"))
            jobs._require(isinstance(group["dataset_ids"], list) and all(_local_id(key) for key in group["dataset_ids"]))
    elif action == "create":
        jobs._fields(result, (*required, "collection_id", "assets"), ("assets_reason", "original_copy_reason"))
        jobs._require(jobs._id(result["collection_id"]))
        jobs._fields(result["assets"], ("collection",), ("original_copy",))
        jobs._require(all(grants.is_digest(asset) for asset in result["assets"].values()))
    else:
        raise ClusterError("invalid_request")


def _shared_dataset(inventory, key):
    item = inventory.lookup_item("dataset", key) or {}
    if item.get("availability") == "confirmed":
        return (item.get("asset") or {}).get("asset_id")


def sources(runtime, node_id):
    rows = []
    for source in collections.list_sources(runtime.store):
        if source["source"] not in ORIGINS or source.get("gracefo"):
            continue
        row = {k: source[k] for k in (*SOURCE_KEYS, *BATCH_KEYS, "label") if k in source and jobs._public(source[k])}
        row["origin_node_id"] = node_id
        asset = _shared_dataset(runtime.inventory, row["id"])
        if asset:
            row["asset_id"] = asset
        rows.append(row)
    return rows


def _spec_inputs(runtime, params):
    expected = {m["local_id"]: m for m in params["members"]}

    def check(member, manifest):
        wanted = expected[member["id"]]
        if member["source"] not in ORIGINS or (manifest.get("schema") == "bee-profile-data-v2"
                and manifest.get("satellite") in ("GF1", "GF2") and manifest.get("data_kind") in ("실측", "합성")):
            raise ClusterError("collection_source_mismatch")
        if (any(member[k] != wanted[k] for k in ("manifest_sha256", "split_sha256"))
                or ("asset_id" in wanted and wanted["asset_id"] != _shared_dataset(runtime.inventory, member["id"]))):
            raise ClusterError("collection_hash_mismatch")

    return {**params, "dataset_ids": list(expected)}, check


def _conflicts(store, preview):
    # The dataset scanner withholds an entire source by either local ID or manifest digest.
    heldout, learning = set(), set()
    for member in preview["members"]:
        target = heldout if member["split"] == "TEST" else learning
        target.update((member["id"], member["manifest_sha256"]))
    warnings, blockers = [], []
    if not learning:
        blockers.append("TRAIN·VALID 멤버가 없어 노드가 이 묶음의 학습 자산을 공유할 수 없습니다.")
    for path in layout_for(store).collections.glob("*/manifest.json"):
        if not jobs._id(path.parent.name):
            continue
        try:
            with collections.read_collection(store, path.parent.name) as version:
                name = version["name"] if jobs._public(version["name"]) else version["id"]
                if any(m["split"] in ("TRAIN", "VALID") and (m["id"] in heldout or m["manifest_sha256"] in heldout)
                       for m in version["members"]):
                    warnings.append(f"{name} v{version['version']} 묶음이 새 TEST 멤버를 TRAIN·VALID로 사용하여 학습 입력에서 빠집니다.")
                if any(m["split"] == "TEST" and (m["id"] in learning or m["manifest_sha256"] in learning)
                       for m in version["members"]):
                    blockers.append(f"{name} v{version['version']}의 TEST 멤버가 새 묶음의 TRAIN·VALID에 포함되어 공유할 수 없습니다.")
        except FileNotFoundError:
            continue
    return warnings, blockers


def compact_preview(runtime, params):
    payload, check = _spec_inputs(runtime, params)
    preview = collections.preview_collection(runtime.store, payload, display=True, check_member=check)
    display = {k: preview[k] for k in PREVIEW_KEYS if k in preview}
    display["members"] = [{k: m[k] for k in MEMBER_KEYS if k in m and jobs._public(m[k])} for m in preview["members"]]
    unsafe = {m["label"]: m["id"] for m in preview["members"] if not jobs._public(m["label"])}
    warnings = []
    for warning in preview["warnings"]:
        for label, key in unsafe.items():
            warning = warning.replace(label, key)
        warnings.append(warning if jobs._public(warning) else "이름에 비공개 문자가 있어 그룹 경고의 상세 내용을 생략했습니다.")
    conflicts, blockers = _conflicts(runtime.store, preview)
    display["warnings"] = warnings + conflicts + blockers
    if blockers:
        display["can_save"] = False
    return display


def _saved_version(runtime, row, params):
    # The marker stays on the creating node. The opaque publication ID in the manifest
    # lets a restart recover a committed version even before its ID was written back.
    folder = layout_for(runtime.store).collections
    publication = jobs.request_digest([row["issuer_node_id"], row["job_id"]])[:32]
    marker = saved_file(folder / ".requests" / publication)
    marker.parent.mkdir(parents=True, exist_ok=True)
    if marker.exists():
        record = read_json(marker)
        if (record.get("job_id"), record.get("issuer_node_id")) != (row["job_id"], row["issuer_node_id"]):
            raise ClusterError("local_id_mismatch")
        if record.get("collection_id"):
            return record["collection_id"]
        for path in folder.glob("*/manifest.json"):
            if jobs._id(path.parent.name) and read_json(saved_file(path)).get("publication_id") == publication:
                write_json(marker, dict(record, collection_id=path.parent.name))
                return path.parent.name
    else:
        record = {key: row[key] for key in ("attempt_id", "issuer_node_id", "job_id")}
        write_json(marker, record)
    payload, check = _spec_inputs(runtime, params)

    def check_version(preview):
        _, blockers = _conflicts(runtime.store, preview)
        if blockers:
            raise ClusterError("collection_invalid", error=blockers[0])

    version = collections.create_collection(runtime.store, payload, check_member=check, publication_id=publication,
                                            check_version=check_version)
    write_json(marker, dict(record, collection_id=version["id"]))
    return version["id"]


def advance(execution, row):
    runtime = execution.runtime
    spec = jobs.validate_spec(row["spec"])
    node_id = runtime.agent.store.read()["node_id"]
    if spec["target_node_id"] != node_id or jobs.request_digest(spec) != row["request_sha256"]:
        raise ClusterError("unsupported_spec")
    params = spec["params"]
    action = params["action"]
    if row["cancel_requested"] and row["state"] != "publishing":
        execution.event(row, "cancelled")
        return
    result = dict(node_id=node_id, local_id=row["local_id"])
    try:
        if action == "list":
            result["sources"] = sources(runtime, node_id)
        elif action == "preview":
            result["preview"] = compact_preview(runtime, params)
        else:
            from .executors import publish_collection
            with getattr(runtime.store, "registration", nullcontext)():
                collection_id = _saved_version(runtime, row, params)
            if row["state"] != "publishing":
                execution.event(row, "publishing")
                return
            published = publish_collection(runtime, row, collection_id)
            if published is None:
                return
            if not (published.get("assets") or {}).get("collection"):
                raise ClusterError("collection_invalid", error="만든 묶음 자산의 공유를 확인할 수 없습니다.")
            result.update(published, local_id=row["local_id"], collection_id=collection_id)
    except FileNotFoundError:
        raise ClusterError("collection_source_mismatch") from None
    except ValueError as exc:
        error = _public_error(str(exc))
        raise ClusterError("collection_invalid", error=error if error and error != "local_error" else
                           "원본 데이터 또는 분할 설정이 바뀌었습니다. 다시 미리보세요.") from None
    validate_result(result, action)
    if not jobs._public(result):
        raise ClusterError("collection_invalid")
    execution.event(row, "succeeded", result=result)
