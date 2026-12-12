"""Read selected local records and publish content-addressed metadata under cluster/exports."""
from contextvars import ContextVar
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import math
import re
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

from srcs.configs.paths import layout_for, storage_layout
from srcs.training.options import SCALE_FIELDS, WEB_RECORDED

from .artifacts import (SCHEMAS, ChangedDuringScan, UnsupportedPath, asset_manifest, provenance_bytes, read_provenance, validate_model_id, validate_path)
from . import disturbance_files
from .training_curve import curve_bytes, gate_artifacts


def _plain(path):
    if path.resolve() != path:
        raise UnsupportedPath("unsupported_path")
    return path


_read_signatures = ContextVar("artifact_read_signatures", default=None)


def _signature(path):
    try:
        st = _plain(path).stat()
    except FileNotFoundError:
        return None
    return st.st_size, st.st_mtime_ns, st.st_ino


def _observe(path):
    current = _signature(path)
    seen = _read_signatures.get()
    if seen is not None and seen.setdefault(path, current) != current:
        raise ChangedDuringScan
    return current


def _exists(path):
    return _observe(path) is not None


def _json(path):
    _observe(path)
    doc = json.loads(_plain(path).read_bytes())
    if not isinstance(doc, dict):
        raise ValueError("invalid_record")
    return doc


def _export(path, data):
    _plain(path)
    try:
        if path.read_bytes() == data:
            return
    except FileNotFoundError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            if path.exists():
                temp.replace(path)
            else:
                from ..jobs import _publish_output
                try:
                    _publish_output(temp, path)
                except FileExistsError:
                    if path.read_bytes() != data:
                        raise ChangedDuringScan from None
        finally:
            temp.unlink(missing_ok=True)


def _track(ctx, kind, key):
    update = getattr(ctx, "track_hash", None)
    if update is not None:
        update(kind, key)


def _file(ctx, name, path):
    validate_path(name)
    signature = _observe(path)
    if signature is None:
        raise FileNotFoundError
    return {"path": name, "bytes": signature[0], "sha256": ctx.hash_file(path)}


def _asset(ctx, kind, schema, files, dependencies=None):
    dependencies = dependencies or {}
    data = asset_manifest(kind, schema, files, dependencies)
    key = sha256(data).hexdigest()
    _export(ctx.exports / "manifests" / (key + ".json"), data)
    return dict(asset_id=key, kind=kind, schema=schema, bytes=sum(r["bytes"] for r in files),
                file_count=len(files), dependencies=dependencies)


def _item(kind, key, name, status):
    return dict(kind=kind, local_id=key, display_name=name, status=status, asset=None, reason=None,
                usable_for_training=False, restrictions=[])


def _simple_files(ctx, item, kind, schema, directory, names, dependencies=None):
    _track(ctx, item["kind"], item["local_id"])
    rows, missing = [], []
    for name in names:
        try:
            rows.append(_file(ctx, name, directory / name))
        except FileNotFoundError:
            missing.append(name)
    if missing:
        item.update(reason="missing_input", files=missing)
    else:
        item["asset"] = _asset(ctx, kind, schema, rows, dependencies)


def _dataset_path(ctx, key):
    from ..filter_data import local_datasets
    from ..runs import IDENTIFIER

    presets = local_datasets(ctx.store)
    if key in presets:
        return ctx.state_root / presets[key].relative_to(layout_for(ctx.store).state)
    if not isinstance(key, str) or not IDENTIFIER.fullmatch(key):
        raise UnsupportedPath("unsupported_path")
    return _plain(ctx.store.jobs / key / "data" / "stage3")


def _dataset_location(ctx, key):
    from ..filter_data import local_datasets, _local_dataset_info
    root = _dataset_path(ctx, key)
    if key in local_datasets(ctx.store):
        info = _local_dataset_info(key)
        return root, info["label"], info["source"]
    record = _json(root.parent.parent / "job.json")
    return root, record.get("name", key), "workbench"


def _arrays(row, disturbed=False):
    validate_path(row["truth"])
    validate_path(row["field"])
    yield row["truth"], row.get("truth_sha256")
    yield row["field"], row.get("field_sha256")
    for profile in row["profiles"].values():
        name = profile if isinstance(profile, str) else profile["path"]
        yield validate_path(name), None if isinstance(profile, str) else profile.get("sha256")
    if disturbed:
        yield from disturbance_files.window_entries(row)


@lru_cache(maxsize=128)
def _heldout_source(manifest, signature, lock_signature):
    raw = _plain(manifest).read_bytes()
    doc = json.loads(raw)
    lock = _json(manifest.with_name("split_lock.json")) if lock_signature else {}
    ids = set(lock.get("test", []))
    paths = set()
    for row in doc["records"]:
        if row["id"] in ids or row["split"] == "TEST":
            ids.add(row["id"])
            paths.update(path.casefold() for path, _ in _arrays(row, "disturbances" in doc))
            paths.add(row.get("receipt", f"windows/{row['id']:04d}/receipt.json").casefold())
    return sha256(raw).hexdigest(), frozenset(ids), frozenset(paths)


@lru_cache(maxsize=128)
def _collection_heldout_members(path, signature):
    members = [member for member in _json(path)["members"] if member["split"] == "TEST"]
    return {member["id"] for member in members}, {member["manifest_sha256"] for member in members}


def _heldout_policy(ctx, root, key):
    manifest = root / "manifest.json"
    digest, ids, paths = _heldout_source(manifest, _observe(manifest), _observe(root / "split_lock.json"))
    folder = layout_for(ctx.store).collections
    if _exists(folder):
        for directory in folder.iterdir():
            if not re.fullmatch("[0-9a-f]{32}", directory.name):
                continue
            path = directory / "manifest.json"
            signature = _observe(path)
            if signature:
                sources, digests = _collection_heldout_members(path, signature)
                if key in sources or digest in digests:
                    return True, ids, paths
    return False, ids, paths


def _heldout_path(name, ids, paths):
    parts = name.casefold().replace("\\", "/").split("/")
    if any("/".join(parts[offset:]) in paths for offset in range(len(parts))):
        return True
    return any(part == "windows" and child.isdecimal() and int(child) in ids
               for part, child in zip(parts, parts[1:]))


@lru_cache(maxsize=32)
def _archive_has_heldout(path, signature, ids, paths):
    try:
        with ZipFile(_plain(path)) as archive:
            for name in archive.namelist():
                if _heldout_path(name, ids, paths):
                    return True
    except BadZipFile:
        return True
    return False


def _generation_withheld(ctx, directory, key):
    root = directory / "data/stage3"
    if not _exists(root / "manifest.json"):
        return False
    whole, ids, paths = _heldout_policy(ctx, root, key)
    if whole or not ids:
        return whole
    archive = directory / "results.zip"
    signature = _observe(archive)
    return bool(signature and _archive_has_heldout(archive, signature, ids, paths))


def _dataset(ctx, key):
    from ..filter_data import gracefo_metadata, recorded_sensor_profiles, recorded_start_metadata
    from ..stage9_sources import gate_class_summary, manifest_rates, observation_count, selection_identity
    from srcs.datasets.collection_split import fingerprint

    root, name, source = _dataset_location(ctx, key)
    doc = _json(root / "manifest.json")
    item = _item("dataset", key, name, doc.get("status", "unknown"))
    if doc.get("status") != "READY" or doc.get("schema") not in SCHEMAS["dataset"]:
        return dict(item, reason="not_ready")
    whole, heldout_ids, heldout_paths = _heldout_policy(ctx, root, key)
    if whole:
        return dict(item, reason="heldout_files")
    if source == "workbench" and _json(root.parent.parent / "job.json").get("status") != "done":
        return dict(item, reason="not_ready")
    # An expected digest makes its target mandatory, even when the file would otherwise be optional.
    expected = {}
    metadata = {"manifest.json"}
    for rel, field in (("split_lock.json", "split_sha256"), ("protocol.json", "protocol_sha256"),
                       ("profiles.json", "source_profiles_sha256")):
        digest = doc.get(field)
        if digest or _exists(root / rel):
            expected[rel] = [digest] if digest else []
    try:
        mismatches = set()
        disturbed = "disturbances" in doc
        if disturbed:
            rel, digest = disturbance_files.summary_entry(doc)
            expected[rel] = [digest]
        seen_paths = {p.lower() for p in expected.keys() | metadata}
        # A removed window directory accounts for all its missing arrays.
        # Observe the parent so a concurrent addition invalidates this scan.
        windows = root / "windows"
        window_entries = None
        try:
            window_entries = {entry.name.lower() for entry in windows.iterdir()} if _exists(windows) else set()
        except OSError:
            pass  # Individual paths may still be readable without directory listing rights.
        lock = _json(root / "split_lock.json") if "split_lock.json" in expected else {}
        locked_test = set(lock.get("test", []))
        if any((row["id"] in locked_test) != (row["split"] == "TEST") for row in doc["records"]):
            return dict(item, reason="split_mismatch")
        for row in doc["records"]:
            if row["split"] in ("GUARD", "TEST"):
                continue
            idx = row["id"]
            if type(idx) is not int or idx < 0:
                raise ValueError("invalid_window")
            receipt = f"windows/{idx:04d}/receipt.json"
            entries = list(_arrays(row, disturbed))
            paths = dict(entries)
            all_names = [path.lower() for path, _ in entries]
            if any(_heldout_path(path, heldout_ids, heldout_paths) for path in all_names):
                return dict(item, reason="heldout_files")
            if len(set(all_names)) != len(entries):
                raise UnsupportedPath("unsupported_path")
            if seen_paths.intersection(all_names) or any(p.startswith("orbit_export/") for p in all_names):
                raise UnsupportedPath("unsupported_path")
            seen_paths.update(all_names)
            for rel, digest in paths.items():
                expected[rel] = [digest] if digest else []
            if (window_entries is None or f"{idx:04d}" in window_entries) and _exists(root / receipt):
                if receipt in seen_paths:
                    raise UnsupportedPath("unsupported_path")
                seen_paths.add(receipt)
                metadata.add(receipt)
                receipt_doc = _json(root / receipt)
                other = dict(_arrays(receipt_doc, disturbed))
                if disturbed and receipt_doc["disturbance"] != row["disturbance"]:
                    mismatches.add(receipt)
                if other.keys() != paths.keys():
                    mismatches.add(receipt)
                for rel, digest in other.items():
                    if rel in paths and digest:
                        expected[rel].append(digest)
            elif disturbed:
                metadata.add(receipt)
        _track(ctx, "dataset", key)
        files, missing, unverified = {}, [], []
        for rel in sorted(metadata | expected.keys()):
            parts = rel.split("/", 2)
            if (window_entries is not None and len(parts) == 3 and parts[0] == "windows"
                    and parts[1].lower() not in window_entries):
                missing.append(rel)
                continue
            try:
                entry = _file(ctx, rel, root / rel)
            except FileNotFoundError:
                missing.append(rel)
                continue
            files[rel] = entry
            if rel in expected:
                if not expected[rel]:
                    unverified.append(rel)
                elif any(digest != entry["sha256"] for digest in expected[rel]):
                    mismatches.add(rel)
        if missing:
            return dict(item, reason="missing_input", files=missing)
        if mismatches:
            return dict(item, reason="source_mismatch", files=sorted(mismatches))
        if source == "workbench":
            for ancillary in (root.parent / "attitude.npz", root.parent / "environment/run.json",
                              *(root.parent.parent / k for k in ("configuration.json", "request.json", "results.zip"))):
                _observe(ancillary)
            env = root.parent / "environment/run.json"
            config = root.parent.parent / "configuration.json"
            # saved_settings tolerates damaged historical configurations in the local UI.
            # A scoped scan must retain the previous identity when its evidence cannot be read.
            if (not _exists(env) or not _json(env).get("config")) and _exists(config):
                _json(config)
        prov = provenance_bytes(root, doc, lock, source)
        prov_file = ctx.exports / "dataset" / key / "provenance.json"
        _export(prov_file, prov)
        rel = "orbit_export/provenance.json"
        files[rel] = {"path": rel, "bytes": len(prov), "sha256": sha256(prov).hexdigest()}
        if hasattr(ctx, "confirm_export"):
            ctx.confirm_export(prov_file, prov, files[rel]["sha256"])
        item["asset"] = _asset(ctx, "dataset", doc["schema"], list(files.values()))
    except UnsupportedPath:
        return dict(item, reason="unsupported_path")
    except disturbance_files.InvalidDisturbanceRecord as exc:
        return dict(item, reason="source_mismatch", files=[str(exc)])
    verification = "partial" if unverified else "verified"
    splits = files.get("split_lock.json", {}).get("sha256")
    selection = lock.get("valid", [])
    identity = selection_identity([files["manifest.json"]["sha256"], splits], selection,
                                  changed=bool(selection) and selection != lock.get("validation_selection_ids"))
    info = dict(manifest_sha256=files["manifest.json"]["sha256"], split_sha256=splits,
                protocol_sha256=files.get("protocol.json", {}).get("sha256"),
                fingerprint=fingerprint(identity) if splits else None)
    if len(identity) > 2:
        info["previous_selection_fingerprint"] = fingerprint(identity[:2])
    item.update(summary=info, source_verification=verification, legacy_format=bool(unverified),
                unverified_files=unverified, restrictions=read_provenance(prov)["restrictions"])
    info.update(recorded_start_metadata([doc]))
    info.update(gracefo_metadata([doc]))
    channels = recorded_sensor_profiles(doc)
    gyro_hz, mag_hz = manifest_rates(doc)
    width = doc.get("window_s")
    if "gyro_nominal_hz" in doc and (lock.get("train") or lock.get("valid")):
        width = observation_count(root, doc, [*lock.get("train", []), *lock.get("valid", [])])
    elif width is not None:
        width *= mag_hz
    info.update(gyro_nominal_hz=gyro_hz, mag_rate_hz=mag_hz)
    profiles = sorted(set(channels.get("gyro", ())) & set(channels.get("mag", ())) & set(doc.get("profile_sigmas", ())))
    selected = len(selection)
    info.update(window_s=width // mag_hz if width is not None else None, train_windows=len(lock.get("train", [])),
                validation_windows=selected, test_windows=len(lock.get("test", [])),
                profiles=profiles)
    if "scenario_group" in (lock.get("window_policy"), doc.get("window_policy")):
        item["reason"] = "collection_only"
    else:
        noise_ready = (doc["schema"] != "bee-profile-data-v2" or
                       all(doc["profile_sigmas"][profile].get(key) is not None for profile in profiles
                           for key in ("gyro_rad_s", "mag_uT")))
        if not noise_ready:
            item["reason"] = "filter_noise_pending"
        if not lock.get("test"):
            item["reason"] = "missing_test_windows"
        item["usable_for_training"] = bool(noise_ready and lock.get("train") and lock.get("test") and selection
            and isinstance(width, (int, float)) and width >= 70 * mag_hz and (width - 60 * mag_hz) % (10 * mag_hz) == 0
            and profiles)
        if item["usable_for_training"]:
            rows = {r["id"]: r for r in doc["records"]}
            windows = [[(root, rows[i]) for i in ids if i in rows] for ids in (lock["train"], selection)]
            info.update(gate_class_summary(windows, profiles, width, mag_hz))
    return item


def _dataset_observation(ctx, key):
    try:
        return _dataset(ctx, key)
    except FileNotFoundError:
        # Walk up to the first readable parent listing. Only the missing dataset anchor proves absence.
        anchor = _dataset_path(ctx, key) / "manifest.json"
        try:
            while not _exists(anchor):
                try:
                    entries = list(_plain(anchor.parent).iterdir())
                except FileNotFoundError:
                    anchor = anchor.parent
                    continue
                if anchor not in entries:
                    return dict(_item("dataset", key, key, "absent"), availability="absent", reason="missing_input")
                break
        except OSError:
            pass
        return dict(_item("dataset", key, key, "unknown"), availability="read_failed", error="read_failed")
    except UnsupportedPath:
        return dict(_item("dataset", key, key, "unknown"), reason="unsupported_path")
    except (OSError, ValueError, KeyError, TypeError):
        return dict(_item("dataset", key, key, "unknown"), availability="read_failed", error="read_failed")


def _test_windows(ctx, source):
    from .artifacts import TEST_COLLECTION, TEST_DATASET
    from .cache_validation import test_window_entries

    if not source.get("asset") or not source.get("usable_for_training") or not source["summary"].get("test_windows"):
        return []
    key, kind = source["local_id"], source["kind"]
    item = _item("test_windows", key, source["display_name"] + " · TEST 창", "READY")
    _track(ctx, "test_windows", key)
    files = []

    def add_member(local_id, member=None):
        root = _dataset_path(ctx, local_id)
        doc = _json(root / "manifest.json")
        entries = test_window_entries(doc, member, lambda p: _json(root / p), lambda p: _exists(root / p))
        prefix = f"members/{local_id}/" if member is not None else ""
        hashes = {}
        for name, expected in entries.items():
            entry = _file(ctx, prefix + name, root / name)
            hashes[name] = entry["sha256"]
            if expected is not None and expected != hashes[name]:
                raise ValueError("source_mismatch")
            files.append(entry)
        if member is not None:
            for field, name in (("manifest_sha256", "manifest.json"), ("split_sha256", "split_lock.json"),
                                ("protocol_sha256", "protocol.json")):
                if (name == "manifest.json" or member.get(field) is not None) and member[field] != hashes.get(name):
                    raise ValueError("source_mismatch")
        return hashes

    try:
        summary = dict(source_kind=kind, source_asset_id=source["asset"]["asset_id"],
                       test_windows=source["summary"]["test_windows"])
        if kind == "dataset":
            hashes = add_member(key)
            summary.update(manifest_sha256=hashes["manifest.json"], split_sha256=hashes["split_lock.json"])
            schema = TEST_DATASET
        else:
            path = layout_for(ctx.store).collections / key / "manifest.json"
            files.append(_file(ctx, "collection.json", path))
            summary["collection_sha256"] = files[0]["sha256"]
            for member in _json(path)["members"]:
                if member["split"] == "TEST":
                    add_member(member["id"], member)
            schema = TEST_COLLECTION
        item.update(asset=_asset(ctx, "test_windows", schema, files), summary=summary)
    except FileNotFoundError:
        item["reason"] = "missing_input"
    except UnsupportedPath:
        item["reason"] = "unsupported_path"
    except (KeyError, TypeError, ValueError):
        item["reason"] = "source_mismatch"
    return [item]


def _collection(ctx, key):
    from srcs.datasets.split import archived_validation_indices, collection_validation_indices
    from srcs.datasets.collection_split import fingerprint
    from ..collections import get_collection
    from ..stage9_sources import _profiles, collection_identity, common_profile_sigmas, gate_class_summary, manifest_rates, observation_count
    from ..filter_data import gracefo_metadata, recorded_start_metadata

    _observe(layout_for(ctx.store).collections / key / "manifest.json")
    doc = get_collection(ctx.store, key)
    item = _item("collection", key, doc["name"], "READY")
    deps, details, results = {}, [], []
    profiles, widths, counts = None, set(), {"TRAIN": 0, "VALID": 0}
    durations, frequencies = set(), set()
    start_manifests = []
    gate_windows = {"TRAIN": [], "VALID": []}
    noise_pending = False
    test_count = sum(len(m["windows"]) for m in doc["members"] if m["split"] == "TEST")
    valid_members = []
    valid_rows = {}
    member_ids = set()
    for member in doc["members"]:
        local_id = member["id"]
        if local_id in member_ids:
            raise ValueError("duplicate_member")
        member_ids.add(local_id)
        if member["split"] == "TEST":
            continue
        try:
            _dataset_path(ctx, local_id)
        except (UnsupportedPath, TypeError):
            return [dict(item, reason="unsupported_path")]
        current = _dataset_observation(ctx, local_id)
        results.append(dict(current, via="collection"))
        asset, info = current.get("asset"), current.get("summary", {})
        state, reason = current.get("availability", "confirmed"), current.get("reason")
        if asset:
            if any(member[k] != info.get(k) for k in ("manifest_sha256", "split_sha256", "protocol_sha256")
                   if member.get(k) is not None):
                reason = "source_mismatch"
            else:
                deps[local_id] = asset["asset_id"]
        detail = dict(local_id=local_id, status=state, reason=reason, asset_id=deps.get(local_id))
        if state == "read_failed":
            prior = ctx.lookup_item("dataset", local_id) or {}
            detail.update(reason=current["error"], last_success_at=prior.get("last_success_at"),
                          asset_id=(prior.get("asset") or {}).get("asset_id"))
        details.append(detail)
        if member.get("split") in counts and local_id in deps:
            noise_pending |= current.get("reason") == "filter_noise_pending"
            first = counts[member["split"]]
            counts[member["split"]] += len(member["windows"])
            durations.add(member["window_s"])
            if member["split"] == "VALID":
                valid_members.append((False, len(member["windows"])))
            try:
                dataset_root = _dataset_location(ctx, local_id)[0]
                raw = _json(dataset_root / "manifest.json")
                start_manifests.append(raw)
                if member["split"] == "VALID":
                    valid_members[-1] = (raw.get("schema") == "bee-profile-data-v2", len(member["windows"]))
                frequencies.add(manifest_rates(raw))
                widths.add(observation_count(dataset_root, raw, (ref["id"] for ref in member["windows"]),
                                             member_split=member["split"]))
                current_profiles = _profiles(raw)
                rows = {r["id"]: r for r in raw["records"]}
                for idx, ref in enumerate(member["windows"], first):
                    if ref["id"] in rows:
                        window = (dataset_root, rows[ref["id"]])
                        if member["split"] == "VALID":
                            valid_rows[idx] = window
                        else:
                            gate_windows["TRAIN"].append(window)
                profiles = common_profile_sigmas(profiles, current_profiles)
            except (FileNotFoundError, ValueError, KeyError, OSError):
                profiles = {}
    item["members"] = details
    if len(deps) != sum(m["split"] != "TEST" for m in doc["members"]) or not deps:
        item["reason"] = "missing_dependency"
        if details and all(m["status"] == "read_failed" or m["local_id"] in deps for m in details):
            previous = ctx.lookup_item("collection", key)
            if previous and previous.get("asset"):
                # The current mapping is unknown. Keep the last confirmed version intact.
                for field in ("asset", "summary", "status", "display_name", "reason", "usable_for_training"):
                    item[field] = previous.get(field)
    else:
        _simple_files(ctx, item, "collection", "scenario-collection-v1", layout_for(ctx.store).collections / key,
                      ["manifest.json"], deps)
        selected = collection_validation_indices(valid_members)
        gate_windows["VALID"] = [valid_rows[i] for i in selected if i in valid_rows]
        identity = collection_identity(dict(doc, id=key), selected)
        rates = next(iter(frequencies)) if len(frequencies) == 1 else None
        width = next(iter(widths)) if len(widths) == 1 else None
        item["summary"] = dict(fingerprint=fingerprint(identity),
                               window_s=width // rates[1] if width is not None and rates else None,
                               train_windows=counts["TRAIN"],
                               validation_windows=len(selected), test_windows=test_count,
                               profiles=sorted(profiles or {}))
        if len(identity) > 2:
            item["summary"]["previous_selection_fingerprint"] = fingerprint(identity[:2])
        prior = collection_identity(dict(doc, id=key), archived_validation_indices(valid_members))
        if prior != identity and len(prior) > 2:
            item["summary"]["archived_selection_fingerprint"] = fingerprint(prior)
        item["summary"].update(recorded_start_metadata(start_manifests))
        item["summary"].update(gracefo_metadata(start_manifests))
        if rates:
            item["summary"].update(gyro_nominal_hz=rates[0], mag_rate_hz=rates[1])
        if not test_count:
            item["reason"] = "missing_test_windows"
        item["usable_for_training"] = bool(test_count and all(counts.values()) and len(widths) == len(durations) == len(frequencies) == 1 and profiles
                                           and width >= 70 * rates[1] and (width - 60 * rates[1]) % (10 * rates[1]) == 0)
        if noise_pending:
            item["reason"] = "filter_noise_pending"
            item["usable_for_training"] = False
        if item["usable_for_training"]:
            item["summary"].update(gate_class_summary(gate_windows.values(), profiles, width, rates[1]))
    return [*results, item, *_test_windows(ctx, item)]


def _public_error(value):
    # Exceptions can contain OS paths, credentials or an entire request. Publish a stable reason in that case.
    if not isinstance(value, str):
        return None
    if re.search(r"(?<![a-z0-9])[a-z]:[/\\]|[/\\]|PRIVATE KEY|token|password|cookie|challenge|csrf|"
                 r"[a-z0-9_-]{40,}", value, re.I):
        return "local_error"
    return value[:400]


def trajectory_item(ctx, upload):
    if not isinstance(upload, str) or not re.fullmatch("[0-9a-f]{32}", upload):
        raise ValueError("invalid_upload")
    _track(ctx, "trajectory", upload)
    row = _file(ctx, "trajectory.npy", ctx.store.uploads / (upload + ".npy"))
    item = _item("trajectory", upload, upload, "READY")
    item["asset"] = _asset(ctx, "trajectory", "orbit-studio-trajectory-npy/1", [row])
    return item


def _generation(ctx, key):
    directory = _plain(ctx.store.jobs / key)
    job = _json(directory / "job.json")
    status = job["status"]
    item = _item("generation", key, job["name"], status)
    request = _json(directory / "request.json") if _exists(directory / "request.json") else {}
    extras, deps = [], {}
    dataset = None
    if status == "done":
        dataset = _dataset_observation(ctx, key)
        extras.append(dataset)
        extras.extend(_test_windows(ctx, dataset))
        if request.get("orbit_source") == "external":
            upload = request.get("upload_id")
            if not isinstance(upload, str) or not re.fullmatch("[a-f0-9]{32}", upload):
                item["reason"] = "missing_dependency"
            else:
                try:
                    trajectory = trajectory_item(ctx, upload)
                except FileNotFoundError:
                    item["reason"] = "missing_dependency"
                else:
                    deps["trajectory"] = trajectory["asset"]["asset_id"]
                    extras.append(trajectory)
        if _generation_withheld(ctx, directory, key):
            item["reason"] = "heldout_files"
        if not item["reason"]:
            _simple_files(ctx, item, "generation_result", "orbit-studio-generation/1", directory,
                          ["request.json", "configuration.json", "summary.json", "results.zip"], deps)
    published = bool(dataset and dataset.get("status") == "READY" and dataset.get("reason") != "not_ready")
    if dataset and dataset.get("availability") == "read_failed":
        published = None
    item["history"] = dict(local_run_id=key, status=status, created_at=job.get("created_at"),
                           error=_public_error(job.get("error")), stage3_published=published,
                           include_in_zip=(request.get("stage3") or {}).get("include_in_zip"),
                           result_asset_id=(item["asset"] or {}).get("asset_id"))
    return [item, *extras]

_HISTORY_KEYS = ("group_id", "method", "mode", "features", "sensor_nn", "joint", "input", "split", "profile",
                 "selected_round", "selected_step", "metrics", "error", "created_at", "result_asset_id",
                 "last_record", "pretrained", "children", "methods")
_SOURCE_KEYS = ("kind", "id", "label", "fingerprint", "manifest_sha256", "split_sha256")


def _input(ctx, source):
    if not source:
        return None
    info = {k: source.get(k) for k in _SOURCE_KEYS}
    from .artifacts import is_digest
    if is_digest(source.get("asset_id")) and info["id"] == "asset:" + source["asset_id"]:
        return dict(info, asset_id=source["asset_id"])
    info["asset_id"] = None
    if info["kind"] and info["id"]:
        candidate = ctx.lookup_item(info["kind"], info["id"])
        if candidate and candidate.get("asset"):
            meta = candidate.get("summary", {})
            recorded = [k for k in ("fingerprint", "manifest_sha256", "split_sha256") if info[k]]
            if recorded and all(meta.get(k) == info[k] for k in recorded):
                info["asset_id"] = candidate["asset"]["asset_id"]
    fallback = getattr(ctx, "lookup_source_asset", None)
    if info["asset_id"] is None and fallback is not None:
        info["asset_id"] = fallback(info)
    return info


def _history(ctx, key, job):
    data = dict.fromkeys(_HISTORY_KEYS)
    source, params, result = (job.get(k) or {} for k in ("source", "request", "result"))
    metrics = {k: result[k] for k in ("best_rms_deg", "mean_rms_deg", "val_rms") if k in result}
    data.update(local_run_id=key, status=job["status"], created_at=job.get("created_at"), group_id=job.get("group_id"),
                method=job.get("method"), mode=params.get("mode"), features=params.get("features"),
                profile=params.get("profile", job.get("profile")), selected_step=result.get("selected_step"),
                selected_round=result.get("best_round"), input=_input(ctx, source), metrics=metrics or None,
                error=_public_error(job.get("error")), methods=job.get("methods"))
    options = params or job.get("options", {})
    data.update({k: options[k] for k in (*WEB_RECORDED, *SCALE_FIELDS, "initial_state") if k in options})
    if "mag_rate_hz" in result:
        data.update(mag_rate_hz=result["mag_rate_hz"], gyro_nominal_hz=result.get("gyro_nominal_hz", 10))
    if "scale_usage" in result and any(key in options for key in SCALE_FIELDS):
        data["scale_usage"] = result["scale_usage"]
    if "mode" in params:
        data.update(sensor_nn=params["mode"] != "raw", joint=params["mode"] == "joint")
    if "train_windows" in source or "validation_windows" in source:
        data["split"] = {k: source.get(k) for k in ("train_windows", "validation_windows")}
    if params.get("pretrained"):
        data["pretrained"] = {"id": params["pretrained"], "sha256": params.get("pretrained_sha256")}
    return data


def _last_log(directory):
    from ..stage9_jobs import _last_record

    # Rows may contain local filenames or a training request. Only numerical log data is public.
    logs = []
    for filename in ("training.jsonl", "pretrain.jsonl", "validation.jsonl"):
        path = directory / filename
        if _exists(path):
            logs.append((path.stat().st_mtime_ns, path))
    def public_values(value, key=None):
        if isinstance(value, dict):
            return {k: public_values(v, k) for k, v in value.items() if k in public_fields}
        if isinstance(value, list):
            return [public_values(v, key) for v in value]
        if type(value) in (int, bool):
            return value
        if type(value) is float and math.isfinite(value):
            return value
        if key in ("phase", "branch") and isinstance(value, str) and re.fullmatch("[a-zA-Z0-9_-]{1,24}", value):
            return value
        return None

    public_fields = {"step", "validation", "value", "round", "round_index", "ids", "offset", "phases",
                     "phase", "branch", "att", "objective", "gradient_norm", "clip", "eligible",
                     "mean_rms_deg", "window_rms_deg", "lg", "lm", "loss"}
    for _, path in sorted(logs, reverse=True):
        last = public_values(_last_record(path))
        if last:
            return last
    return None


def _model(ctx, identifier, directory, item):
    cfg = _json(directory / "config.json") if _exists(directory / "config.json") else None
    if cfg is None:
        item.update(reason="missing_input", files=["config.json"])
        return
    filename = "best.pt" if "sensor_nn" in cfg else "pretrain_selected.pt"
    web = identifier.startswith("web_stage9/")
    names = ["config.json", filename] + (["web_result.json"] if web else [])
    try:
        gates = gate_artifacts(cfg)
    except ValueError:
        item["reason"] = "source_mismatch"
        return
    for bundle in gates:
        names.extend(bundle)
    _track(ctx, item["kind"], item["local_id"])
    files, missing = [], []
    for name in names:
        try:
            files.append(_file(ctx, name, directory / name))
        except FileNotFoundError:
            missing.append(name)
    if missing:
        item.update(reason="missing_input", files=missing)
        return
    # A malformed completion marker is an unreadable record. Keep its last successful observation.
    result = _json(directory / "web_result.json") if web else {}
    try:
        record = ctx.validate_model(identifier)
    except ValueError:
        item["reason"] = "invalid_model"
        return
    if record["filename"] != filename or record["checkpoint_sha256"] != files[1]["sha256"]:
        item["reason"] = "source_mismatch"
        return
    kind = record["kind"]
    if kind == "split" and record.get("best_round") and not web and _exists(directory / "validation.jsonl"):
        from ..heldout_evaluation import _require_final_selection
        try:
            _require_final_selection(directory, record["best_round"])
        except ValueError:
            pass
        else:
            files.append(_file(ctx, "validation.jsonl", directory / "validation.jsonl"))
    hashes = {row["path"]: row["sha256"] for row in files}
    if any(hashes[bundle[0]] != digest for bundle, digest in gates.items()):
        item["reason"] = "source_mismatch"
        return
    item["asset"] = _asset(ctx, "training_result", f"stage9-{kind}/1", files)
    item["usable_for_training"] = kind == "sensor"
    history = item["history"]
    history["result_asset_id"] = item["asset"]["asset_id"]
    for key, value in (("selected_round", record.get("best_round")), ("selected_step", record.get("selected_step")),
                       ("profile", record.get("profile"))):
        if value is not None:
            history[key] = value
    # A legacy Stage9Run supplies some defaults for inference. Publish only configuration evidence.
    for key in ("features", "sensor_nn", "joint", *WEB_RECORDED, *SCALE_FIELDS, "scale_usage", "initial_state"):
        if key in cfg:
            history[key] = cfg[key]
    source = record.get("training_source") or {}
    if history["input"] is None:
        history["input"] = _input(ctx, source or {k: record.get(k) for k in ("manifest_sha256", "split_sha256")})
    item["summary"] = dict(profile=history["profile"], sha256=record["checkpoint_sha256"],
                           input_asset_id=(history["input"] or {}).get("asset_id"))
    if history["split"] is None and ("train_windows" in source or "validation_windows" in source):
        history["split"] = {k: source.get(k) for k in ("train_windows", "validation_windows")}
    if history["metrics"] is None and web:
        history["metrics"] = {k: result[k] for k in ("best_rms_deg", "mean_rms_deg", "val_rms") if k in result} or None


def _evaluation(ctx, key, model, directory, expected):
    # A damaged evaluation must not prevent publication of its trained model.
    from .cache_validation import check_evaluation_result, check_evaluation_source
    marker = directory / "result.json"
    try:
        if not _exists(marker):
            return []
        doc = _json(marker)
        if doc.get("state") != "complete" or doc.get("checkpoint_sha256") != model["summary"]["sha256"]:
            return []
        check_evaluation_source(doc, expected)
        arrays = doc.get("output_sha256")
        if not isinstance(arrays, dict) or set(arrays) not in (
                {"attitude.npz"}, {"attitude.npz", "sensor.npz"}):
            return []
        _track(ctx, "evaluation", key)
        files = [_file(ctx, name, directory / name) for name in ("result.json", *sorted(arrays))]
        check_evaluation_result(doc, {r["path"]: r["sha256"] for r in files})
        dependency = {"training_result": model["asset"]["asset_id"]}
        item = _item("evaluation", key, model["display_name"], "done")
        item["summary"] = dict(dependency, windows=len(doc["window_ids"]),
                               split_rms_deg=doc.get("split_rms_deg"), mekf_rms_deg=doc.get("mekf_rms_deg"))
        for field in ("checkpoint_sha256", "fingerprint", "manifest_sha256", "split_sha256"):
            if doc.get(field):
                item["summary"][field] = doc[field]
        if "fallback_windows" in doc:
            item["summary"]["fallback_windows"] = doc["fallback_windows"]
        item["summary"]["node_id"] = (doc.get("evaluated_by") or {}).get("node_id")
        item["asset"] = _asset(ctx, "evaluation_result", "orbit-studio-evaluation/1", files, dependency)
        return [item]
    except (KeyError, OSError, TypeError, ValueError):
        return []


def _training_job(ctx, job):
    key, status = job["id"], job["status"]
    if job.get("kind") == "evaluate_model":
        if status != "done" or (job.get("evaluation") or {}).get("state") != "complete" or not ctx.evaluation_supported():
            return []
        request = job["request"]
        asset_id = request.get("model_asset") or ctx.model_asset_for_run(job["run_id"])
        if not asset_id:
            return []
        model = dict(asset={"asset_id": asset_id}, summary={"sha256": request["checkpoint_sha256"]}, display_name=job["name"])
        return _evaluation(ctx, key, model, ctx.training.folder / key / "evaluation", request)
    item = _item("training", key, job.get("name", key), status)
    item["history"] = _history(ctx, key, job)
    if status == "running":
        item["history"]["last_record"] = _last_log(ctx.training.output / key)
    if status == "done":
        directory = ctx.training.output / key
        _model(ctx, f"web_stage9/{key}", directory, item)
        if job.get("gracefo") and item.get("summary"):
            item["summary"]["gracefo"] = job["gracefo"]
        curve = _item("training_curve", key, item["display_name"], status)
        path = ctx.exports / "training_curve" / key / "curve.json"
        data = curve_bytes(directory, item["history"], _exists)
        _export(path, data)
        _track(ctx, "training_curve", key)
        files = [_file(ctx, "curve.json", path)]
        if item["asset"]:
            for bundle in gate_artifacts(_json(directory / "config.json")):
                for name in bundle:
                    target = path.parent / name
                    _export(target, _plain(directory / name).read_bytes())
                    files.append(_file(ctx, name, target))
        curve["asset"] = _asset(ctx, "training_curve", "orbit-studio-training-curve/1", files)
        item["history"]["curve_asset_id"] = curve["asset"]["asset_id"]
        items = [item, curve]
        test = job.get("test_evaluation") or {}
        if item["asset"] and (job.get("cluster") or {}).get("test_windows") and test.get("state") in (
                "complete", "failed", "skipped"):
            item["summary"]["test_evaluation"] = test["state"]
            if test["state"] == "complete":
                items.extend(_test_result(ctx, test, item))
        if (item["asset"] and job.get("request", {}).get("evaluate_valid")
                and (job.get("evaluation") or {}).get("state") == "complete"
                and ctx.evaluation_supported()):
            from .cache_validation import evaluation_source
            evidence = evaluation_source(_json(directory / "config.json"))
            stored = ctx.training.folder / key / "evaluation"
            folder = stored if stored.is_dir() else directory / "evaluation"
            items.extend(_evaluation(ctx, key, item, folder, evidence))
        return items
    return [item]


def _test_result(ctx, test, model):
    from ..heldout_evaluation import _directory
    from .artifacts import TEST_ARRAYS, TEST_RESULT
    from .cache_validation import check_limits, check_test_result, test_output_hashes, tree_files
    from .grants import node_id

    try:
        key = test["id"]
        if not re.fullmatch("[0-9a-f]{32}", key):
            return []
        root = _directory(ctx.store) / key
        doc = _json(root / "result.json")
        if (doc["id"] != key or doc["checkpoint_sha256"] != model["summary"]["sha256"]
                or not node_id(doc["evaluated_by"]["node_id"])):
            return []
        _track(ctx, "test_evaluation", key)
        names = ["result.json", *("identity/" + name for name in tree_files(root / "identity"))]
        files = [_file(ctx, name, root / name) for name in names]
        check_test_result(doc, {r["path"]: r["sha256"] for r in files})
        dependency = {"training_result": model["asset"]["asset_id"]}
        check_limits(dict(kind="test_evaluation_result", schema=TEST_RESULT, files=files, dependencies=dependency))
        item = _item("test_evaluation", key, model["display_name"] + " · TEST 결과", "done")
        item["summary"] = dict(dependency, **{k: doc.get(k) for k in (
            "windows", "rms_deg", "split_rms_deg", "mekf_rms_deg", "checkpoint_sha256", "manifest_sha256")},
            node_id=doc["evaluated_by"]["node_id"])
        item["asset"] = _asset(ctx, "test_evaluation_result", TEST_RESULT, files, dependency)
        _track(ctx, "test_arrays", key)
        outputs = test_output_hashes(doc)
        if {p.relative_to(root).as_posix() for p in root.rglob("*.npz")} != outputs.keys():
            return []
        files = [_file(ctx, name, root / name) for name in outputs]
        if {r["path"]: r["sha256"] for r in files} != outputs:
            return []
        dependency = {"test_evaluation_result": item["asset"]["asset_id"]}
        arrays = _item("test_arrays", key, model["display_name"] + " · TEST 그래프 자료", "done")
        arrays["summary"] = dependency
        arrays["asset"] = _asset(ctx, "test_evaluation_arrays", TEST_ARRAYS, files, dependency)
        return [item, arrays]
    except (KeyError, OSError, TypeError, ValueError):
        return []


def _training_record(manager, key):
    # The training asset keeps the evaluation of this job after the model is evaluated independently.
    job = getattr(manager, "find_cluster", manager.get)(key)
    if job is None:
        raise KeyError(key)
    return job


def _training(ctx, key):
    group_path = ctx.training.group_folder / (key + ".json")
    if _exists(group_path):
        # An excluded child's log and checkpoint must never be opened while enumerating its group.
        stored = _json(group_path)
        job = next((group for group in ctx.training.list_groups() if group["id"] == key), None)
        if job is None:
            raise ValueError("unknown_group")
        item = _item("training", key, job["name"], job["status"])
        item["history"] = _history(ctx, key, job)
        shared = getattr(ctx, "shared_child", None)
        children = [r for r in stored["jobs"] if shared is None or shared("training", r["id"])]
        item["history"]["children"] = [child["id"] for child in children]
        items = [item]
        for child in children:
            try:
                items.extend(_training_job(ctx, _training_record(ctx.training, child["id"])))
            except (OSError, ValueError, KeyError, TypeError):
                items.append(dict(_item("training", child["id"], child.get("name", child["id"]), child["status"]),
                                  availability="read_failed", error="read_failed"))
        return items
    try:
        job = _training_record(ctx.training, key)
    except KeyError:
        path = ctx.training.folder / key / "job.json"
        _json(path)
        raise ValueError("unknown_job") from None
    anchor = (ctx.training.group_folder / (job["group_id"] + ".json") if job.get("group_id")
              else ctx.training.folder / key / "job.json")
    _json(anchor)
    return _training_job(ctx, job)


def _scan_item(ctx, scope, local_id):
    if scope == "stage9_model":
        validate_model_id(local_id)
        layout = getattr(ctx, "layout", None) or storage_layout(ctx.store.folder, state=ctx.state_root)
        directory = _plain(layout.runs / local_id)
        directory.stat()
        item = _item("training", local_id, local_id, "done")
        item["history"] = _history(ctx, local_id, {"status": "done"})
        _model(ctx, local_id, directory, item)
        return [item]
    validate_path(local_id)
    if "/" in local_id:
        raise UnsupportedPath("unsupported_path")
    if scope in ("project_dataset", "sample_dataset"):
        item = _dataset(ctx, local_id)
        return [item, *_test_windows(ctx, item)]
    if scope == "job_input":
        return [trajectory_item(ctx, local_id)]
    if scope == "generation":
        return _generation(ctx, local_id)
    if scope == "collection":
        return _collection(ctx, local_id)
    if scope == "training":
        return _training(ctx, local_id)
    raise ValueError("unknown_scope")

def scan_item(ctx, scope, local_id):
    # Metadata can be replaced between reading its references and hashing its original bytes.
    # Check all inputs again before handing the observations to the database transaction.
    seen = {}
    token = _read_signatures.set(seen)
    try:
        result = _scan_item(ctx, scope, local_id)
        if scope in ("generation", "collection") and hasattr(ctx, "original_copies"):
            result.extend(ctx.original_copies(scope, local_id))
        for path, signature in seen.items():
            if _signature(path) != signature:
                raise ChangedDuringScan
        return result
    finally:
        _read_signatures.reset(token)
