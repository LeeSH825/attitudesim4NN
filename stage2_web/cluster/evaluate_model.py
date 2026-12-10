"""Resolve and verify the two immutable inputs for an independent model evaluation."""
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode

from . import grants, jobs
from .errors import ClusterError

HASHES = ("fingerprint", "manifest_sha256", "split_sha256")


def validate(inputs, params):
    jobs._fields(inputs, ("model", "source"))
    jobs._require(all(grants.is_digest(v) for v in inputs.values()))
    jobs._fields(params, ("source", "model_sha256", "threads"), ("force",))
    jobs._require(grants.is_digest(params["model_sha256"]) and jobs._uint(params["threads"]) and params["threads"] > 0)
    jobs._require("force" not in params or params["force"] is True)
    source = params["source"]
    jobs._fields(source, ("kind", *HASHES))
    jobs._require(source["kind"] in ("collection", "dataset") and grants.is_digest(source["fingerprint"]))
    for name in HASHES[1:]:
        jobs._require(grants.is_digest(source[name]) or source["kind"] == "collection" and source[name] is None)


def _pages(runtime, **filters):
    query = dict(filters, limit=200)
    while True:
        page = runtime.agent.relay("/v1/catalog?" + urlencode(query))
        yield page
        if not page.get("next_cursor"):
            return
        query["cursor"] = page["next_cursor"]


def _source(runtime, evidence, preferred):
    kind = evidence.get("kind")
    if kind not in ("dataset", "collection") or not grants.is_digest(evidence.get("fingerprint")):
        raise ClusterError("source_mismatch")
    queries = [{"asset": preferred}] if grants.is_digest(preferred) else []
    preferred_seen = False
    for query in [*queries, {"kind": kind}]:
        for page in _pages(runtime, **query):
            for asset in page["assets"]:
                if asset["asset_id"] == preferred:
                    preferred_seen = True
                if asset["kind"] != kind:
                    continue
                for alias in asset["aliases"]:
                    summary = alias.get("summary") or {}
                    accepted = (summary.get("fingerprint"), summary.get("previous_selection_fingerprint"),
                                summary.get("archived_selection_fingerprint"))
                    if not alias.get("usable_for_training") or evidence["fingerprint"] not in accepted:
                        continue
                    if any(evidence.get(k) and summary.get(k) != evidence[k] for k in HASHES[1:]
                           if kind == "dataset" or summary.get(k) is not None):
                        continue
                    return asset["asset_id"], dict(kind=kind, **{k: evidence.get(k) or summary.get(k) for k in HASHES})
    # An immutable input can lose its last replica after evaluation. The coordinator can still
    # acknowledge a verified result for the model and this input without requesting another transfer.
    if queries and not preferred_seen and (kind == "collection" or all(grants.is_digest(evidence.get(k)) for k in HASHES)):
        return preferred, dict(kind=kind, **{k: evidence.get(k) for k in HASHES})
    raise ClusterError("source_mismatch")


def snapshot(runtime, body):
    params = body["params"]
    jobs._fields(params, ("model_asset_id", "threads"), ("force",))
    aid = params["model_asset_id"]
    jobs._require(grants.is_digest(aid) and jobs._uint(params["threads"]) and params["threads"] > 0)
    if "force" in params:
        jobs._require(type(params["force"]) is bool)
    histories = []
    model = None
    for page in _pages(runtime, asset=aid):
        histories.extend(h for h in page["histories"] if h.get("result_asset_id") == aid)
        model = next((a for a in page["assets"] if a["asset_id"] == aid and a["kind"] == "training_result"), model)
    if model is None or model["schema"] not in ("stage9-sensor/1", "stage9-split/1"):
        raise ClusterError("pretrained_mismatch")
    for history in histories:
        summary = history.get("summary") or {}
        evidence = history.get("input") or {}
        if grants.is_digest(summary.get("sha256")) and grants.is_digest(evidence.get("fingerprint")):
            source_id, source = _source(runtime, evidence, evidence.get("asset_id") or summary.get("input_asset_id"))
            frozen = dict(model_sha256=summary["sha256"], source=source, threads=params["threads"])
            if params.get("force"):
                frozen["force"] = True
            return jobs.validate_spec(dict(format=jobs.FORMAT, kind="evaluate_model", target_node_id=body["target_node_id"],
                                           inputs=dict(model=aid, source=source_id), params=frozen))
    raise ClusterError("source_mismatch")


def available(conn, model):
    return conn.execute("""SELECT x.asset_id, x.item, x.origin_node_id FROM aliases x JOIN assets a USING(asset_id)
        WHERE x.kind='evaluation' AND a.kind='evaluation_result' AND json_extract(a.dependencies,'$.training_result')=?
          AND json_extract(x.item,'$.availability')='confirmed'
          AND EXISTS(SELECT 1 FROM replicas r JOIN nodes n USING(node_id)
                     WHERE r.asset_id=a.asset_id AND r.availability='confirmed' AND n.revoked=0)
        ORDER BY x.observed_at DESC, x.asset_id DESC""", (model,))


def matching_asset(conn, spec):
    params = spec["params"]
    source = params["source"]
    for row in available(conn, spec["inputs"]["model"]):
        summary = json.loads(row["item"]).get("summary") or {}
        if (summary.get("checkpoint_sha256") == params["model_sha256"]
                and all(grants.is_digest(summary.get(k)) and (source[k] is None or summary[k] == source[k]) for k in HASHES)):
            return row["asset_id"]
    return None


def active_job(conn, spec):
    # The coordinator checks the requested placement and reserves the job in one transaction.
    return conn.execute("""SELECT job_id,target_node_id FROM jobs WHERE kind='evaluate_model'
        AND target_node_id=? AND json_extract(spec,'$.params.threads')=?
        AND status IN ('queued','preparing','running','publishing') AND cancel_requested=0
        AND json_extract(spec,'$.inputs.model')=? AND json_extract(spec,'$.inputs.source')=?
        AND json_extract(spec,'$.params.model_sha256')=?
        AND json_extract(spec,'$.params.source')=? ORDER BY created_at,rowid LIMIT 1""",
        (spec["target_node_id"], spec["params"]["threads"], spec["inputs"]["model"], spec["inputs"]["source"],
         spec["params"]["model_sha256"], jobs.canonical_bytes(spec["params"]["source"]).decode())).fetchone()


def prepare(runtime, attempt):
    from srcs.datasets.metadata import sha256_file
    from ..stage9_checkpoints import inspect_checkpoint
    from ..stage9_sources import training_source
    from .imports import _model
    from .training_exec import _save_transfers, _transfer

    spec = attempt["spec"]
    jobs.validate_spec(spec)
    if jobs.request_digest(spec) != attempt["request_sha256"]:
        raise ClusterError("unsupported_spec")
    inputs, params = spec["inputs"], spec["params"]
    source = params["source"]
    ids = json.loads(attempt.get("transfer_request_id") or "{}")
    leased = {}
    with ExitStack() as pins:
        for name, kind in (("model", "training_result"), ("source", source["kind"])):
            asset = inputs[name]
            pending = _transfer(runtime, attempt, name, asset, ids)
            if pending:
                return pending
            try:
                leased[name] = pins.enter_context(runtime.store.asset_resolver.lease(asset, kind))
            except FileNotFoundError:
                ids.pop(name, None)
                _save_transfers(runtime, attempt, ids)
                return dict(phase="input_transfer", stage="waiting", reason="missing_input",
                            summary=dict(asset_id=asset, received_bytes=0, total_bytes=0))
        root, info, _ = leased["model"]
        origin = info["origin"]
        try:
            run = inspect_checkpoint(root, identifier=origin["run_id"], web=origin["web"], expected_sha256=params["model_sha256"])
            run_id = (origin["run_id"] if info["source"] == "cluster_origin"
                      else _model(inputs["model"], root, info, runtime.store))
        except (FileNotFoundError, ValueError, KeyError):
            raise ClusterError("pretrained_mismatch") from None
        recorded = run.training_source or {}
        source_id = "asset:" + inputs["source"]
        if recorded.get("kind") != source["kind"] or recorded.get("fingerprint") != source["fingerprint"]:
            raise ClusterError("source_mismatch")
        with TemporaryDirectory(dir=runtime.training.folder, prefix=".checking-") as tmp:
            try:
                with training_source(runtime.store, source["kind"], source_id, stage=Path(tmp),
                                     evaluation_fingerprint=recorded["fingerprint"]) as (actual, root, _):
                    hashes = sha256_file(root / "manifest.json"), sha256_file(root / "split_lock.json")
                    if (actual["fingerprint"] != source["fingerprint"] or hashes != (run.manifest_sha256, run.split_sha256)
                            or any(source[k] is not None and source[k] != digest for k, digest in zip(HASHES[1:], hashes))):
                        raise ClusterError("source_mismatch")
            except (FileNotFoundError, ValueError, KeyError):
                raise ClusterError("source_mismatch") from None
        cluster = {k: attempt[k] for k in ("attempt_id", "job_id", "request_sha256", "issuer_node_id")}
        cluster["origin"] = {k: origin.get(k) for k in ("node_id", "local_id")}
        with getattr(runtime.store, "registration", nullcontext)(), runtime.training.lock:
            runtime.training.submit_evaluation(run_id, threads=params["threads"], force=params.get("force", False),
                source_kind=source["kind"], source_id=source_id, model_asset=inputs["model"],
                checkpoint_sha256=params["model_sha256"], job_id=attempt["local_id"], cluster=cluster)
            runtime.training.retain_inputs(attempt["local_id"], pins)
    return None
