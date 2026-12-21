# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Run records of created ai_dynamo_k8s DynamoGraphDeployments, the GPU-hour refusal, and a reaper.

At create, a record (name, UID, namespace, context, T0, deadline = T0 + time_limit, gpu_count, status) goes to
<output dir>/dgd-run.json (written once, never rewritten: output dirs are evidence) and is appended to one per-user
index (append-only JSON lines, one write per line; the latest line per UID wins; state changes are appended there
only). The reaper deletes every open record past its deadline by UID precondition only, inside
the recorded kubeconfig, context and namespace, verifies absence, then marks it done. It runs before each create,
on demand (`cloudai reap-dgds`) and from a wake hook.
"""

from __future__ import annotations

import datetime
import json
import logging
import math
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cloudai.util.lazy_imports import lazy

from .kubernetes_job import RUN_ID_LABEL
from .kubernetes_system import (
    CLEANUP_REQUEST_TIMEOUT,
    DGD_NAME_LABEL,
    KubernetesSystem,
    _retry_transient,
    api_clients,
    delete_dgd_by_uid,
    read_dgd,
    wait_for_dgd_removal,
)

if TYPE_CHECKING:
    import kubernetes as k8s

RUN_RECORD_FILE_NAME = "dgd-run.json"
APPROVAL_FILE_NAME = "gpu-approval.json"
INDEX_ENV = "CLOUDAI_DGD_RUNS_INDEX"
DEFAULT_INDEX = "~/.cloudai/dgd-runs.jsonl"

Clients = tuple["k8s.client.CustomObjectsApi", "k8s.client.CoreV1Api"]


class GpuBudgetError(ValueError):
    """The run's time_limit x gpu_count exceeds, or cannot be checked against, the approved GPU-hour cap."""


def index_path() -> Path:
    return Path(os.environ.get(INDEX_ENV) or DEFAULT_INDEX).expanduser()


def utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _iso(t: datetime.datetime) -> str:
    return t.astimezone(datetime.timezone.utc).isoformat(timespec="seconds")


GPU_RESOURCES = ("nvidia.com/gpu", "gpu")


def _gpu_quantity(resources: Any, where: str) -> int:
    """GPUs one resources block asks for (limit, else request); a value that is not a whole number refuses."""
    for section in ("limits", "requests"):
        block = (resources or {}).get(section) or {}
        values = []
        for key in (k for k in GPU_RESOURCES if k in block):
            try:
                value = int(str(block[key]).strip())
            except ValueError as e:
                raise GpuBudgetError(f"{where}: unreadable GPU quantity {block[key]!r}; refusing to create") from e
            if value < 0:
                raise GpuBudgetError(f"{where}: negative GPU quantity {value}; refusing to create")
            values.append(value)
        if values:
            return max(values)
    return 0


GPU_DEVICE_CLASS = "gpu.nvidia.com"
ClaimTemplates = Mapping[str, Any]


def claim_template_names(spec: dict[str, Any]) -> set[str]:
    """Names of the ResourceClaimTemplates the DGD's pod specs reference."""
    names: set[str] = set()
    for comp in (spec.get("spec") or {}).get("components") or []:
        pod = (comp.get("podTemplate") or {}).get("spec") or {}
        for claim in pod.get("resourceClaims") or []:
            if claim.get("resourceClaimTemplateName"):
                names.add(claim["resourceClaimTemplateName"])
    return names


def read_claim_templates(custom: Any, namespace: str, names: set[str]) -> dict[str, Any]:
    """Read the named ResourceClaimTemplates (a DGD only names them; the device counts live in the namespace)."""
    found: dict[str, Any] = {}
    for name in sorted(names):
        try:
            found[name] = custom.get_namespaced_custom_object(
                "resource.k8s.io", "v1", namespace, "resourceclaimtemplates", name, _request_timeout=30
            )
        except Exception as exc:
            raise GpuBudgetError(
                f"ResourceClaimTemplate {name!r} cannot be read ({type(exc).__name__}); refusing to create"
            ) from exc
    return found


def _claim_gpus(claim: dict[str, Any], templates: ClaimTemplates | None, where: str) -> int:
    """GPUs one pod-level resourceClaim yields; a claim whose count cannot be resolved refuses."""
    cname = claim.get("name")
    tname = claim.get("resourceClaimTemplateName")
    if not tname or templates is None or tname not in templates:
        raise GpuBudgetError(
            f"{where}: resourceClaim {cname!r} ({tname or claim.get('resourceClaimName')!r}) has no "
            "ResourceClaimTemplate to count GPUs from; refusing to create"
        )
    devices = (((templates[tname].get("spec") or {}).get("spec") or {}).get("devices")) or {}
    total = 0
    for req in devices.get("requests") or []:
        body = req.get("exactly") or req
        if "firstAvailable" in req:
            raise GpuBudgetError(f"{where}: claim {cname!r} ({tname}) uses firstAvailable; refusing to create")
        if body.get("deviceClassName") != GPU_DEVICE_CLASS:
            continue
        mode, count = body.get("allocationMode", "ExactCount"), body.get("count", 1)
        if mode != "ExactCount" or isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise GpuBudgetError(
                f"{where}: claim {cname!r} ({tname}) has allocationMode {mode!r}, count {count!r}; GPUs not countable; "
                "refusing to create"
            )
        total += count
    return total


def dgd_gpu_count(spec: dict[str, Any], claim_templates: ClaimTemplates | None = None) -> int:
    """
    GPUs the DGD asks for: per component, max(replicas, 1) x nodeCount x (GPUs per pod), summed.

    Per pod: the nvidia.com/gpu limits/requests of its containers plus the GPU devices of its DRA resourceClaims
    (counted through claim_templates, by template name). replicas is floored at 1 as a conservative upper bound: a
    zero-replica component (e.g. a GaaS consumer) may start while the producer is still active, so it is in the peak.
    """
    total = 0
    for comp in (spec.get("spec") or {}).get("components") or []:
        name = comp.get("name")
        where = f"component {name!r}"
        replicas = comp.get("replicas", 1)
        nodes = (comp.get("multinode") or {}).get("nodeCount", 1)
        if not all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in (replicas, nodes)):
            raise GpuBudgetError(f"component {name!r}: replicas/nodeCount must be whole numbers; refusing to create")
        pod = (comp.get("podTemplate") or {}).get("spec") or {}
        main = sum(_gpu_quantity(c.get("resources"), where) for c in pod.get("containers") or [])
        init = max((_gpu_quantity(c.get("resources"), where) for c in pod.get("initContainers") or []), default=0)
        dra = sum(_claim_gpus(c, claim_templates, where) for c in pod.get("resourceClaims") or [])
        per_pod = max(main, init) + _gpu_quantity(comp.get("resources"), where) + dra
        total += max(replicas, 1) * nodes * per_pod
    return total


def _load_approval(search_dirs: list[Path]) -> tuple[Path, int, float]:
    approval = next((d / APPROVAL_FILE_NAME for d in search_dirs if (d / APPROVAL_FILE_NAME).is_file()), None)
    if approval is None:
        raise GpuBudgetError(f"No {APPROVAL_FILE_NAME} in {', '.join(map(str, search_dirs))}; refusing to create")
    try:
        data = json.loads(approval.read_text())
    except Exception as e:
        raise GpuBudgetError(f"{approval} is not valid JSON ({type(e).__name__}); refusing to create") from e
    if not isinstance(data, dict):
        raise GpuBudgetError(f"{approval} is not a JSON object; refusing to create")
    gpus, cap = data.get("gpu_count"), data.get("hard_stop_gpu_hours")
    if isinstance(gpus, bool) or not isinstance(gpus, int) or gpus <= 0:
        raise GpuBudgetError(f"{approval} needs a positive integer gpu_count (got {gpus!r}); refusing to create")
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap) or cap <= 0:
        raise GpuBudgetError(f"{approval} needs a positive hard_stop_gpu_hours (got {cap!r}); refusing to create")
    return approval, gpus, cap


def check_gpu_budget(
    search_dirs: list[Path],
    time_limit_seconds: float | None,
    dgd_spec: dict[str, Any] | None = None,
    claim_templates: ClaimTemplates | None = None,
) -> tuple[Path, int]:
    """
    Refuse unless time_limit x GPUs <= hard_stop_gpu_hours of the first gpu-approval.json in search_dirs.

    Without dgd_spec the GPUs are the approval's gpu_count. With it they are what the DGD requests (sum over its
    components): the DGD asking for more than the approval, or for none, refuses. Returns the approval path and the
    GPU count used. Compared in hours, with a relative tolerance so that an exact fit (20 min x 1 GPU against
    0.3333333333333333) passes.
    """
    approval, gpus, cap = _load_approval(search_dirs)
    if time_limit_seconds is None or time_limit_seconds <= 0:
        raise GpuBudgetError("ai_dynamo_k8s needs a positive time_limit to check the GPU-hour cap; refusing to create")
    if dgd_spec is not None:
        requested = dgd_gpu_count(dgd_spec, claim_templates)
        if requested <= 0:
            raise GpuBudgetError("The DGD requests no GPUs, so its GPU count cannot be checked; refusing to create")
        if requested > gpus:
            raise GpuBudgetError(
                f"The DGD requests {requested} GPUs but {approval} approves gpu_count {gpus}; refusing to create"
            )
        gpus = requested
    need = time_limit_seconds / 3600 * gpus
    if need > cap and not math.isclose(need, cap, rel_tol=1e-9):
        raise GpuBudgetError(
            f"time_limit {time_limit_seconds / 3600:.4g} h x gpu_count {gpus} = {need:.4g} GPU-h exceeds "
            f"hard_stop_gpu_hours {cap:.4g} in {approval}; refusing to create"
        )
    return approval, gpus


def new_record(
    *,
    created: dict[str, Any],
    system: KubernetesSystem,
    api_version: str,
    t0: datetime.datetime,
    time_limit_seconds: float,
    gpu_count: int,
    output_path: Path,
) -> dict[str, Any]:
    meta = created["metadata"]
    return {
        "name": meta["name"],
        "uid": meta["uid"],
        "namespace": system.default_namespace,
        "kube_context": system.kube_context,
        "kube_config_path": str(system.effective_kube_config_path),
        "api_version": api_version,
        "run_id": (meta.get("labels") or {}).get(RUN_ID_LABEL),
        "t0": _iso(t0),
        "deadline": _iso(t0 + datetime.timedelta(seconds=time_limit_seconds)),
        "time_limit_seconds": time_limit_seconds,
        "gpu_count": gpu_count,
        "output_path": str(output_path.absolute()),
        "status": "open",
        "note": "",
        "updated": _iso(utcnow()),
    }


def check_index_writable(index: Path | None = None) -> None:
    """Refuse (OSError) before a create when the index cannot be opened for append."""
    path = index or index_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    os.close(os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600))
    if not os.access(path, os.W_OK):
        raise PermissionError(f"{path} is not writable")


def _append_index(record: dict[str, Any], index: Path) -> None:
    """Append one complete line with a single write call; a short write is an error."""
    index.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, sort_keys=True) + "\n").encode()
    fd = os.open(index, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        written = os.write(fd, line)
    finally:
        os.close(fd)
    if written != len(line):
        raise OSError(f"short write to {index}: {written} of {len(line)} bytes")


def _write_output_record(record: dict[str, Any]) -> None:
    """Write dgd-run.json once (exclusive link); an existing record is never replaced."""
    out = Path(record["output_path"])
    if not out.is_dir():
        return
    path = out / RUN_RECORD_FILE_NAME
    tmp = out / f".{RUN_RECORD_FILE_NAME}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def save_record(record: dict[str, Any], index: Path | None = None) -> None:
    """At create: append the record to the index first (what the reaper reads), then write the output dir's copy."""
    _append_index(record, index or index_path())
    _write_output_record(record)


def mark_done(record: dict[str, Any], note: str, index: Path | None = None) -> dict[str, Any]:
    """Append a done event for the record's UID to the index; the output dir's dgd-run.json is not touched."""
    done = {**record, "status": "done", "note": note, "updated": _iso(utcnow())}
    _append_index(done, index or index_path())
    return done


def read_index(index: Path | None = None) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Return the latest record per UID and one message per unreadable line (or for an unreadable index)."""
    path = index or index_path()
    records: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    if not path.exists():
        return records, errors
    try:
        text = path.read_text()
    except OSError as exc:
        return records, [f"{path}: cannot read the run index ({type(exc).__name__}: {exc})"]
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if not isinstance(rec, dict) or not isinstance(rec.get("uid"), str):
                raise ValueError("not a run record")
            if rec.get("status") not in ("open", "done"):
                raise ValueError(f"unknown status {rec.get('status')!r}")
            records[rec["uid"]] = rec
        except Exception as exc:
            errors.append(f"{path}:{n}: unreadable run record ({type(exc).__name__}: {exc})")
    return records, errors


def latest_records(index: Path | None = None) -> dict[str, dict[str, Any]]:
    """Return the latest record per UID (read_index without the errors)."""
    return read_index(index)[0]


def _clients(record: dict[str, Any]) -> Clients:
    if not record.get("kube_context") or not record.get("kube_config_path"):
        raise RuntimeError("record has no kube_context or kube_config_path; never falling back to current-context")
    core_v1, _, custom = api_clients(Path(record["kube_config_path"]), record["kube_context"])
    return custom, core_v1


def pods_remaining(core_v1: k8s.client.CoreV1Api, namespace: str, selector: str) -> int:
    pods = _retry_transient(
        "Listing pods of the recorded run",
        lambda: core_v1.list_namespaced_pod(
            namespace=namespace, label_selector=selector, _request_timeout=CLEANUP_REQUEST_TIMEOUT
        ),
    )
    return len(pods.items)


def _selector(record: dict[str, Any]) -> str:
    return f"{DGD_NAME_LABEL}={record['name']}" + (
        f",{RUN_ID_LABEL}={record['run_id']}" if record.get("run_id") else ""
    )


def _mismatch(record: dict[str, Any], core_v1: k8s.client.CoreV1Api, note: str) -> str | None:
    """Handle a name that belongs to another graph now: never delete; done only once no pod of the run remains."""
    left = pods_remaining(core_v1, record["namespace"], _selector(record))
    if left:
        logging.error(
            f"DGD '{record['name']}' (uid={record['uid']}): {note}; {left} pod(s) of the run remain; stays open"
        )
        return None
    return f"{note}; no pods of the run remain"


def reap_record(record: dict[str, Any], clients: Clients) -> str | None:
    """
    Delete one recorded DGD by UID precondition and verify absence.

    Returns the note for a done record, or None when the removal is not verified (the record stays open).
    """
    custom, core_v1 = clients
    name, uid, ns = record["name"], record["uid"], record["namespace"]
    version = KubernetesSystem._dgd_version(record.get("api_version") or "")
    selector = _selector(record)
    try:
        live = _retry_transient(
            f"Reading DynamoGraphDeployment '{name}'",
            lambda: read_dgd(custom, ns, name, version, CLEANUP_REQUEST_TIMEOUT),
        )
    except lazy.k8s.client.ApiException as exc:
        if exc.status != 404:
            raise
        deleted = "absent (404)"
    else:
        live_uid = (live.get("metadata") or {}).get("uid")
        if live_uid != uid:
            return _mismatch(record, core_v1, f"UID mismatch: '{name}' now has uid {live_uid}; not deleted")
        try:
            _retry_transient(
                f"Deleting DynamoGraphDeployment '{name}'",
                lambda: delete_dgd_by_uid(custom, ns, name, version, uid, request_timeout=CLEANUP_REQUEST_TIMEOUT),
            )
        except lazy.k8s.client.ApiException as exc:
            if exc.status == 409:
                return _mismatch(
                    record, core_v1, f"UID mismatch on delete (409): '{name}' is no longer uid {uid}; not deleted"
                )
            raise
        deleted = "deleted by UID precondition"
    try:
        wait_for_dgd_removal(custom, core_v1, ns, name, version, uid, selector)
    except TimeoutError as exc:
        logging.error(f"DGD '{name}' (uid={uid}) in {ns}: {exc}; record stays open")
        return None
    return f"{deleted}; absence verified (DGD and run pods)"


def _describe(record: dict[str, Any], reason: str) -> str:
    return (
        f"DGD '{record.get('name')}' (uid={record.get('uid')}, namespace {record.get('namespace')}, "
        f"output {record.get('output_path')}): {reason}"
    )


def reap(
    index: Path | None = None,
    now: datetime.datetime | None = None,
    clients_for: Callable[[dict[str, Any]], Clients] = _clients,
) -> list[str]:
    """
    Reap every open record past its deadline.

    Returns one message per problem: an unreadable index or index line, and each past-deadline record still open
    afterwards. Empty means every expired graph is verified gone and the index is clean.
    """
    now = now or utcnow()
    records, problems = read_index(index)
    for message in problems:
        logging.error(message)
    for rec in records.values():
        if rec.get("status") != "open":
            continue
        try:
            if datetime.datetime.fromisoformat(rec["deadline"]) > now:
                continue
            note = reap_record(rec, clients_for(rec))
            reason = "removal not verified"
        except Exception as exc:
            logging.error(f"Reaping DGD '{rec.get('name')}' (uid={rec.get('uid')}) failed: {type(exc).__name__}: {exc}")
            note, reason = None, f"{type(exc).__name__}: {exc}"
        if note is None:
            problems.append(_describe(rec, reason))
            continue
        logging.info(f"DGD '{rec['name']}' (uid={rec['uid']}) in {rec['namespace']}: {note}")
        mark_done(rec, note, index)
    return problems


def close_record(
    uid: str,
    index: Path | None = None,
    clients_for: Callable[[dict[str, Any]], Clients] = _clients,
) -> str:
    """
    Close an open record by hand (`cloudai reap-dgds --mark-done UID`), only once the recorded DGD is verified absent.

    Absent means the name reads 404 or now holds another UID in the recorded context and namespace. Raises
    LookupError for an unknown UID and RuntimeError when the DGD still exists.
    """
    record = read_index(index)[0].get(uid)
    if record is None:
        raise LookupError(f"No run record with uid {uid} in the index")
    if record.get("status") != "open":
        return "already done"
    custom, core_v1 = clients_for(record)
    name, ns = record["name"], record["namespace"]
    version = KubernetesSystem._dgd_version(record.get("api_version") or "")
    try:
        live = _retry_transient(
            f"Reading DynamoGraphDeployment '{name}'",
            lambda: read_dgd(custom, ns, name, version, CLEANUP_REQUEST_TIMEOUT),
        )
    except lazy.k8s.client.ApiException as exc:
        if exc.status != 404:
            raise
        state = "absent (404)"
    else:
        live_uid = (live.get("metadata") or {}).get("uid")
        if live_uid == uid:
            raise RuntimeError(f"DGD '{name}' (uid={uid}) still exists in {ns}; not closing the record")
        state = f"name now has uid {live_uid}"
    left = pods_remaining(core_v1, ns, _selector(record))
    note = f"closed by hand (--mark-done): recorded DGD {state}; {left} pod(s) of the run were left"
    mark_done(record, note, index)
    return note
