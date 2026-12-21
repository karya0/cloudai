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
<output dir>/dgd-run.json (atomic replace) and is appended to one per-user index (append-only JSON lines; the
latest line per UID wins). The reaper deletes every open record past its deadline by UID precondition only, inside
the recorded kubeconfig, context and namespace, verifies absence, then marks it done. It runs before each create,
on demand (`cloudai reap-dgds`) and from a wake hook.
"""

from __future__ import annotations

import datetime
import json
import logging
import math
import os
from collections.abc import Callable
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


def check_gpu_budget(search_dirs: list[Path], time_limit_seconds: float | None) -> tuple[Path, int]:
    """
    Refuse unless time_limit x gpu_count <= hard_stop_gpu_hours of the first gpu-approval.json in search_dirs.

    Returns the approval path and its gpu_count. Compared in hours, with a relative tolerance so that an exact fit
    (e.g. 20 min x 1 GPU against 0.3333333333333333) passes.
    """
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
    if time_limit_seconds is None or time_limit_seconds <= 0:
        raise GpuBudgetError("ai_dynamo_k8s needs a positive time_limit to check the GPU-hour cap; refusing to create")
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


def _append_index(record: dict[str, Any], index: Path) -> None:
    index.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, sort_keys=True) + "\n").encode()
    fd = os.open(index, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        view = memoryview(line)
        while view:
            view = view[os.write(fd, view) :]
    finally:
        os.close(fd)


def _write_output_record(record: dict[str, Any]) -> None:
    out = Path(record["output_path"])
    if not out.is_dir():
        return
    path = out / RUN_RECORD_FILE_NAME
    tmp = out / f".{RUN_RECORD_FILE_NAME}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    os.replace(tmp, path)


def save_record(record: dict[str, Any], index: Path | None = None) -> None:
    """Append the record to the index first (what the reaper reads), then replace the output dir's copy."""
    _append_index(record, index or index_path())
    _write_output_record(record)


def mark_done(record: dict[str, Any], note: str, index: Path | None = None) -> dict[str, Any]:
    done = {**record, "status": "done", "note": note, "updated": _iso(utcnow())}
    save_record(done, index)
    return done


def latest_records(index: Path | None = None) -> dict[str, dict[str, Any]]:
    """Return the latest record per UID; unreadable lines are skipped with a warning."""
    path = index or index_path()
    records: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return records
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            records[rec["uid"]] = rec
        except Exception:
            logging.warning(f"{path}:{n}: unreadable run record skipped")
    return records


def _clients(record: dict[str, Any]) -> Clients:
    if not record.get("kube_context") or not record.get("kube_config_path"):
        raise RuntimeError("record has no kube_context or kube_config_path; never falling back to current-context")
    core_v1, _, custom = api_clients(Path(record["kube_config_path"]), record["kube_context"])
    return custom, core_v1


def reap_record(record: dict[str, Any], clients: Clients) -> str | None:
    """
    Delete one recorded DGD by UID precondition and verify absence.

    Returns the note for a done record, or None when the removal is not verified (the record stays open).
    """
    custom, core_v1 = clients
    name, uid, ns = record["name"], record["uid"], record["namespace"]
    version = KubernetesSystem._dgd_version(record.get("api_version") or "")
    selector = f"{DGD_NAME_LABEL}={name}" + (f",{RUN_ID_LABEL}={record['run_id']}" if record.get("run_id") else "")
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
            return f"UID mismatch: '{name}' now has uid {live_uid}; not deleted"
        try:
            _retry_transient(
                f"Deleting DynamoGraphDeployment '{name}'",
                lambda: delete_dgd_by_uid(custom, ns, name, version, uid, request_timeout=CLEANUP_REQUEST_TIMEOUT),
            )
        except lazy.k8s.client.ApiException as exc:
            if exc.status == 409:
                return f"UID mismatch on delete (409): '{name}' is no longer uid {uid}; not deleted"
            raise
        deleted = "deleted by UID precondition"
    try:
        wait_for_dgd_removal(custom, core_v1, ns, name, version, uid, selector)
    except TimeoutError as exc:
        logging.error(f"DGD '{name}' (uid={uid}) in {ns}: {exc}; record stays open")
        return None
    return f"{deleted}; absence verified (DGD and run pods)"


def reap(
    index: Path | None = None,
    now: datetime.datetime | None = None,
    clients_for: Callable[[dict[str, Any]], Clients] = _clients,
) -> int:
    """Reap every open record past its deadline. Returns how many such records are still open afterwards."""
    now = now or utcnow()
    unresolved = 0
    for rec in latest_records(index).values():
        if rec.get("status") != "open":
            continue
        try:
            if datetime.datetime.fromisoformat(rec["deadline"]) > now:
                continue
            note = reap_record(rec, clients_for(rec))
        except Exception as exc:
            logging.error(f"Reaping DGD '{rec.get('name')}' (uid={rec.get('uid')}) failed: {type(exc).__name__}: {exc}")
            note = None
        if note is None:
            unresolved += 1
            continue
        logging.info(f"DGD '{rec['name']}' (uid={rec['uid']}) in {rec['namespace']}: {note}")
        mark_done(rec, note, index)
    return unresolved
