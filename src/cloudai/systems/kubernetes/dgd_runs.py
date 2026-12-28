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
on demand (`cloudai reap-dgds`), from a wake hook, and as a detached one-shot per graph scheduled at create for its
deadline (`cloudai reap-dgds --uid UID --not-before DEADLINE`), which survives the run's process dying. At create,
<output dir>/CLEANUP.txt gets one self-contained `cloudai reap-dgds --uid UID --now ...` line for removal by hand.

gpu-approval.json (written by `cloudai approval-write`) is read from the run's --output-dir only and must name the
scenario and that directory. DGD_SAFEGUARDS_VERSION marks this safeguards line (cleanup-timeout, after 76ad23c6):
the writer stamps it into the approval, every create refuses an approval with a missing or different marker, and
dgd-run.json records it. It is a package constant, not a git lookup (installs have no .git). An older cloudai
ignores the marker, so the proof that a graph was created by this line is the marker in its dgd-run.json.
"""

from __future__ import annotations

import datetime
import json
import logging
import math
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeGuard

from cloudai.util.lazy_imports import lazy

from .kubernetes_job import RUN_ID_LABEL
from .kubernetes_system import (
    CLEANUP_REQUEST_TIMEOUT,
    DGD_NAME_LABEL,
    DRIVER_CLEANUP_TIMEOUT,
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
CLEANUP_FILE_NAME = "CLEANUP.txt"
INDEX_ENV = "CLOUDAI_DGD_RUNS_INDEX"
DEFAULT_INDEX = "~/.cloudai/dgd-runs.jsonl"
# Bump when a create-time safeguard changes; approvals stamped with another value are refused.
DGD_SAFEGUARDS_VERSION = 2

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


def _positive_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _positive_hours(value: Any) -> TypeGuard[float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def load_approval(output_dir: Path, run_name: str) -> tuple[Path, int, float]:
    """
    Read <output_dir>/gpu-approval.json, never any other place, and refuse unless it binds this run.

    Bound means: it names run_name (the scenario name) and output_dir (resolved), and carries this code's
    DGD_SAFEGUARDS_VERSION. Returns the path, gpu_count and hard_stop_gpu_hours.
    """
    out = output_dir.resolve()
    approval = out / APPROVAL_FILE_NAME
    if not approval.is_file():
        raise GpuBudgetError(
            f"No {APPROVAL_FILE_NAME} in the run's output dir {out} (write it with `cloudai approval-write`); "
            "refusing to create"
        )
    try:
        data = json.loads(approval.read_text())
    except Exception as e:
        raise GpuBudgetError(f"{approval} is not valid JSON ({type(e).__name__}); refusing to create") from e
    if not isinstance(data, dict):
        raise GpuBudgetError(f"{approval} is not a JSON object; refusing to create")
    marker = data.get("dgd_safeguards_version")
    if not _positive_int(marker):
        raise GpuBudgetError(f"{approval} has no dgd_safeguards_version (got {marker!r}); refusing to create")
    if marker != DGD_SAFEGUARDS_VERSION:
        older = "older" if marker < DGD_SAFEGUARDS_VERSION else "newer"
        raise GpuBudgetError(
            f"{approval} has dgd_safeguards_version {marker}, {older} than this cloudai's {DGD_SAFEGUARDS_VERSION}; "
            "refusing to create"
        )
    if data.get("run_name") != run_name:
        raise GpuBudgetError(
            f"{approval} names run {data.get('run_name')!r}, not this run {run_name!r}; refusing to create"
        )
    if data.get("output_dir") != str(out):
        raise GpuBudgetError(
            f"{approval} names output dir {data.get('output_dir')!r}, not this run's {str(out)!r}; refusing to create"
        )
    gpus, cap = data.get("gpu_count"), data.get("hard_stop_gpu_hours")
    if not _positive_int(gpus):
        raise GpuBudgetError(f"{approval} needs a positive integer gpu_count (got {gpus!r}); refusing to create")
    if not _positive_hours(cap):
        raise GpuBudgetError(f"{approval} needs a positive hard_stop_gpu_hours (got {cap!r}); refusing to create")
    return approval, gpus, cap


def _require_limit(time_limit_seconds: float | None, what: str) -> float:
    if time_limit_seconds is None or time_limit_seconds <= 0:
        raise GpuBudgetError(f"{what} needs a positive time_limit to check the GPU-hour cap; refusing to create")
    return time_limit_seconds


def _dgd_gpus(approval: Path, approved: int, dgd_spec: dict[str, Any], claim_templates: ClaimTemplates | None) -> int:
    requested = dgd_gpu_count(dgd_spec, claim_templates)
    if requested <= 0:
        raise GpuBudgetError("The DGD requests no GPUs, so its GPU count cannot be checked; refusing to create")
    if requested > approved:
        raise GpuBudgetError(
            f"The DGD requests {requested} GPUs but {approval} approves gpu_count {approved}; refusing to create"
        )
    return requested


def _over(need: float, cap: float) -> bool:
    """Compare in hours, with a relative tolerance so that an exact fit (20 min x 1 GPU vs 1/3) passes."""
    return need > cap and not math.isclose(need, cap, rel_tol=1e-9)


def check_gpu_budget(
    output_dir: Path,
    run_name: str,
    time_limit_seconds: float | None,
    dgd_spec: dict[str, Any] | None = None,
    claim_templates: ClaimTemplates | None = None,
    committed_gpu_hours: float = 0.0,
) -> tuple[Path, int]:
    """
    Refuse unless committed_gpu_hours + time_limit x GPUs <= hard_stop_gpu_hours of this run's bound approval.

    committed_gpu_hours is what earlier creates of the same run (process) already took, so repeated creates (e.g.
    DSE steps, which swap the scenario's test runs) cannot exceed the cap together. Without dgd_spec the GPUs are the
    approval's gpu_count. With it they are what the DGD requests (sum over its components): the DGD asking for more
    than the approval, or for none, refuses. Returns the approval path and the GPU count used.
    """
    approval, gpus, cap = load_approval(output_dir, run_name)
    limit = _require_limit(time_limit_seconds, "ai_dynamo_k8s")
    if dgd_spec is not None:
        gpus = _dgd_gpus(approval, gpus, dgd_spec, claim_templates)
    need = limit / 3600 * gpus
    if _over(committed_gpu_hours + need, cap):
        raise GpuBudgetError(
            f"time_limit {limit / 3600:.4g} h x gpu_count {gpus} = {need:.4g} GPU-h"
            + (f" plus {committed_gpu_hours:.4g} GPU-h already committed by this run" if committed_gpu_hours else "")
            + f" exceeds hard_stop_gpu_hours {cap:.4g} in {approval}; refusing to create"
        )
    return approval, gpus


PlannedDgd = tuple[str, float | None, dict[str, Any], ClaimTemplates | None]


def check_scenario_budget(output_dir: Path, run_name: str, planned: list[PlannedDgd]) -> float:
    """
    Before the first create: refuse unless the sum over the scenario's DGD tests of time_limit x DGD GPUs fits.

    planned holds (test name, time_limit seconds, rendered DGD spec, its claim templates) per DGD test. Each DGD
    must also fit the approval's gpu_count. Returns the GPU-hours the scenario may spend.
    """
    approval, gpus, cap = load_approval(output_dir, run_name)
    total, parts = 0.0, []
    for name, limit, spec, templates in planned:
        hours = _require_limit(limit, f"test {name!r}") / 3600
        requested = _dgd_gpus(approval, gpus, spec, templates)
        total += hours * requested
        parts.append(f"{name} {hours:.4g} h x {requested}")
    if _over(total, cap):
        raise GpuBudgetError(
            f"scenario {run_name!r}: sum over tests ({'; '.join(parts)}) = {total:.4g} GPU-h exceeds "
            f"hard_stop_gpu_hours {cap:.4g} in {approval}; refusing to create"
        )
    return total


def write_approval(
    *,
    output_dir: Path,
    run_name: str,
    gpu_count: int,
    hard_stop_gpu_hours: float,
    approved_by: str,
    decision_reference: str,
) -> Path:
    """Write <output_dir>/gpu-approval.json bound to run_name and output_dir, atomically; never overwrite one."""
    if not run_name or not approved_by.strip() or not decision_reference.strip():
        raise ValueError("run name, approved_by and decision_reference must be non-empty")
    if not _positive_int(gpu_count):
        raise ValueError(f"gpu_count must be a positive integer (got {gpu_count!r})")
    if not _positive_hours(hard_stop_gpu_hours):
        raise ValueError(f"hard_stop_gpu_hours must be positive and finite (got {hard_stop_gpu_hours!r})")
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir.resolve()
    path = out / APPROVAL_FILE_NAME
    data = {
        "run_name": run_name,
        "output_dir": str(out),
        "gpu_count": gpu_count,
        "hard_stop_gpu_hours": hard_stop_gpu_hours,
        "approved_by": approved_by,
        "decision_reference": decision_reference,
        "dgd_safeguards_version": DGD_SAFEGUARDS_VERSION,
        "written_at": _iso(utcnow()),
    }
    tmp = out / f".{APPROVAL_FILE_NAME}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    try:
        os.link(tmp, path)  # FileExistsError if an approval is already there: never replaced
    finally:
        tmp.unlink()
    return path


def new_record(
    *,
    created: dict[str, Any],
    system: KubernetesSystem,
    api_version: str,
    t0: datetime.datetime,
    time_limit_seconds: float,
    gpu_count: int,
    output_path: Path,
    run_name: str | None = None,
    approval: Path | None = None,
) -> dict[str, Any]:
    meta = created["metadata"]
    return {
        "run_name": run_name,
        "approval": str(approval) if approval else None,
        "dgd_safeguards_version": DGD_SAFEGUARDS_VERSION,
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


_popen = subprocess.Popen  # replaced in tests


def spawn_deadline_reap(record: dict[str, Any], index: Path | None = None) -> None:
    """
    Start a detached one-shot `cloudai reap-dgds --uid UID --not-before DEADLINE` for this graph.

    It runs in its own session outside the run's process tree, so it reaps the graph at its deadline even when the
    run dies. Never raises: a failed spawn is logged loudly and the graph stays covered by the wake reaper and the
    reap before every create. Logs go to <index dir>/logs/reap-<uid>.log (default ~/.cloudai/logs).
    """
    uid = record.get("uid")
    try:
        path = (index or index_path()).absolute()
        logs = path.parent / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        argv = [
            sys.executable,
            "-m",
            "cloudai",
            "--log-file",
            str(logs / f"reap-{uid}.debug.log"),
            "reap-dgds",
            "--log-file",
            str(logs / f"reap-{uid}.debug.log"),
            "--index",
            str(path),
            "--uid",
            str(uid),
            "--not-before",
            record["deadline"],
        ]
        with (logs / f"reap-{uid}.log").open("ab") as log:
            proc = _popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=str(logs),
                start_new_session=True,
                close_fds=True,
            )
        logging.info(f"Scheduled the deadline reap of DGD uid={uid} at {record['deadline']} (pid {proc.pid})")
    except Exception:
        logging.exception(
            f"FAILED to schedule the deadline reap of DGD '{record.get('name')}' (uid={uid}); only the wake reaper "
            "and the reap before the next create cover it now"
        )


def cleanup_command(record: dict[str, Any], index: Path | None = None) -> str:
    """One copy-pasteable, idempotent command that removes this graph now, by its recorded UID only."""
    path = (index or index_path()).absolute()
    return shlex.join(
        [
            # Never a bare `cloudai` (PATH-dependent): this interpreter, as the detached reaper. Host/venv-specific.
            sys.executable,
            "-m",
            "cloudai",
            "reap-dgds",
            "--uid",
            record["uid"],
            "--now",
            "--kube-context",
            record["kube_context"],
            "--namespace",
            record["namespace"],
            "--index",
            str(path),
            "--log-file",
            str(path.parent / "logs" / f"reap-{record['uid']}.now.log"),
        ]
    )


def write_cleanup_command(record: dict[str, Any], index: Path | None = None) -> None:
    """Write <output dir>/CLEANUP.txt (once) with cleanup_command and log the same line; never raises."""
    try:
        line = cleanup_command(record, index)
        path = Path(record["output_path"]) / CLEANUP_FILE_NAME
        try:
            with path.open("x") as f:
                f.write(line + "\n")
        except FileExistsError:
            if path.read_text().strip() != line:
                logging.error(f"{path} already exists with a different command; not overwritten. Use: {line}")
                return
        logging.info(
            f"Cleanup command (also in {path}; works from this host and venv only, it uses {sys.executable}): {line}"
        )
    except Exception:
        logging.exception(f"FAILED to write the cleanup command of DGD uid={record.get('uid')}")


def write_unknown_create(output_path: Path, text: str) -> None:
    """Write text to <output dir>/CLEANUP.txt unless the file exists; never raises."""
    try:
        with (output_path / CLEANUP_FILE_NAME).open("x") as f:
            f.write(text + "\n")
    except FileExistsError:
        logging.warning(f"{output_path / CLEANUP_FILE_NAME} already exists; not overwritten")
    except Exception:
        logging.exception(f"Cannot write {CLEANUP_FILE_NAME} in {output_path}")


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
        deleted = "already absent (404)"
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
        # Twice the base budget, as in the in-process cleanup: rev2's graph took longer than 60 s to disappear.
        wait_for_dgd_removal(custom, core_v1, ns, name, version, uid, selector, timeout=2 * DRIVER_CLEANUP_TIMEOUT)
    except TimeoutError as exc:
        logging.error(f"DGD '{name}' (uid={uid}) in {ns}: {exc}; record stays open")
        return None
    return f"{deleted}; absence verified (DGD and run pods)"


def _describe(record: dict[str, Any], reason: str) -> str:
    return (
        f"DGD '{record.get('name')}' (uid={record.get('uid')}, namespace {record.get('namespace')}, "
        f"output {record.get('output_path')}): {reason}"
    )


def _reap_if_due(
    rec: dict[str, Any],
    index: Path | None,
    now: datetime.datetime,
    clients_for: Callable[[dict[str, Any]], Clients],
    force: bool = False,
) -> str | None:
    """Reap one open record if past its deadline (or force); returns a problem message, or None when nothing is left."""
    try:
        if not force and datetime.datetime.fromisoformat(rec["deadline"]) > now:
            return None
        note = reap_record(rec, clients_for(rec))
        reason = "removal not verified"
    except Exception as exc:
        logging.error(f"Reaping DGD '{rec.get('name')}' (uid={rec.get('uid')}) failed: {type(exc).__name__}: {exc}")
        note, reason = None, f"{type(exc).__name__}: {exc}"
    if note is None:
        try:
            logging.error(f"Removal not verified; run this to retry by UID: {cleanup_command(rec, index)}")
        except Exception:
            logging.exception("Could not build the cleanup command")
        return _describe(rec, reason)
    logging.info(f"DGD '{rec['name']}' (uid={rec['uid']}) in {rec['namespace']}: {note}")
    mark_done(rec, note, index)
    return None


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
        problem = _reap_if_due(rec, index, now, clients_for)
        if problem:
            problems.append(problem)
    return problems


def reap_uid(
    uid: str,
    index: Path | None = None,
    not_before: datetime.datetime | None = None,
    clients_for: Callable[[dict[str, Any]], Clients] = _clients,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], datetime.datetime] = utcnow,
    force: bool = False,
    kube_context: str | None = None,
    namespace: str | None = None,
) -> list[str]:
    """
    Wait until not_before (wall clock, in short sleeps so a Mac sleep does not delay it), then reap this UID only.

    force reaps before the record's deadline. kube_context and namespace, when given, must equal the record's (they
    only check; the record's are always used). A record already done is a no-op; other records are never touched.
    Returns the problems, as reap() does.
    """
    if not_before is not None:
        while (left := (not_before - now()).total_seconds()) > 0:
            sleep(min(left, 60.0))
    records, errors = read_index(index)
    for message in errors:
        logging.error(message)
    rec = records.get(uid)
    if rec is None:
        return [f"No run record with uid {uid} in {index or index_path()}"]
    for key, given in (("kube_context", kube_context), ("namespace", namespace)):
        if given is not None and rec.get(key) != given:
            return [_describe(rec, f"recorded {key} is {rec.get(key)!r}, not {given!r}; not reaping")]
    if rec.get("status") != "open":
        logging.info(f"DGD '{rec.get('name')}' (uid={uid}): already absent (record done); nothing to reap")
        return []
    problem = _reap_if_due(rec, index, now(), clients_for, force)
    return [problem] if problem else []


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
