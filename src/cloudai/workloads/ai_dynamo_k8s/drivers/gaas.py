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


from __future__ import annotations

import json
import math
import re
import time
from dataclasses import replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .pods import (
    PLURAL,
    kubectl,
    list_pods,
    owned_graph,
    pod_metadata,
    pod_ready,
    require_same_pod,
    wait_for_pod,
    wait_for_pod_gone,
)

_COMPONENT_NAME = r"^[A-Za-z0-9][A-Za-z0-9-]{0,62}$"
_CLAIM = re.compile(r"\bgaas claim granted slot=(\S+)")

if TYPE_CHECKING:
    from pathlib import Path

    from kubernetes.client import V1Pod

    from .base import DriverContext


class DriverArgs(BaseModel):
    """Run a two-worker handoff on a graph connected to a pre-provisioned Guard."""

    model_config = ConfigDict(extra="forbid")

    producer: str = Field(pattern=_COMPONENT_NAME)
    consumer: str = Field(pattern=_COMPONENT_NAME)
    frontend: str = Field(default="Frontend", pattern=_COMPONENT_NAME)
    guard_selector: str = Field(min_length=1)
    guard_container: str = "supervisor"
    guard_index: int = Field(default=0, ge=0)
    frontend_port: int = Field(default=8000, ge=1, le=65535)
    model: str = Field(min_length=1)
    prompt: str = Field(min_length=1, max_length=16000)
    prompt_repetitions: int = Field(default=1, ge=1, le=64)
    requests: int = Field(default=4, ge=1, le=64)
    max_tokens: int = Field(default=16, ge=1, le=256)
    request_timeout_seconds: float = Field(default=45.0, gt=0, le=180)
    promotion_timeout_seconds: float = Field(default=180.0, gt=0, le=600)

    @model_validator(mode="after")
    def _distinct_components(self) -> DriverArgs:
        if len({self.producer.lower(), self.consumer.lower(), self.frontend.lower()}) != 3:
            raise ValueError("producer, consumer and frontend must be distinct DGD components")
        if (len(self.prompt.encode()) + 1) * self.prompt_repetitions > 65536:
            raise ValueError("Expanded prompt must fit in 64 KiB")
        return self


# Run the HTTP client beside the routed endpoint. The wall times exclude kubectl exec overhead.
_PROBE = """\
import json
import os
import sys
import time
import urllib.request

uid, port, model, prompt, max_tokens, timeout = sys.argv[1:]
if os.environ.get("POD_UID") != uid:
    sys.exit("Pod UID changed before exec")
payload = {
    "model": model, "messages": [{"role": "user", "content": prompt}],
    "max_tokens": int(max_tokens), "temperature": 0,
    "stream": True, "stream_options": {"include_usage": True},
}
url = f"http://127.0.0.1:{port}/v1/chat/completions"
request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
start = time.monotonic()
content_times, usage, done = [], None, False
with urllib.request.urlopen(request, timeout=float(timeout)) as response:
    for raw_line in response:
        if not raw_line.startswith(b"data:"):
            continue
        data = raw_line[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        event = json.loads(data)
        if "error" in event:
            raise RuntimeError(str(event["error"]))
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            if delta.get("content") or delta.get("reasoning_content"):
                content_times.append(time.monotonic())

if not done or not content_times or not usage or usage.get("completion_tokens", 0) <= 0:
    raise RuntimeError("incomplete streaming response or missing token usage")
count = len(content_times)
details = usage.get("prompt_tokens_details") or {}
print(json.dumps({
    "ttft_seconds": content_times[0] - start,
    "mean_interchunk_ms": (content_times[-1] - content_times[0]) * 1000 / (count - 1) if count > 1 else None,
    "elapsed_seconds": time.monotonic() - start,
    "cached_tokens": details.get("cached_tokens"),
    "completion_tokens": usage["completion_tokens"],
}))
"""


def _pod_node(pod: V1Pod) -> str | None:
    return pod.spec.node_name if pod.spec is not None else None


def _pod_identity(pod: V1Pod) -> dict[str, Any]:
    meta = pod_metadata(pod)
    statuses = pod.status.container_statuses if pod.status is not None else None
    return {
        "name": meta.name,
        "uid": meta.uid,
        "node": _pod_node(pod),
        "containers": {
            status.name: {"restarts": status.restart_count, "id": status.container_id} for status in statuses or []
        },
    }


def _guard_pod(ctx: DriverContext, args: DriverArgs) -> V1Pod:
    pods = ctx.core_v1.list_namespaced_pod(
        ctx.namespace, label_selector=args.guard_selector, _request_timeout=ctx.request_timeout()
    ).items
    if len(pods) != 1 or not pod_ready(pods[0]):
        raise RuntimeError("GaaS requires one Ready pre-provisioned Guard pod matching guard_selector")
    pod = pods[0]
    meta = pod_metadata(pod)
    if meta.namespace != ctx.namespace or not meta.uid:
        raise RuntimeError("Guard pod identity is incomplete")
    if args.guard_container not in _pod_identity(pod)["containers"]:
        raise RuntimeError(f"Guard pod does not contain {args.guard_container!r}")
    return pod


def _guard_log(ctx: DriverContext, args: DriverArgs, guard: V1Pod) -> str:
    if _pod_identity(_guard_pod(ctx, args)) != _pod_identity(guard):
        raise RuntimeError("Guard pod or containers changed identity during the experiment")
    result = _pod_log(ctx, guard, args.guard_container)
    if _pod_identity(_guard_pod(ctx, args)) != _pod_identity(guard):
        raise RuntimeError("Guard pod or containers changed identity during log collection")
    return result


def _pod_log(ctx: DriverContext, pod: V1Pod, container: str = "main") -> str:
    return ctx.core_v1.read_namespaced_pod_log(
        pod_metadata(pod).name,
        ctx.namespace,
        container=container,
        timestamps=True,
        limit_bytes=4 * 1024 * 1024,
        _request_timeout=ctx.request_timeout(),
    )


def _claim_slot(ctx: DriverContext, text: str) -> tuple[str, str, int]:
    claims = set(_CLAIM.findall(text))
    if len(claims) != 1:
        raise RuntimeError("Worker log must show a claim of exactly one GaaS slot")
    slot = claims.pop().split("/")
    if len(slot) != 3 or not slot[0] or slot[1] != ctx.name or not slot[2].isdigit():
        raise RuntimeError("Worker GaaS slot must have the form tenant/<DGD name>/<Guard index>")
    return slot[0], slot[1], int(slot[2])


def _components(graph: dict[str, Any], args: DriverArgs, producer: int, consumer: int) -> list[dict[str, Any]]:
    components = graph["spec"]["components"]
    by_name = {component["name"]: component for component in components}
    if len(by_name) != len(components):
        raise RuntimeError("DGD component names must be unique")
    for name, expected in ((args.producer, producer), (args.consumer, consumer), (args.frontend, 1)):
        if name not in by_name or by_name[name].get("replicas") != expected:
            raise RuntimeError(f"DGD component {name!r} must have replicas={expected}")
        expected_type = "frontend" if name == args.frontend else "worker"
        if by_name[name].get("type") != expected_type:
            raise RuntimeError(f"DGD component {name!r} must have type {expected_type!r}")
    for name, component in by_name.items():
        if name not in (args.producer, args.consumer, args.frontend) and component.get("replicas") != 0:
            raise RuntimeError(f"Unexpected active DGD component {name!r} in isolated GaaS handoff")
    return components


def _write_json(path: Path, record: Any) -> None:
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def _set_replicas(
    ctx: DriverContext, args: DriverArgs, output: Path, name: str, before: tuple[int, int], value: int
) -> None:
    graph = owned_graph(ctx)
    components = _components(graph, args, *before)
    index = next(index for index, component in enumerate(components) if component["name"] == name)
    version = graph["metadata"]["resourceVersion"]
    if not version:
        raise RuntimeError("Owned DGD is missing resourceVersion")
    base = f"/spec/components/{index}"
    patch = [
        {"op": "test", "path": "/metadata/uid", "value": ctx.uid},
        {"op": "test", "path": "/metadata/resourceVersion", "value": version},
        {"op": "test", "path": f"{base}/name", "value": name},
        {"op": "replace", "path": f"{base}/replicas", "value": value},
    ]
    phase = output / f"scale-{name}-{value}"
    _write_json(phase.with_suffix(".intent.json"), {"name": ctx.name, "patch": patch, "time": time.time()})
    # The generated client sends merge-patch, so use kubectl to submit the JSON Patch tests atomically.
    group, version = ctx.api_version.split("/", 1)
    result = kubectl(
        ctx,
        "patch",
        f"{PLURAL}.{version}.{group}",
        ctx.name,
        "--type=json",
        "-p",
        json.dumps(patch),
        "-o",
        "json",
    )
    changed = json.loads(result)
    after = (value, before[1]) if name == args.producer else (before[0], value)
    if changed["metadata"]["uid"] != ctx.uid:
        raise RuntimeError("Scale response has an unexpected DGD UID")
    _components(changed, args, *after)
    _write_json(
        phase.with_suffix(".result.json"),
        {
            "uid": ctx.uid,
            "resource_version": changed["metadata"]["resourceVersion"],
            "replicas": value,
        },
    )


def _run_traffic(
    ctx: DriverContext, args: DriverArgs, frontend: V1Pod, worker: V1Pod, output: Path, phase: str
) -> list[dict[str, Any]]:
    frontend_meta = pod_metadata(frontend)
    frontend_name, frontend_uid = frontend_meta.name, frontend_meta.uid
    if not frontend_name or not frontend_uid:
        raise RuntimeError("Frontend pod identity is incomplete")
    warming = phase == "warm"
    replicas = (1, 0) if warming else (0, 1)
    active = args.producer if warming else args.consumer
    inactive = args.consumer if warming else args.producer

    def check_route() -> None:
        _components(owned_graph(ctx), args, *replicas)
        if list_pods(ctx, inactive):
            raise RuntimeError(f"Inactive GaaS component {inactive!r} still has pods")
        _require_stable(ctx, worker, active)
        _require_stable(ctx, frontend, args.frontend)

    rows = []
    prefix = (args.prompt + "\n") * args.prompt_repetitions
    with (output / f"{phase}-requests.jsonl").open("x", encoding="utf-8") as artifact:
        for index in range(args.requests):
            try:
                check_route()
                timeout = ctx.timeout(args.request_timeout_seconds)
                stdout = kubectl(
                    ctx,
                    "exec",
                    frontend_name,
                    "-c",
                    "main",
                    "--",
                    "python3",
                    "-c",
                    _PROBE,
                    frontend_uid,
                    str(args.frontend_port),
                    args.model,
                    f"{prefix}Request {index + 1}",
                    str(args.max_tokens),
                    str(timeout),
                    max_seconds=timeout,
                )
                check_route()
                row = {"status": "completed", "request": index + 1, **json.loads(stdout)}
            except Exception as error:
                failure = {"status": "failed", "request": index + 1, "error": type(error).__name__}
                artifact.write(json.dumps(failure) + "\n")
                raise
            rows.append(row)
            artifact.write(json.dumps(row) + "\n")
            artifact.flush()
    return rows


def _wait_for_promotion(
    ctx: DriverContext, args: DriverArgs, guard: V1Pod, baseline: str, output: Path, slot: str, since: datetime
) -> None:
    ctx = replace(ctx, deadline=min(ctx.deadline, time.monotonic() + args.promotion_timeout_seconds))
    while True:
        current = _guard_log(ctx, args, guard)
        if not current.startswith(baseline):
            raise RuntimeError("Guard log rotated or was truncated after the pre-fault capture")
        evidence = _promotion(current[len(baseline) :], args.guard_index, slot, since)
        if evidence is not None:
            (output / "promotion.log").write_text(evidence, encoding="utf-8")
            return
        time.sleep(ctx.timeout(1))


def _promotion(added: str, guard_index: int, slot: str, since: datetime) -> str | None:
    promoted = re.compile(rf"\bKVCR_EVENT guard_promoted guard={guard_index} \S+ recovered_blocks=([0-9]+)\b")
    serving = re.compile(rf"\bKVCR_EVENT guard_data_pool_serving guard={guard_index} slot=(\S+) .*\bbytes=([0-9]+)\b")
    pending: tuple[str, int] | None = None
    for line in added.splitlines():
        match, region = promoted.search(line), serving.search(line)
        if not (match or region):
            continue
        observed = datetime.fromisoformat(line.split(maxsplit=1)[0].replace("Z", "+00:00"))
        if observed < since:
            continue
        if match:
            pending = (line, int(match[1]))
        elif pending is not None and region:
            candidate, recovered = pending
            pending = None
            if region[1] == slot:
                if recovered <= 0 or int(region[2]) <= 0:
                    raise RuntimeError("Guard promoted the producer slot without recovered cache blocks or bytes")
                return candidate + "\n" + line + "\n"
    return None


def _traffic_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    stats: dict[str, Any] = {"completed": len(rows), "failed": 0}
    for field in ("ttft_seconds", "mean_interchunk_ms"):
        values = sorted(row[field] for row in rows if row[field] is not None)
        stats[field] = {
            "n": len(values),
            **{f"p{q}": values[math.ceil(len(values) * q / 100) - 1] for q in (50, 90) if values},
        }
    stats["output_tokens_per_second"] = sum(row["completion_tokens"] for row in rows) / sum(
        row["elapsed_seconds"] for row in rows
    )
    return stats


def run(ctx: DriverContext, args: DriverArgs) -> None:
    """Warm a producer, scale in a cold consumer, then replay after Guard promotion."""
    if ctx.api_version != "nvidia.com/v1beta1":
        raise ValueError("The GaaS driver requires a Dynamo v1beta1 DGD")
    output = ctx.output_dir / "gaas"
    output.mkdir()
    _components(owned_graph(ctx), args, 1, 0)
    guard = _guard_pod(ctx, args)
    producer = wait_for_pod(ctx, args.producer)
    frontend = wait_for_pod(ctx, args.frontend)
    _check_topology(ctx, args, guard, producer)
    if list_pods(ctx, args.consumer):
        raise RuntimeError("Consumer must have no pods before the producer is warmed")
    producer_slot = _claim_slot(ctx, _pod_log(ctx, producer))
    if producer_slot[2] != args.guard_index:
        raise RuntimeError("Producer claim does not match guard_index")
    _write_json(
        output / "initial-pods.json",
        {
            "guard": _pod_identity(guard),
            "producer": _pod_identity(producer),
            "frontend": _pod_identity(frontend),
        },
    )
    warm = _run_traffic(ctx, args, frontend, producer, output, "warm")
    _require_stable(ctx, producer, args.producer)
    _set_replicas(ctx, args, output, args.consumer, (1, 0), 1)
    consumer = wait_for_pod(ctx, args.consumer)
    consumer_slot = _claim_slot(ctx, _pod_log(ctx, consumer))
    if consumer_slot[:2] != producer_slot[:2] or consumer_slot[2] == producer_slot[2]:
        raise RuntimeError("Consumer must claim a different Guard slot in the producer's tenant and lineage")
    slot = "/".join(map(str, producer_slot))
    measure = _fault_and_measure(ctx, args, output, guard, producer, consumer, frontend, slot)
    _write_json(
        output / "summary.json",
        {
            "warm": _traffic_stats(warm),
            "measure": _traffic_stats(measure),
            "claims": {
                "cache_survived": {
                    "status": "partial",
                    "evidence": "promotion.log",
                    "missing": "Pool generation capture",
                },
                "guard_served": {
                    "status": "missing",
                    "evidence": "guard-measure.log",
                    "missing": "Transfer attribution",
                },
                "consumer_reused": {
                    "status": "missing",
                    "evidence": "measure-requests.jsonl",
                    "missing": "Guard provenance",
                },
                "latency_improved": {"status": "missing", "missing": "Matched control"},
            },
        },
    )


def _check_topology(ctx: DriverContext, args: DriverArgs, guard: V1Pod, worker: V1Pod) -> None:
    node = _pod_node(guard)
    if not node or node != _pod_node(worker):
        raise RuntimeError("GaaS worker and Guard must run on the same node")
    if _pod_identity(_guard_pod(ctx, args)) != _pod_identity(guard):
        raise RuntimeError("Guard changed identity")


def _fault_and_measure(
    ctx: DriverContext,
    args: DriverArgs,
    output: Path,
    guard: V1Pod,
    producer: V1Pod,
    consumer: V1Pod,
    frontend: V1Pod,
    slot: str,
) -> list[dict[str, Any]]:
    _check_topology(ctx, args, guard, consumer)
    before = {
        args.producer: _pod_identity(producer),
        args.consumer: _pod_identity(consumer),
        args.frontend: _pod_identity(frontend),
    }
    for name, pod in ((args.producer, producer), (args.consumer, consumer), (args.frontend, frontend)):
        _require_stable(ctx, pod, name)
        (output / f"before-fault-{name}.log").write_text(_pod_log(ctx, pod), encoding="utf-8")
    (output / "guard-warm.log").write_text(baseline := _guard_log(ctx, args, guard), encoding="utf-8")
    for name, pod in ((args.producer, producer), (args.consumer, consumer), (args.frontend, frontend)):
        _require_stable(ctx, pod, name)
    fault_started = datetime.now(timezone.utc)
    _set_replicas(ctx, args, output, args.producer, (1, 1), 0)
    wait_for_pod_gone(ctx, producer, component=args.producer)
    if list_pods(ctx, args.producer):
        raise RuntimeError("Producer still has pods after scale-down")
    _wait_for_promotion(ctx, args, guard, baseline, output, slot, fault_started)
    for name, pod in ((args.consumer, consumer), (args.frontend, frontend)):
        _require_stable(ctx, pod, name)
    measure = _run_traffic(ctx, args, frontend, consumer, output, "measure")
    _components(owned_graph(ctx), args, 0, 1)
    if list_pods(ctx, args.producer):
        raise RuntimeError("Producer reappeared during measurement")
    after = {}
    for name, pod in ((args.consumer, consumer), (args.frontend, frontend)):
        (output / f"after-measure-{name}.log").write_text(_pod_log(ctx, pod), encoding="utf-8")
        after[name] = _pod_identity(_require_stable(ctx, pod, name))
    (output / "guard-measure.log").write_text(_guard_log(ctx, args, guard), encoding="utf-8")
    _write_json(output / "handoff-pods.json", {"before_fault": before, "after_measure": after})
    return measure


def _require_stable(ctx: DriverContext, pod: V1Pod, component: str) -> V1Pod:
    live = require_same_pod(ctx, pod, component)
    if not pod_ready(live) or _pod_identity(live) != _pod_identity(pod):
        raise RuntimeError(f"Component {component!r} lost readiness or restarted")
    return live
