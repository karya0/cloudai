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
Seed a standalone DRAM Guard from one worker, empty the worker's own copies, then read from the Guard.

The clear-and-invalidate step follows dram-guard ruling C: one Worker, Dynamo's clear_kv_blocks plus a KVCR
kv.invalidate hint for the seeded native hashes, each sent once per pair, then a read served from the Guard and a cold
control. With pairs > 1 the clear, invalidate, warm read and a fresh cold control repeat for each later pair. The four
claims are scored from this run's own artifacts; a claim the evidence does not prove is recorded MISSING.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import math
import re
import statistics
import subprocess
import time
import unicodedata
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cloudai.systems.kubernetes.kubernetes_job import RUN_ID_LABEL

from .pods import GRAPH_LABEL, list_pods, object_dict, wait_for_pod

if TYPE_CHECKING:
    from .base import DriverContext


class DriverArgs(BaseModel):
    """The local DGD contains the Guard, worker, state agent and seed client."""

    model_config = ConfigDict(extra="forbid")
    model: str = Field(default="Qwen/Qwen3-0.6B", min_length=1)
    frontend_component: str = Field(default="Frontend", min_length=1)
    worker_component: str = Field(default="worker", min_length=1)
    frontend_port: int = Field(default=8000, ge=1, le=65535)
    metrics_port: int = Field(default=9090, ge=1, le=65535)
    block_size: int = Field(default=64, gt=0, le=128)
    warmup_requests: int = Field(default=36, ge=0, le=100)
    # The measured prompt is seed_blocks full blocks plus one token; a pair is a Guard-served read and a cold control.
    seed_blocks: int = Field(default=4, gt=0, le=128)
    pairs: int = Field(default=1, ge=1, le=64)

    @model_validator(mode="after")
    def _bounded_prompt(self) -> DriverArgs:
        # The capture passes two prompts in one exec argument, which Linux caps at 128 KiB (MAX_ARG_STRLEN).
        if self.seed_blocks * self.block_size > 8192:
            raise ValueError("seed_blocks * block_size must be at most 8192 tokens")
        return self


_OWNER = r"[0-9a-f]{32}:[0-9a-f]{32}/[0-9a-f]{16}/[0-9a-f]{32}"
# Per-attempt deadline of one kubectl exec. Only idempotent reads, waits and status polls pass retries; sends
# (seed, capture, inference requests, clear_kv_blocks, kv.invalidate) never do.
_EXEC_SECONDS = 120.0
# The real bound on all driver time is the run's time_limit deadline: every Kubernetes API read, log read, readiness
# wait and exec takes min(per-call timeout, remaining deadline) from ctx.timeout and raises TimeoutError once it passes.
_READ_RETRIES = 2
_INVALIDATE_POLL_SECONDS = 30.0
_DYN_NAMESPACE_LABEL = "nvidia.com/dynamo-namespace"
_WORKER_HASH_LABEL = "nvidia.com/dynamo-worker-hash"
_GUARD_PRODUCER = "guard-kv-producer"


@dataclass(frozen=True)
class _Producer:
    endpoint: str
    incarnation: str
    owner: str
    publisher: int
    worker_id: int
    namespace: str
    raw_endpoint: str
    raw_topic: str
    digest: str


T = TypeVar("T")


def _only(rows: list[T], what: str) -> T:
    if len(rows) != 1:
        raise RuntimeError(f"Expected one {what}, found {len(rows)}.")
    return rows[0]


def _save(ctx: DriverContext, name: str, value: Any) -> None:
    with (ctx.output_dir / name).open("x") as output:
        if isinstance(value, str):
            output.write(value)
        else:
            json.dump(value, output, indent=2)
            output.write("\n")


def _address(address: str) -> str:
    ip = ipaddress.ip_address(address)
    return f"[{ip}]" if ip.version == 6 else str(ip)


def _stamp(pod, containers: tuple[str, ...]) -> dict:
    if pod.metadata.deletion_timestamp or not pod.metadata.uid or not pod.status.pod_ip:
        raise RuntimeError("Pod is terminating or lacks its UID or IP.")
    stamps = {}
    for name in containers:
        status = _only([c for c in pod.status.container_statuses or [] if c.name == name], name)
        if not status.container_id or not status.state or not status.state.running or status.restart_count != 0:
            raise RuntimeError(f"Container {pod.metadata.name}/{name} is absent, stopped or restarted.")
        stamps[name] = status.container_id
    return {"name": pod.metadata.name, "uid": pod.metadata.uid, "ip": pod.status.pod_ip, "containers": stamps}


def _same(ctx: DriverContext, component: str, expected: dict) -> Any:
    pod = _only(list_pods(ctx, component), component)
    if _stamp(pod, tuple(expected["containers"])) != expected:
        raise RuntimeError(f"{component} identity changed during DRAM Guard.")
    return pod


def _wait_containers(ctx: DriverContext, component: str, containers: tuple[str, ...]) -> dict:
    while True:
        pod = wait_for_pod(ctx, component, ready=False)
        status = pod.status
        statuses = status.container_statuses if status is not None else None
        listed = {c.name: c for c in statuses or []}
        if any(c.restart_count or (c.state and c.state.terminated) for c in listed.values()):
            raise RuntimeError(f"{component} stopped or restarted before bootstrap.")
        if (
            status
            and status.pod_ip
            and all(
                name in listed and listed[name].state and listed[name].state.running and listed[name].container_id
                for name in containers
            )
        ):
            return _stamp(pod, containers)
        time.sleep(ctx.timeout(1))


def _log(ctx: DriverContext, stamp: dict, component: str, container: str) -> str:
    _same(ctx, component, stamp)
    result = ctx.core_v1.read_namespaced_pod_log(
        stamp["name"], ctx.namespace, container=container, _request_timeout=ctx.request_timeout()
    )
    _same(ctx, component, stamp)
    return result


def _metadata(ctx: DriverContext, stamp: dict, suffix: str) -> dict:
    result = ctx.custom_objects_api.get_namespaced_custom_object(
        "nvidia.com",
        "v1alpha1",
        ctx.namespace,
        "dynamoworkermetadatas",
        stamp["name"] + suffix,
        _request_timeout=ctx.request_timeout(),
    )
    obj = object_dict(result, "worker discovery record")
    meta = object_dict(obj.get("metadata"), "worker discovery record metadata")
    owner = _only(meta.get("ownerReferences", []), "discovery Pod owner")
    if (
        meta.get("deletionTimestamp")
        or not meta.get("resourceVersion")
        or (owner.get("apiVersion"), owner.get("kind"), owner.get("name"), owner.get("uid"))
        != ("v1", "Pod", stamp["name"], stamp["uid"])
    ):
        raise RuntimeError("Discovery record does not belong to the current worker.")
    spec = object_dict(obj.get("spec"), "worker discovery record spec")
    return object_dict(spec.get("data"), "worker discovery record data")


def _producer(ctx: DriverContext, args: DriverArgs, stamp: dict, phase: str) -> _Producer:
    component = args.worker_component
    pod = _same(ctx, component, stamp)
    main = _only([c for c in pod.spec.containers if c.name == "main"], "worker main container")
    digest = _only([e.value for e in main.env or [] if e.name == "KVCR_COMPATIBILITY_DIGEST"], "layout digest")
    if not re.fullmatch(r"[0-9a-f]{64}", digest or ""):
        raise RuntimeError("Worker must carry a literal KVCR compatibility digest.")
    # These rows come from three independent locations. Require them to agree before binding the Guard.
    startup = _log(ctx, stamp, component, "main")
    helper = _log(ctx, stamp, component, "kv-state-agent")
    _save(ctx, f"{phase}-main.log", startup)
    _save(ctx, f"{phase}-state-agent.log", helper)
    helper_metadata = _metadata(ctx, stamp, "-kv-state-agent")
    instances = _metadata(ctx, stamp, "")
    _save(ctx, f"{phase}-metadata.json", {"worker": instances, "state_agent": helper_metadata})
    _same(ctx, component, stamp)
    endpoint = f"tcp://{_address(stamp['ip'])}:23280"
    if f"KVCR pod identity: pod_uid={stamp['uid']} pod_ip={stamp['ip']}" not in startup:
        raise RuntimeError("Worker startup logs lack the current Pod identity.")
    incarnation = _only(
        re.findall(rf"KVCR peer identity: control_endpoint={re.escape(endpoint)}\s+peer_incarnation=(\S+)", startup),
        "worker peer incarnation",
    )
    if not re.fullmatch(r"[0-9a-f]{32}", incarnation):
        raise RuntimeError("Worker peer incarnation is not a valid KVCR identity.")
    namespace, instance_hex = _only(
        re.findall(
            r"Registering endpoint: namespace=([^,\s]+), component=backend, endpoint=generate, instance_id=([\da-f]+)",
            startup,
        ),
        "backend.generate registration",
    )
    worker_id = int(instance_hex, 16)
    _only(
        [
            value
            for value in instances["endpoints"].values()
            if value.get("type") == "Endpoint"
            and value.get("namespace") == namespace
            and value.get("component") == "backend"
            and value.get("endpoint") == "generate"
            and value.get("instance_id") == worker_id
        ],
        "live backend.generate registration",
    )
    sources = helper_metadata["event_sources"].values()
    source = _only(
        [
            rec
            for rec in sources
            if rec.get("topic") == "kv-state-sources-v2" and rec["metadata"].get("global_dp_rank") == 0
        ],
        "rank zero source advertisement",
    )
    attachment = _only(
        [
            rec
            for rec in sources
            if rec.get("topic") == "kv-state-attachments-v2"
            and rec["metadata"].get("worker") == {"worker_id": worker_id, "dp_rank": 0}
        ],
        "matching rank zero attachment",
    )
    source_meta, ad = source["metadata"], attachment["metadata"]
    if (
        source.get("type") != "EventSource"
        or attachment.get("type") != "EventSource"
        or source.get("scope", {}).get("kind") != "endpoint"
        or attachment.get("scope") != source.get("scope")
        or source_meta["cache_owner_id"] != ad["cache_owner_id"]
        or source_meta["publisher_id"] != ad["publisher_id"]
        or (
            ad["producer_instance"].get("instance_id"),
            ad["producer_instance"].get("namespace"),
            ad["producer_instance"].get("component"),
            ad["producer_instance"].get("endpoint"),
        )
        != (worker_id, namespace, "backend", "generate")
        or source_meta["kv_block_size"] != args.block_size
    ):
        raise RuntimeError("The source advertisement differs from its attachment.")
    # v2 helpers do not log the owner; take it from the kv-state-sources-v2 discovery record.
    owner, publisher = _owner_string(source_meta["cache_owner_id"]), source_meta["publisher_id"]
    if not re.fullmatch(_OWNER, owner) or type(publisher) is not int:
        raise RuntimeError("The advertised source has no valid cache owner and publisher.")
    _require_slot_zero(component, pod, owner)
    raw_endpoint = urlsplit(ad["raw_zmq_endpoint"])
    if (
        raw_endpoint.scheme != "tcp"
        or raw_endpoint.netloc != f"{_address(stamp['ip'])}:{raw_endpoint.port}"
        or not raw_endpoint.port
        or raw_endpoint.path
        or raw_endpoint.query
        or raw_endpoint.fragment
        or not ad["raw_topic"]
    ):
        raise RuntimeError("The advertised event stream does not terminate at this worker Pod.")
    return _Producer(
        endpoint,
        incarnation,
        owner,
        publisher,
        worker_id,
        namespace,
        ad["raw_zmq_endpoint"],
        ad["raw_topic"],
        digest,
    )


_GROVE_INDEX = "grove.io/podclique-pod-index"


def _require_slot_zero(component: str, pod: Any, owner: str) -> None:
    """Grove labels the Pod index; without Grove, _same has already required this to be the component's only Pod."""
    index = (pod.metadata.labels or {}).get(_GROVE_INDEX)
    if index is not None and index != "0":
        raise RuntimeError(f"The standalone Guard PoC requires the {component} Pod at Grove index zero.")
    if int(owner.rsplit("/", 1)[1], 16) != 0:
        raise RuntimeError("The standalone Guard PoC requires exactly one worker in slot zero.")


def _owner_string(raw: dict) -> str:
    pool = raw["pool"]
    domain = pool["indexer_domain"]

    def hex_identity(value: Any) -> str:
        if isinstance(value, dict):  # v2: {"digest": [...], "source": ...}
            value = value["digest"]
        if isinstance(value, int):  # v2 cluster_id
            return f"{value:016x}"
        return value if isinstance(value, str) else bytes(value).hex()

    return (
        f"{hex_identity(domain['cache_semantics'])}:{hex_identity(domain['routing_scope'])}"
        f"/{hex_identity(pool['cluster_id'])}/{hex_identity(raw['slot'])}"
    )


_EXEC = """
import json, os, signal, sys
uid, limit, raw = sys.argv[1:]
if os.environ.get("POD_UID") != uid:
    sys.exit("Pod UID changed before exec")
signal.setitimer(signal.ITIMER_REAL, float(limit))
data = json.loads(raw)
"""

_HTTP = """
import http.client
import time


def call(path, request=None, request_id=None, host=None, port=None):
    connection = http.client.HTTPConnection(host or data["host"], port or data["port"], timeout=float(limit))
    start = time.monotonic()
    try:
        if request is None:
            connection.request("GET", path)
        else:
            connection.request("POST", path, json.dumps(request),
                               {"Content-Type": "application/json", "X-Request-ID": request_id})
        with connection.getresponse() as response:
            body = response.read(4 * 1024 * 1024 + 1)
            result = {"status": response.status, "headers": response.getheaders(),
                      "elapsed_ms": (time.monotonic() - start) * 1000, "body": body.decode()}
    finally:
        connection.close()
    if len(body) > 4 * 1024 * 1024 or result["status"] != 200:
        print(json.dumps({"error": result}), flush=True)
        sys.exit("HTTP response is not a bounded success")
    if request is not None:
        content = json.loads(body)
        if content.get("error") or not content.get("choices"):
            sys.exit("inference response contained no successful choices")
    return result
"""

_CAPTURE = (
    _HTTP
    + """
import base64
import msgspec
import zmq
os.environ["VLLM_LOGGING_STREAM"] = "ext://sys.stderr"
from vllm.distributed.kv_events import KVEventBatch

decoder = msgspec.msgpack.Decoder(type=KVEventBatch)
topic = data["topic"].encode()
with zmq.Context() as context, context.socket(zmq.SUB) as reader:
    reader.setsockopt(zmq.LINGER, 0)
    reader.setsockopt(zmq.RCVHWM, 10000)
    reader.setsockopt(zmq.SUBSCRIBE, topic)
    reader.connect(data["native_endpoint"])
    time.sleep(1)
    if reader.poll(0):
        sys.exit("event stream was not idle before primer")
    print(json.dumps({"primer": call("/v1/completions", data["primer"], data["primer_id"])}), flush=True)

    def frame(millis):
        stop = time.monotonic() + millis / 1000
        while (remaining := stop - time.monotonic()) > 0 and reader.poll(max(1, int(1000 * remaining))):
            parts = reader.recv_multipart()
            if parts[0] != topic:
                continue
            if len(parts) != 3 or len(parts[1]) != 8:
                sys.exit("invalid native frame")
            batch = decoder.decode(parts[2])
            return {"seq": int.from_bytes(parts[1], "big"),
                    "parts": [base64.b64encode(p).decode() for p in parts],
                    "events": [dict(msgspec.to_builtins(e), type=type(e).__name__) for e in batch.events]}
        return None

    barrier = frame(3000)
    if barrier is None:
        sys.exit("no native frame after isolated primer")
    print(json.dumps({"barrier": barrier}), flush=True)
    print(json.dumps({"measured": call("/v1/completions", data["request"], data["request_id"])}), flush=True)
    while (value := frame(5000)) is not None:
        print(json.dumps({"frame": value}), flush=True)
print(json.dumps({"end": True}), flush=True)
"""
)

_SEED = """
import asyncio
from dynamo.runtime import dynamo_worker

suffix = os.environ.get("DYN_NAMESPACE_WORKER_SUFFIX")
if suffix:
    os.environ["DYN_NAMESPACE"] += "-" + suffix

@dynamo_worker()
async def run(runtime):
    client = await runtime.endpoint(data["endpoint"]).client()
    # SIGALRM fires at limit; leave the direct call the other half.
    await asyncio.wait_for(client.wait_for_instances(), timeout=float(limit) / 2)
    worker = data["worker_id"]
    if worker not in client.instance_ids():
        sys.exit("producer is absent from discovery")
    count = 0
    async for response in await client.direct(data["envelope"], worker):
        result = response.data()
        if not result or (isinstance(result, dict) and str(result.get("finish_reason", "")).startswith("error")):
            sys.exit("producer rejected seed request")
        print(json.dumps(result), flush=True)
        count += 1
    if not count:
        sys.exit("producer returned no seed response")
    print(json.dumps({"seed_target": worker, "message_id": data["envelope"]["kv_hint"]["message_id"]}))

asyncio.run(run())
"""

_READ = """
from pathlib import Path
path = Path(data["path"])
if not path.is_file() or path.is_symlink():
    sys.exit("Guard evidence path missing or not regular")
with path.open() as source:
    content = source.read(8 * 1024 * 1024 + 1)
if len(content) > 8 * 1024 * 1024:
    sys.exit("Guard evidence exceeds capture limit")
print(content, end="")
"""

# One streamed probe request. ttft_ms is the time to the first data event that carries a choice (a one-token reply
# may decode to empty text); elapsed_ms is the time to the end of the stream, the same one request, so the probe's
# scrape bracket still holds exactly one request. The body is the stream reassembled into the non-streaming shape
# (Dynamo builds both from one delta generator; include_usage adds the usage-only chunk with prompt_tokens_details).
_STREAM = (
    _HTTP
    + """
connection = http.client.HTTPConnection(data["host"], data["port"], timeout=float(limit))
start = time.monotonic()
ttft, chunks, size, done = None, [], 0, False
try:
    connection.request("POST", "/v1/completions", json.dumps(data["request"]),
                       {"Content-Type": "application/json", "X-Request-ID": data["request_id"]})
    with connection.getresponse() as response:
        status, headers = response.status, response.getheaders()
        while line := response.readline(4 * 1024 * 1024 + 1):
            size += len(line)
            if size > 4 * 1024 * 1024:
                sys.exit("HTTP response is not a bounded success")
            line = line.strip()
            if status != 200:
                chunks.append(line.decode(errors="replace"))
                continue
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            chunk = json.loads(payload)
            if ttft is None and chunk.get("choices"):
                ttft = (time.monotonic() - start) * 1000
            chunks.append(chunk)
        elapsed = (time.monotonic() - start) * 1000
finally:
    connection.close()
if status != 200 or not done or any(not isinstance(c, dict) or c.get("error") for c in chunks):
    print(json.dumps({"error": {"status": status, "headers": headers, "chunks": chunks}}), flush=True)
    sys.exit("HTTP response is not a bounded success")
choices = {}
for chunk in chunks:
    for choice in chunk.get("choices") or []:
        merged = choices.setdefault(choice["index"], {"text": "", "index": choice["index"], "finish_reason": None})
        merged["text"] += choice.get("text") or ""
        merged["finish_reason"] = choice.get("finish_reason") or merged["finish_reason"]
usage = [c["usage"] for c in chunks if c.get("usage")]
if ttft is None or not choices or len(usage) != 1 or len({c.get("id") for c in chunks}) != 1:
    sys.exit("inference stream did not carry one id, successful choices and one usage chunk")
body = {"id": chunks[0]["id"], "object": "text_completion", "created": chunks[0].get("created"),
        "model": chunks[0].get("model"), "choices": [choices[i] for i in sorted(choices)], "usage": usage[0]}
print(json.dumps({"status": status, "headers": headers, "elapsed_ms": elapsed, "ttft_ms": ttft,
                  "chunks": len(chunks), "body": json.dumps(body)}), flush=True)
"""
)

_METRICS = (
    _HTTP
    + """
print(call("/metrics")["body"], end="")
"""
)


def _exec(
    ctx: DriverContext,
    stamp: dict,
    component: str,
    container: str,
    script: str,
    data: dict,
    artifact: str,
    seconds: float = _EXEC_SECONDS,
    retries: int = 0,
) -> str:
    """Run one in-pod script. Pass retries only for an idempotent read, wait or status poll, never for a send."""
    output, errors = ctx.output_dir / artifact, ctx.output_dir / f"{artifact}.stderr"
    for attempt in range(retries + 1):
        _same(ctx, component, stamp)
        timeout = ctx.timeout(seconds)
        if timeout <= 2:
            raise TimeoutError(f"Insufficient time for {artifact}.")
        command = ["kubectl", "--context", ctx.kube_context]
        if ctx.kube_config_path:
            command += ["--kubeconfig", str(ctx.kube_config_path)]
        command += [
            "--namespace",
            ctx.namespace,
            "exec",
            stamp["name"],
            "--container",
            container,
            "--",
            "python3",
            "-c",
            _EXEC + script,
            stamp["uid"],
            str(timeout - 1),
            json.dumps(data),
        ]
        # Preserve partial output from a failed or interrupted capture.
        with output.open("x") as stdout, errors.open("x") as stderr:
            try:
                code = subprocess.run(command, stdout=stdout, stderr=stderr, timeout=timeout, check=False).returncode
            except subprocess.TimeoutExpired:
                if attempt == retries:
                    raise
                code = None
        _same(ctx, component, stamp)
        if code == 0:
            return output.read_text()
        if attempt == retries:
            raise RuntimeError(f"DRAM Guard call failed ({code}); see {artifact}.stderr.")
        # Keep each failed attempt beside the final one.
        output.rename(ctx.output_dir / f"{artifact}.attempt{attempt + 1}")
        errors.rename(ctx.output_dir / f"{artifact}.attempt{attempt + 1}.stderr")
    raise AssertionError("unreachable")


def _request(args: DriverArgs, tokens: list[int]) -> dict:
    return {"model": args.model, "prompt": tokens, "max_tokens": 1, "temperature": 0, "stream": False}


_WARMUP = (
    _HTTP
    + """
for index in range(data["count"]):
    result = call("/v1/completions", data["request"], f'{data["request_id"]}-{index}')
    print(json.dumps(result), flush=True)
"""
)

# The Guard replaces this file atomically with a full cut every second (KVCR residency.py:28-48).
_COPY_FEED = "/guard-residency/confirmed-copies.json"

_WAIT_SEED = """
import time
from pathlib import Path

path = Path(data["path"])
while True:
    if path.is_symlink():
        sys.exit("Guard copy feed must be a regular file")
    if path.is_file():
        content = path.read_text()
        cut = json.loads(content)
        if set(cut) != {"guard_incarnation", "guard_endpoint", "complete_native_ids"}:
            sys.exit("invalid Guard copy feed shape")
        if cut["guard_endpoint"] != data["endpoint"]:
            sys.exit("Guard copy feed names another endpoint")
        if sorted(cut["complete_native_ids"]) == sorted(data["hashes"]):
            print(content, end="")
            sys.exit(0)
    time.sleep(0.25)
"""


class _Store(NamedTuple):
    parent: int | None
    tokens: list[int]
    block_hash: int
    offset: int
    group: int | None
    extra_keys: bool


def _captured_stores(frames: list[dict], size: int) -> tuple[list[_Store], dict[int, int]]:
    stores: list[_Store] = []
    removes: dict[int, int] = {}
    for event_index, event in enumerate(e for f in frames for e in f["events"]):
        if event["type"] == "AllBlocksCleared":
            raise RuntimeError("The event stream cleared the cache during capture.")
        if (event.get("ownership"), event.get("medium")) != ("kvcr", "CPU"):
            continue
        if event["type"] == "BlockRemoved":
            removes.update((block_hash, event_index) for block_hash in event["block_hashes"])
            continue
        if event["type"] != "BlockStored" or not event.get("token_ids"):
            continue
        ids, hashes = event["token_ids"], event["block_hashes"]
        if event["block_size"] != size or len(ids) != len(hashes) * size:
            raise RuntimeError("Native KVCR event block size does not match the experiment.")
        parent = event.get("parent_block_hash")
        extra_keys = any(
            event.get(k) is not None for k in ("lora_id", "lora_name", "lookahead_token_ids", "extra_keys")
        )
        for i, block_hash in enumerate(hashes):
            stores.append(
                _Store(
                    parent, ids[i * size : (i + 1) * size], block_hash, event_index, event.get("group_idx"), extra_keys
                )
            )
            parent = block_hash

    return stores, removes


def _hashes(capture: str, primer: list[int], measured: list[int], size: int) -> list[int]:
    """Match the exact ordered full blocks of the measured prompt in native KVCR events."""
    records = [json.loads(line) for line in capture.splitlines()]
    if not records or records[-1] != {"end": True}:
        raise RuntimeError("Native capture did not complete.")
    barrier = _only([r["barrier"] for r in records if "barrier" in r], "native barrier")
    frames = [r["frame"] for r in records if "frame" in r]
    if not frames or [f["seq"] for f in frames] != list(range(barrier["seq"] + 1, barrier["seq"] + 1 + len(frames))):
        raise RuntimeError("Native event sequence is incomplete.")
    roots = [
        e["token_ids"][:size]
        for e in barrier["events"]
        if e["type"] == "BlockStored" and e.get("parent_block_hash") is None and e.get("token_ids")
    ]
    if primer[:size] not in roots or measured[:size] in roots:
        raise RuntimeError("Native stream did not establish an isolated primer.")
    stores, removes = _captured_stores(frames, size)
    result, groups = [], set()
    parent = None
    for i in range(0, len(measured) - size + 1, size):
        chunk = measured[i : i + size]
        match = _only(
            [item for item in stores if (item.parent, item.tokens) == (parent, chunk)],
            f"KVCR store for block {i // size}",
        )
        _, _, block_hash, offset, group, extra_keys = match
        if (
            type(block_hash) is not int
            or not 0 <= block_hash < 2**64
            or extra_keys
            or removes.get(block_hash, -1) > offset
            or block_hash in result
        ):
            raise RuntimeError("Captured block has an invalid hash, was evicted, or has unsupported extra keys.")
        parent = block_hash
        result.append(block_hash)
        groups.add(group)
    if not result or len(groups) != 1:
        raise RuntimeError("The measured prompt does not have one complete native block chain.")
    return result


def _seed_ack(feed: str, endpoint: str, hashes: list[int]) -> None:
    """Require the v2 copy feed (KVCR residency.py:22-25) to list exactly the seeded native IDs for this Guard."""
    cut = json.loads(feed)
    ids = cut.get("complete_native_ids")
    if (
        set(cut) != {"guard_incarnation", "guard_endpoint", "complete_native_ids"}
        or not isinstance(cut["guard_incarnation"], str)
        or not cut["guard_incarnation"]
        or cut["guard_endpoint"] != endpoint
        or not isinstance(ids, list)
        or any(type(i) is not int for i in ids)
        or sorted(ids) != sorted(hashes)
    ):
        raise RuntimeError("Guard copy feed does not confirm exactly the seed blocks.")


def _seed(
    ctx: DriverContext,
    args: DriverArgs,
    frontend: dict,
    worker: dict,
    producer: _Producer,
    tokens: list[int],
    hashes: list[int],
) -> None:
    victim = args.worker_component
    message_id = f"{ctx.run_id}-guard-seed"
    guard_endpoint = _guard_endpoint(frontend)
    envelope = {
        "model": args.model,
        "token_ids": tokens,
        "stop_conditions": {"max_tokens": 1},
        "sampling_options": {"temperature": 0},
        "output_options": {},
        "kv_hint": {
            "protocol_version": "1.0",
            "message_id": message_id,
            "actions": [
                {
                    "action_id": "a1",
                    "action_type": "kv.prefetch",
                    "action_version": "1.0",
                    "payload": {
                        "destination_control_endpoint": guard_endpoint,
                        "block_hashes": hashes,
                    },
                }
            ],
        },
    }
    _save(ctx, "seed-envelope.json", envelope)
    replies = _exec(
        ctx,
        worker,
        victim,
        "seed-client",
        _SEED,
        {"endpoint": f"{producer.namespace}.backend.generate", "worker_id": producer.worker_id, "envelope": envelope},
        "seed-result.jsonl",
    )
    if json.loads(replies.splitlines()[-1]) != {"seed_target": producer.worker_id, "message_id": message_id}:
        raise RuntimeError("Direct seed reply does not identify the intended worker.")
    feed = _exec(
        ctx,
        frontend,
        args.frontend_component,
        "kvcr-service",
        _WAIT_SEED,
        {"path": _COPY_FEED, "endpoint": guard_endpoint, "hashes": hashes},
        "confirmed-copies-seed.json",
        retries=_READ_RETRIES,
    )
    _seed_ack(feed, guard_endpoint, hashes)


def _guard_endpoint(frontend: dict) -> str:
    return f"tcp://{_address(frontend['ip'])}:23380"


def _cut(ctx: DriverContext, args: DriverArgs, frontend: dict, stage: str) -> str:
    # The v2 copy feed is mounted in kvcr-service (its writer) and guard-kv-producer, not in main.
    feed = _exec(
        ctx,
        frontend,
        args.frontend_component,
        "kvcr-service",
        _READ,
        {"path": _COPY_FEED},
        f"confirmed-copies-{stage}.json",
        retries=_READ_RETRIES,
    )
    _log_to(ctx, frontend, args.frontend_component, "main", f"router-{stage}.log")
    _log_to(ctx, frontend, args.frontend_component, "kvcr-service", f"guard-{stage}.log")
    return feed


def _log_to(ctx: DriverContext, stamp: dict, component: str, container: str, artifact: str) -> None:
    _save(ctx, artifact, _log(ctx, stamp, component, container))


def _probe(
    ctx: DriverContext,
    args: DriverArgs,
    frontend: dict,
    worker: dict,
    stage: str,
    prompt: list[int],
) -> dict[str, float]:
    data = {"host": worker["ip"], "port": args.metrics_port}
    _exec(
        ctx, worker, args.worker_component, "seed-client", _METRICS, data, f"{stage}-before.prom", retries=_READ_RETRIES
    )
    request = {**_request(args, prompt), "stream": True, "stream_options": {"include_usage": True}}
    _save(ctx, f"{stage}-request.json", request)
    _same(ctx, args.frontend_component, frontend)
    raw = _exec(
        ctx,
        worker,
        args.worker_component,
        "seed-client",
        _STREAM,
        {"host": frontend["ip"], "port": args.frontend_port, "request": request, "request_id": f"{ctx.run_id}-{stage}"},
        f"{stage}-response.json",
    )
    _same(ctx, args.frontend_component, frontend)
    _exec(
        ctx, worker, args.worker_component, "seed-client", _METRICS, data, f"{stage}-after.prom", retries=_READ_RETRIES
    )
    _log_to(ctx, worker, args.worker_component, "main", f"{stage}-consumer.log")
    result = json.loads(raw)
    return {"ttft_ms": float(result["ttft_ms"]), "elapsed_ms": float(result["elapsed_ms"])}


# One direct dispatch to the run's singleton Worker, sent once (r24 clear/invalidate operator, ruling C).
_DISPATCH = """
import asyncio
from dynamo.runtime import dynamo_worker

suffix = os.environ.get("DYN_NAMESPACE_WORKER_SUFFIX")
if suffix:
    os.environ["DYN_NAMESPACE"] += "-" + suffix

@dynamo_worker()
async def run(runtime):
    client = await runtime.endpoint(data["endpoint"]).client()
    await asyncio.wait_for(client.wait_for_instances(), timeout=float(limit) / 2)
    target = data["worker_id"]
    if set(client.instance_ids()) != {target}:
        sys.exit("endpoint discovery differs from the run's singleton Worker")
    replies = []
    async for response in await client.direct(data["payload"], target):
        result = response.data()
        print(json.dumps(result), flush=True)
        if isinstance(result, dict) and str(result.get("finish_reason", "")).startswith("error"):
            sys.exit("Worker rejected the dispatch")
        replies.append(result)
    if not replies:
        sys.exit("Worker returned no reply")
    if data["mode"] == "clear" and (
        len(replies) != 1 or not isinstance(replies[0], dict) or replies[0].get("status") != "success"
    ):
        sys.exit("clear_kv_blocks did not return exactly one success")
    print(json.dumps({"mode": data["mode"], "target": target, "reply_count": len(replies)}), flush=True)

asyncio.run(run())
"""


def _fence(ctx: DriverContext, args: DriverArgs, worker: dict, producer: _Producer) -> dict:
    """Tie every clear and invalidate target to this run's recorded DGD UID, name, namespace and its own Worker."""
    # _same walks the Pod's owner chain to a DGD whose UID, name, namespace and run ID equal the recorded ones.
    pod = _same(ctx, args.worker_component, worker)
    meta = pod.metadata
    labels = meta.labels or {}
    base = labels.get(_DYN_NAMESPACE_LABEL)
    suffix = labels.get(_WORKER_HASH_LABEL)
    runtime_namespace = f"{base}-{suffix}" if suffix else base
    if (
        meta.uid != worker["uid"]
        or meta.name != worker["name"]
        or meta.namespace != ctx.namespace
        or labels.get(GRAPH_LABEL) != ctx.name
        or labels.get(RUN_ID_LABEL) != ctx.run_id
        or base != f"{ctx.namespace}-{ctx.name}"
        or producer.namespace != runtime_namespace
    ):
        raise RuntimeError("Clear and invalidate target is not this run's own DGD Worker; refusing to send.")
    return {
        "dgd": {"name": ctx.name, "uid": ctx.uid, "namespace": ctx.namespace, "run_id": ctx.run_id},
        "worker_pod": {"name": meta.name, "uid": meta.uid},
        "worker_id": producer.worker_id,
        "runtime_namespace": runtime_namespace,
    }


_FAILURES = re.compile(r"failures=\{([^}]*)\}")
_NOT_FOUND = re.compile(r"\s*(\d+): 'not_found'\s*")


def _only_not_found(line: str, sent: set[int]) -> bool:
    """Return True when the line's failures dict is non-empty and lists only sent hashes, each 'not_found'."""
    # Parsed from the raw line: _FIELD stops at the first space inside the dict.
    found = _FAILURES.findall(line)
    if len(found) != 1:
        return False
    entries = [_NOT_FOUND.fullmatch(entry) for entry in found[0].split(",")]
    return all(entries) and {int(entry[1]) for entry in entries if entry} <= sent


def _invalidate_result(log: str, message_id: str, absent_ok: set[int] | None = None) -> str | None:
    """
    Return the Worker's kv.invalidate result line, None while absent; raise unless COMPLETED and unprotected.

    With absent_ok (pair index >= 1 only), FAILED with no action-level reason is also clean when every failure is
    'not_found' for a hash in absent_ok: pair 0's invalidate already removed the Worker's records of those blocks.
    """
    lines = [line for line in _ANSI.sub("", log).splitlines() if "KV hint result; " in line]
    rows = [(line, _fields(line, "KV hint result; ")) for line in lines]
    matches = [(line, r) for line, r in rows if r.get("message_id") == message_id]
    if not matches:
        return None
    line, row = _only(matches, "kv.invalidate result")
    completed = row.get("status") == "COMPLETED" and row.get("failures") == "None"
    absent = (
        absent_ok is not None
        and row.get("status") == "FAILED"
        and row.get("reason") in (None, "None")
        and _only_not_found(line, absent_ok)
    )
    if row.get("action_type") != "kv.invalidate" or not (completed or absent) or "protected" in line.lower():
        raise RuntimeError("kv.invalidate did not complete cleanly on the Worker.")
    return line


def _clear_and_invalidate(
    ctx: DriverContext,
    args: DriverArgs,
    frontend: dict,
    worker: dict,
    producer: _Producer,
    hashes: list[int],
    carrier: list[int],
    suffix: str = "",
) -> None:
    """Empty the Worker's own copies of the seeded blocks; each dispatch is sent once and never replayed."""
    scope = _fence(ctx, args, worker, producer)
    _save(ctx, f"clear-scope{suffix}.json", scope)
    component, target = args.worker_component, producer.worker_id
    endpoint = scope["runtime_namespace"] + ".backend."
    clear = _exec(
        ctx,
        worker,
        component,
        "seed-client",
        _DISPATCH,
        {"endpoint": endpoint + "clear_kv_blocks", "worker_id": target, "mode": "clear", "payload": {}},
        f"clear-result{suffix}.jsonl",
    )
    lines = clear.splitlines()
    if (
        len(lines) < 2
        or json.loads(lines[-2]).get("status") != "success"
        or json.loads(lines[1]) != {"mode": "clear", "target": target, "reply_count": 1}
    ):
        raise RuntimeError("clear_kv_blocks did not return exactly one success from the run's Worker.")
    message_id = f"{ctx.run_id}-guard-invalidate{suffix}"
    envelope = {
        "model": args.model,
        "token_ids": carrier,
        "stop_conditions": {"max_tokens": 1},
        "sampling_options": {"temperature": 0},
        "output_options": {},
        "kv_hint": {
            "protocol_version": "1.0",
            "message_id": message_id,
            "actions": [
                {
                    "action_id": "a1",
                    "action_type": "kv.invalidate",
                    "action_version": "1.0",
                    "payload": {"block_hashes": hashes},
                }
            ],
        },
    }
    _save(ctx, f"invalidate-envelope{suffix}.json", envelope)
    reply = _exec(
        ctx,
        worker,
        component,
        "seed-client",
        _DISPATCH,
        {"endpoint": endpoint + "generate", "worker_id": target, "mode": "invalidate", "payload": envelope},
        f"invalidate-result{suffix}.jsonl",
    )
    if json.loads(reply.splitlines()[-1]) != {"mode": "invalidate", "target": target, "reply_count": 1}:
        raise RuntimeError("kv.invalidate carrier reply does not identify the run's Worker.")
    # Status poll only: read the Worker log until the hint result appears. Nothing is resent. A context whose
    # deadline is the poll's end bounds every read in it (the log read and its identity checks) by the remaining time.
    poll = replace(ctx, deadline=min(ctx.deadline, time.monotonic() + _INVALIDATE_POLL_SECONDS))
    log, result = "", None
    try:
        while True:
            log = _log(poll, worker, component, "main")
            result = _invalidate_result(log, message_id, set(hashes) if suffix else None)
            if result is not None:
                break
            time.sleep(poll.timeout(1))
    except TimeoutError:
        if time.monotonic() >= ctx.deadline:
            raise  # the run's own time_limit, not the poll window
    finally:
        if log:
            _save(ctx, f"invalidate-worker{suffix}.log", log)
    if result is None:
        raise RuntimeError("kv.invalidate result never appeared in the Worker log.")
    _save(ctx, f"invalidate-status{suffix}.txt", result + "\n")
    # The Guard must still list every seeded block after the Worker was emptied.
    _seed_ack(_cut(ctx, args, frontend, f"cleared{suffix}"), _guard_endpoint(frontend), hashes)


def _guard_producer(ctx: DriverContext, args: DriverArgs, frontend: dict, worker: dict, producer: _Producer) -> dict:
    """Stamp the Frontend's guard-kv-producer and require that it publishes for this run's Worker."""
    log = _log(ctx, frontend, args.frontend_component, _GUARD_PRODUCER)
    marker = "KVCR Guard producer scope: "
    scope = json.loads(_only([line.split(marker, 1)[1] for line in log.splitlines() if marker in line], marker.strip()))
    if (
        scope.get("worker_uid") != worker["uid"]
        or scope.get("kv_state_endpoint") != f"{producer.namespace}/backend/generate"
    ):
        raise RuntimeError("guard-kv-producer publishes for another Worker.")
    identity = {
        "pod": frontend["name"],
        "pod_uid": frontend["uid"],
        "container": _GUARD_PRODUCER,
        "container_id": frontend["containers"][_GUARD_PRODUCER],
        "scope": scope,
    }
    _save(ctx, "guard-kv-producer.log", log)
    _save(ctx, "guard-kv-producer.json", identity)
    return identity


# Log-record parsing adapted from kvcrbench guard_proof.records (no kvcrbench dependency).
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_FIELD = re.compile(r'(?<![\w.-])([\w.]+)=(?:"([^"\n]*)"|(\[[^\]\n]*\]|[^\s,"]+))')


def _fields(line: str, marker: str) -> dict[str, str]:
    return {key: quoted or bare for key, quoted, bare in _FIELD.findall(line.split(marker, 1)[1])}


def _records(ctx: DriverContext, artifact: str, marker: str) -> list[dict[str, str]]:
    text = _ANSI.sub("", (ctx.output_dir / artifact).read_text())
    return [_fields(line, marker) for line in text.splitlines() if marker in line]


def _require(condition: bool, explanation: str) -> None:
    if not condition:
        raise ValueError(explanation)


def _one(rows: list[dict[str, str]], what: str) -> dict[str, str]:
    _require(len(rows) == 1, f"expected one {what}, found {len(rows)}")
    return rows[0]


def _route(ctx: DriverContext, stage: str, worker_id: int) -> dict[str, str]:
    route = _one(
        [
            r
            for r in _records(ctx, "router-after.log", "route request completed ")
            if r.get("x_request_id") == f"{ctx.run_id}-{stage}"
        ],
        f"{stage} route",
    )
    _require(
        route.get("request.outcome") == "success"
        and route.get("worker_id") == str(worker_id)
        and route.get("request.attempt") == "0",
        f"{stage} route did not succeed on the run's Worker at its first attempt",
    )
    return route


_JOIN_BASIS = (
    "native hash (key[48:64]) + zero group suffix (key[64:72]); hash bytes [0:48] not compared: "
    "no seed-time full-key source in KVCR v2 (twin Guard has no inventory sink); "
    "ruling reasoner-20261221T234819Z"
)


def _guard_served(ctx: DriverContext, worker_id: int, endpoint: str, incarnation: str, hashes: list[int]) -> dict:
    """Join the warm read: route, Worker fetch admission and delivery, Guard source completion (r35 score.py)."""
    warm, cold = _route(ctx, "warm", worker_id)["request_id"], _route(ctx, "cold", worker_id)["request_id"]
    # Cold negative: the Worker log must first hold the cold request's own completion row (an empty or unrelated
    # capture proves nothing); then no remote hint admission, kv.fetch result or remote_deliver row may name it.
    cold_own = re.compile(re.escape(cold) + r"(?:-[0-9a-fA-F]{8})?")
    cold_lines = _ANSI.sub("", (ctx.output_dir / "cold-consumer.log").read_text()).splitlines()
    cold_id = re.compile(rf"(?<![\w-]){re.escape(cold)}(?:-[0-9a-fA-F]{{8}})?(?![\w-])")
    _require(
        any("request completed" in line and cold_id.search(line) for line in cold_lines),
        "the cold Worker log holds no completion row for the cold request",
    )
    reached = [
        line
        for line in cold_lines
        if (
            "KVCR_EVENT " in line
            and ("remote_hint_admitted" in line or "remote_deliver" in line)
            and cold_own.fullmatch(_fields(line, "KVCR_EVENT ").get("request_id", ""))
        )
        or (
            "KV hint result; " in line
            and _fields(line, "KV hint result; ").get("action_type") == "kv.fetch"
            and cold_own.fullmatch(_fields(line, "KV hint result; ").get("request_id", ""))
        )
    ]
    _require(not reached, f"cold control reached a remote source: {len(reached)} hint, kv.fetch or remote_deliver rows")
    own = re.compile(re.escape(warm) + r"(?:-[0-9a-fA-F]{8})?")
    hint = _one(
        [
            r
            for r in _records(ctx, "warm-consumer.log", "KVCR_EVENT remote_hint_admitted ")
            if own.fullmatch(r.get("request_id", ""))
        ],
        "Worker kv.fetch admission",
    )
    rid = hint["request_id"]
    _require(
        hint.get("source") == endpoint
        # The hint row may omit the incarnation (r35); when present it must be this Guard's. The keys row and the Guard
        # completion below check it strictly.
        and hint.get("source_incarnation", incarnation) == incarnation
        and sorted(json.loads(hint.get("block_hashes", "[]"))) == sorted(hashes),
        "Worker hint admission does not match the Guard binding",
    )
    accepted = _one(
        [
            r
            for r in _records(ctx, "warm-consumer.log", "KV hint result; ")
            if r.get("request_id") == rid and r.get("action_type") == "kv.fetch"
        ],
        "kv.fetch result",
    )
    _require(
        accepted.get("status") == "ACCEPTED" and accepted.get("message_id") == hint.get("message_id"),
        "kv.fetch not accepted",
    )
    transfer = _one(
        [
            r
            for r in _records(ctx, "warm-consumer.log", "KVCR_EVENT target_transfer_completed ")
            if r.get("request_id") == rid and r.get("scope") == "remote_deliver"
        ],
        "remote_deliver completion",
    )
    op, blocks = transfer.get("op", ""), str(len(hashes))
    _require(
        op.isdecimal()
        and int(op) > 0
        and transfer.get("source") == endpoint
        and transfer.get("result") == "success"
        and transfer.get("requested") == transfer.get("blocks") == blocks
        and transfer.get("unserved") == "-"
        and transfer.get("bytes", "").isdecimal()
        and int(transfer["bytes"]) > 0,
        "remote_deliver did not move every seeded block from this Guard",
    )
    keys = _one(
        [
            r
            for r in _records(ctx, "warm-consumer.log", "KVCR_EVENT remote_deliver_keys ")
            if r.get("request_id") == rid and r.get("op") == op
        ],
        "remote_deliver key row",
    )
    delivered = keys.get("block_keys", "").split(":")
    _require(
        keys.get("source") == endpoint and keys.get("source_incarnation") == incarnation,
        "remote_deliver keys do not match the Guard binding",
    )
    # Each key is a 32-byte block hash and a 4-byte suffix in hex (r24); its native hash is the hash's low 8 bytes.
    _require(
        len(delivered) == len(hashes)
        and all(re.fullmatch(r"[0-9a-f]{72}", key) for key in delivered)
        and {int(key[48:64], 16) for key in delivered} == set(hashes)
        and all(key[64:72] == "00000000" for key in delivered),
        "remote_deliver keys are not the seeded native hashes with a zero group suffix",
    )
    source = _one(
        [
            r
            for r in _records(ctx, "guard-after.log", "KVCR_EVENT source_transfer_completed ")
            if r.get("op") == op
            and r.get("target") == keys.get("target")
            and r.get("source_incarnation") == incarnation
        ],
        "Guard source completion",
    )
    _require(
        source.get("blocks") == blocks
        and source.get("result") == "success"
        and source.get("bytes") == transfer["bytes"],
        "Guard and Worker disagree on the delivered blocks or bytes",
    )
    return {
        "route_request_id": warm,
        "request_id": rid,
        "op": op,
        "bytes": int(transfer["bytes"]),
        "target": keys["target"],
        "keys": keys["block_keys"],
        "join": _JOIN_BASIS,
    }


_LABEL = re.compile(r'\s*([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"\s*(?:,|$)')
# No timestamp: the exporter emits none, and a sample that carries one is rejected as unparseable.
_SAMPLE = re.compile(r"^(vllm:[A-Za-z0-9_:]+)(?:\{(.*)\})? +(\S+) *$")
_UNESCAPE = {"\\": "\\", '"': '"', "n": "\n"}
Labels = tuple[tuple[str, str], ...]


def _parse_labels(body: str) -> Labels:
    """
    Parse a Prometheus exposition label body into a sorted tuple of pairs, or raise ValueError.

    Backslash, quote and newline escapes are decoded and commas inside quoted values are kept. A label with an
    empty value is dropped: Prometheus treats it as absent, so a series differing only by an empty label is the same.
    """
    pairs, pos = [], 0
    while pos < len(body):
        m = _LABEL.match(body, pos)
        _require(m is not None, f"unparseable metric labels: {body!r}")
        assert m is not None
        _require(
            all(e in _UNESCAPE for e in re.findall(r"\\(.)", m.group(2))),
            f"unknown escape in metric labels: {body!r}",
        )
        value = re.sub(r"\\(.)", lambda e: _UNESCAPE[e.group(1)], m.group(2))
        pairs.append((m.group(1), value))
        pos = m.end()
    names = [k for k, _ in pairs]
    _require(len(set(names)) == len(names), f"duplicate label name in {body!r}")
    return tuple(sorted((k, v) for k, v in pairs if v))


def _render(labels: Labels) -> str:
    return "{" + ",".join(f"{k}={json.dumps(v)}" for k, v in labels) + "}"


def _scrape(ctx: DriverContext, artifact: str) -> list[tuple[str, Labels, float]]:
    """Every vllm: sample of one scrape as (name, canonical labels, value); any line that does not parse fails."""
    samples = []
    for line in (ctx.output_dir / artifact).read_text().split("\n"):  # never splitlines(): U+2028 etc. are not breaks
        line = line.removesuffix("\r")
        if not line.startswith("vllm:"):
            continue
        _require(
            not any(unicodedata.category(c) in ("Cc", "Zl", "Zp") for c in line),
            f"control character in metric line in {artifact}: {line[:120]!r}",
        )
        m = _SAMPLE.match(line)
        _require(m is not None, f"unparseable metric line in {artifact}: {line[:120]!r}")
        assert m is not None
        try:
            value = float(m.group(3))
        except ValueError:
            raise ValueError(f"unparseable metric value in {artifact}: {line[:120]!r}") from None
        samples.append((m.group(1), _parse_labels(m.group(2) or ""), value))
    return samples


def _counter(ctx: DriverContext, artifact: str, name: str, **match: str) -> tuple[Labels, int]:
    """Return the one vllm:{name} series whose labels include every label in match, and its integer value."""
    rows = [
        (labels, value)
        for n, labels, value in _scrape(ctx, artifact)
        if n == f"vllm:{name}" and match.items() <= dict(labels).items()
    ]
    _require(len(rows) == 1, f"expected one {name} {match} series in {artifact}, found {len(rows)}")
    value = rows[0][1]
    _require(value >= 0 and value.is_integer(), f"invalid {name} counter in {artifact}")
    return rows[0][0], int(value)


def _delta(ctx: DriverContext, stage: str, name: str, **match: str) -> int:
    (labels, before), (after_labels, after) = (
        _counter(ctx, f"{stage}-{edge}.prom", name, **match) for edge in ("before", "after")
    )
    _require(labels == after_labels and after >= before, f"{name} {match} series changed during the {stage} probe")
    return after - before


def _identity(worker_id: int) -> dict[str, str]:
    """Return the verified Worker's metric labels: its hex instance ID (vllm's worker_id label) and engine 0."""
    return {"worker_id": format(worker_id, "x"), "engine": "0"}


def _deltas(ctx: DriverContext, stage: str, who: dict[str, str]) -> dict[str, int]:
    return {
        name: _delta(ctx, stage, f"{name}_total", **who)
        for name in (
            "prefix_cache_queries",
            "prefix_cache_hits",
            "external_prefix_cache_queries",
            "external_prefix_cache_hits",
        )
    }


def _kvcr_counts(ctx: DriverContext, stage: str, scope: str) -> tuple[dict[Labels, float], dict[Labels, float]]:
    """Each KVCR observation-count series whose scope label is exactly scope, in the probe's two scrapes."""
    scrapes = []
    for edge in ("before", "after"):
        series: dict[Labels, float] = {}
        for name, labels, value in _scrape(ctx, f"{stage}-{edge}.prom"):
            if name == "vllm:kvcr_duration_seconds_count" and dict(labels).get("scope") == scope:
                _require(labels not in series, f"duplicate {scope} series {_render(labels)} in {stage}-{edge}.prom")
                series[labels] = value
        scrapes.append(series)
    return scrapes[0], scrapes[1]


def _local_deliver(ctx: DriverContext, stage: str) -> int:
    """
    Per-series delta of KVCR local_deliver observations over one probe: 0, or ValueError if any series moved.

    A series absent from both scrapes counts as 0. Series are compared one by one, never summed first, so a rise in one
    series cannot be cancelled by a fall or disappearance in another.
    """
    before, after = _kvcr_counts(ctx, stage, "local_deliver")
    for labels in sorted(before.keys() | after.keys()):
        _require(
            labels in before and labels in after,
            f"local_deliver series {labels} appeared or disappeared during the {stage} probe",
        )
        _require(after[labels] >= before[labels], f"local_deliver series {labels} fell during the {stage} probe")
        _require(
            after[labels] == before[labels],
            f"local_deliver series {labels} rose by {after[labels] - before[labels]:g} during the {stage} probe",
        )
    return 0


def _remote_deliver(ctx: DriverContext, stage: str, who: dict[str, str]) -> str:
    """
    Return the one remote_deliver series that moved over the probe, by one successful observation; absent before is 0.

    The series must carry the verified Worker's identity (who); one that moved on another Worker is no evidence.
    """
    before, after = _kvcr_counts(ctx, stage, "remote_deliver")
    _require(before.keys() <= after.keys(), f"a remote_deliver series disappeared during the {stage} probe")
    moved = {labels: count - before.get(labels, 0) for labels, count in after.items() if count != before.get(labels, 0)}
    _require(
        list(moved.values()) == [1] and dict(next(iter(moved))).get("result") == "success",
        f"remote_deliver count did not rise by one successful observation during the {stage} probe: {moved}",
    )
    labels = next(iter(moved))
    _require(
        who.items() <= dict(labels).items(),
        f"the moved remote_deliver series is not the verified Worker's {who}: {_render(labels)}",
    )
    return _render(labels)


def _tier_delta(ctx: DriverContext, stage: str, name: str, **match: str) -> int:
    """
    Return the delta of one vllm:{name} series set over a probe, pairing before and after by the FULL label set.

    A series only in the after scrape is a first observation (its value is its delta); a series only in the before
    scrape is never subtracted from another series, so a disappearance cannot hide a hit that appears elsewhere.
    """
    scrapes = []
    for edge in ("before", "after"):
        found = [
            (labels, value)
            for n, labels, value in _scrape(ctx, f"{stage}-{edge}.prom")
            if n == f"vllm:{name}" and match.items() <= dict(labels).items()
        ]
        rows = dict(found)
        _require(len(rows) == len(found), f"duplicate {name} {match} series in {stage}-{edge}.prom")
        scrapes.append(rows)
    before, after = scrapes
    _require(
        all(v >= 0 and v.is_integer() for rows in scrapes for v in rows.values()),
        f"invalid {name} {match} counters in {stage}",
    )
    _require(all(v >= before.get(k, 0.0) for k, v in after.items()), f"{name} {match} fell during the {stage} probe")
    return int(sum(v - before.get(k, 0.0) for k, v in after.items()))


_FINISH_REASONS = ("stop", "length", "abort", "error", "repetition")


def _consumer_reused(
    ctx: DriverContext, delivery: dict, hashes: list[int], size: int, prompt: int, worker_id: int
) -> dict:
    """
    PROVEN from the warm read's own counters and HTTP response, joined to the Guard's delivery (r35 stock_vllm.py).

    Stock vLLM logs no per-request load row, so the tokens bind to the Guard's op only by a one-request bracket: the
    scrapes around the warm read hold exactly one finished request and one TTFT observation (reasoner 003839Z).
    Every metric family used here must carry the verified Worker's identity, so one Worker's series cannot be combined
    with another's. A recorded KVCR load row for the warm request, when present, must agree with the Guard's delivery;
    a stock-vLLM Worker writes none, and its absence is not held against the claim.
    """
    who = _identity(worker_id)
    external = len(hashes) * size
    warm, cold = _deltas(ctx, "warm", who), _deltas(ctx, "cold", who)
    _require(
        warm
        == {
            "prefix_cache_queries": prompt,
            "prefix_cache_hits": 0,
            "external_prefix_cache_queries": prompt,
            "external_prefix_cache_hits": external,
        },
        "warm read was not one request loading every seeded block externally with zero local hits",
    )
    _require(cold["external_prefix_cache_hits"] == 0 and cold["prefix_cache_hits"] == 0, "cold control was not cold")
    sources = {
        source: _delta(ctx, "warm", "prompt_tokens_by_source_total", source=source, **who)
        for source in ("local_compute", "local_cache_hit", "external_kv_transfer")
    }
    _require(
        sources == {"local_compute": prompt - external, "local_cache_hit": 0, "external_kv_transfer": external},
        f"warm prompt tokens by source are {sources}",
    )
    local = _local_deliver(ctx, "warm")  # raises unless every local_deliver series is unchanged (a local KVCR-tier hit)
    remote = _remote_deliver(ctx, "warm", who)
    # The Worker's own CPU primary tier is consulted before KVCR: no primary hit may stand in for the Guard's
    # blocks, and the KVCR tier must have served every block and the op's bytes.
    _require(
        _tier_delta(ctx, "warm", "kv_offload_tiering_chunk_hits_total", tier="0:primary", **who) == 0,
        "the warm read hit the Worker's own primary tier",
    )
    _require(
        _tier_delta(ctx, "warm", "kv_offload_tiering_chunk_hits_total", tier="1:kvcr", **who) == len(hashes)
        and _tier_delta(ctx, "warm", "kv_offload_tiering_read_bytes_total", tier="1:kvcr", **who) == delivery["bytes"],
        "the KVCR tier did not serve every seeded block and the Guard delivery's bytes during the warm read",
    )
    own = re.compile(re.escape(delivery["route_request_id"]) + r"(?:-[0-9a-fA-F]{8})?")
    loads = [
        r for r in _records(ctx, "warm-consumer.log", "KVCR load completed ") if own.fullmatch(r.get("request_id", ""))
    ]
    for load in loads:
        _require(load.get("result", "success") == "success", f"vLLM load line reports result={load.get('result')}")
        _require(
            load.get("op") == delivery["op"]
            and set(load.get("block_keys", "").split(":")) == set(delivery["keys"].split(":")),
            "vLLM load line names another operation or other keys than the Guard delivery",
        )
    response = json.loads((ctx.output_dir / "warm-response.json").read_text())
    body = json.loads(response["body"])
    choice = _one(body["choices"], "warm completion choice")
    _require(
        response["status"] == 200
        and [v for k, v in response["headers"] if k.lower() == "x-request-id"] == [f"{ctx.run_id}-warm"]
        and body["id"] == "cmpl-" + delivery["route_request_id"],
        "warm HTTP response is not the routed warm request",
    )
    usage = body["usage"]
    _require(
        usage["prompt_tokens"] == prompt and usage["prompt_tokens_details"]["cached_tokens"] == external,
        f"warm HTTP usage is not {prompt} prompt tokens with {external} cached",
    )
    for reason in _FINISH_REASONS:
        finished = _delta(ctx, "warm", "request_success_total", finished_reason=reason, **who)
        _require(finished == int(reason == choice["finish_reason"]), "the warm scrape bracket holds another request")
    _require(
        _delta(ctx, "warm", "time_to_first_token_seconds_count", **who) == 1,
        "the warm scrape bracket holds other than one TTFT observation",
    )
    return {
        "warm": warm,
        "cold": cold,
        "prompt_tokens_by_source": sources,
        "local_deliver_delta": local,
        "remote_deliver_series": remote,
        "kvcr_load_rows": len(loads),
        "http_usage": usage,
    }


def _claims(
    ctx: DriverContext,
    args: DriverArgs,
    worker_id: int,
    endpoint: str,
    hashes: list[int],
    prompt: int,
    elapsed: dict[str, float],
) -> list[dict]:
    """Score the four claims from this run's artifacts. Only PROVEN or MISSING; nothing is inferred."""

    def claim(name: str, evidence: list[str], check) -> dict:
        try:
            return {"claim": name, "status": "PROVEN", "evidence": evidence, "detail": check()}
        except (ValueError, KeyError, TypeError, OSError) as error:
            return {"claim": name, "status": "MISSING", "evidence": evidence, "detail": str(error)}

    cuts = [f"confirmed-copies-{stage}.json" for stage in ("seed", "before", "cleared", "after")]
    # The seed cut was validated by _seed_ack before anything else ran.
    incarnation = json.loads((ctx.output_dir / cuts[0]).read_text())["guard_incarnation"]
    try:
        feeds = [json.loads((ctx.output_dir / cut).read_text()) for cut in cuts]
        retained = all(
            f["guard_incarnation"] == incarnation and sorted(f["complete_native_ids"]) == sorted(hashes) for f in feeds
        )
    except (ValueError, KeyError, TypeError, OSError):
        retained = False
    survived = {
        "claim": "cache survived",
        "status": "MISSING",
        "evidence": cuts,
        "detail": "ruling C: no server is lost in this run, so loss survival is not tested; the Guard copy feed "
        + ("listed" if retained else "did not list")
        + " every seeded block under one incarnation at seed, before, cleared and after",
    }
    logs = ["router-after.log", "warm-consumer.log", "cold-consumer.log", "guard-after.log"]
    delivery: dict = {}

    def served() -> dict:
        delivery.update(_guard_served(ctx, worker_id, endpoint, incarnation, hashes))
        return delivery

    guard = claim("Guard served", logs, served)
    # Evidence only, no verdict: the warm route's router overlap_blocks (seed_blocks would mean the emptying missed the
    # router).
    try:
        guard["warm_route_overlap_blocks"] = _route(ctx, "warm", worker_id).get("overlap_blocks", "absent")
    except (ValueError, KeyError, TypeError, OSError):
        guard["warm_route_overlap_blocks"] = "unavailable"
    prom = [f"{stage}-{edge}.prom" for stage in ("warm", "cold") for edge in ("before", "after")]
    if guard["status"] == "PROVEN":
        reused = claim(
            "consumer reused",
            [*prom, "warm-response.json"],
            lambda: _consumer_reused(ctx, delivery, hashes, args.block_size, prompt, worker_id),
        )
    else:
        reused = {"claim": "consumer reused", "status": "MISSING", "evidence": prom, "detail": "requires Guard served"}
    latency = {
        "claim": "latency improved",
        "status": "MISSING",
        "evidence": ["warm-response.json", "cold-response.json"],
        "detail": f"one Guard-served read and one cold control (HTTP elapsed ms {elapsed}); a latency claim needs "
        "P50/P90 across repeated seed-clear-read cycles",
    }
    return [survived, guard, reused, latency]


def _pair_valid(ctx: DriverContext, worker_id: int, pair: int, blocks: int, size: int) -> None:
    """
    Raise ValueError unless the pair was a Guard-served warm read and a cold control, from its own scrapes.

    Applied to every pair, pair 0 included (its stages have no suffix); blocks is the run's seed_blocks. Later pairs
    accept a not_found invalidate, so each pair proves its own cold start here: the warm read must load all blocks
    externally with no local or primary-tier hit, the KVCR tier must serve every block with no local_deliver and one
    remote_deliver must succeed on the verified Worker; the cold control must hit nothing, locally or externally.
    """
    stage = f"-p{pair}" if pair else ""
    who, warm, cold = _identity(worker_id), f"warm{stage}", f"cold{stage}"
    hits = _deltas(ctx, warm, who)
    _require(
        hits["prefix_cache_hits"] == 0 and hits["external_prefix_cache_hits"] == blocks * size,
        f"pair {pair} warm read was not every seeded block loaded externally with zero local hits: {hits}",
    )
    _require(
        _tier_delta(ctx, warm, "kv_offload_tiering_chunk_hits_total", tier="0:primary", **who) == 0
        and _tier_delta(ctx, warm, "kv_offload_tiering_chunk_hits_total", tier="1:kvcr", **who) == blocks,
        f"pair {pair} warm read was not served by the KVCR tier alone",
    )
    _local_deliver(ctx, warm)
    _remote_deliver(ctx, warm, who)
    hits = _deltas(ctx, cold, who)
    _require(
        hits["prefix_cache_hits"] == 0 and hits["external_prefix_cache_hits"] == 0,
        f"pair {pair} cold control was not cold: {hits}",
    )


def _percentile(values: list[float], q: float) -> float | None:
    """Linear interpolation between closest ranks (numpy's default); None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _median_ci(values: list[float], level: float = 0.95) -> dict | None:
    """
    Distribution-free confidence interval for the median from order statistics.

    The interval is [x_(k), x_(n+1-k)] (1-indexed) for the largest k whose coverage 1 - 2 P(Binomial(n, 1/2) <= k-1)
    is at least level; None when even [min, max] covers less (n < 6 at 95%).
    """
    ordered, n = sorted(values), len(values)
    result, tail = None, 0
    for k in range(1, (n + 1) // 2 + 1):
        tail += math.comb(n, k - 1)
        coverage = 1 - 2 * tail / 2**n
        if coverage < level:
            break
        result = {"low": ordered[k - 1], "high": ordered[n - k], "coverage": coverage, "method": "order statistic"}
    return result


def _latency(requests: list[dict], pairs: int) -> dict:
    """Summarise the valid pairs' probes: per kind P50/P90, and cold - warm TTFT per pair (positive: warm faster)."""
    valid = [r for r in requests if r["valid"]]
    summary: dict[str, Any] = {}
    for kind in ("warm", "cold"):
        rows = [r for r in valid if r["kind"] == kind]
        summary[f"n_{kind}"] = len(rows)
        for metric in ("ttft_ms", "elapsed_ms"):
            values = [r[metric] for r in rows]
            summary[f"{kind}_{metric}"] = {"p50": _percentile(values, 0.5), "p90": _percentile(values, 0.9)}
    # Every requested probe not in a valid pair: failed, never sent after an earlier failure, or in an invalid pair.
    summary["n_failed"] = 2 * pairs - summary["n_warm"] - summary["n_cold"]
    ttft = {(r["pair"], r["kind"]): r["ttft_ms"] for r in valid}
    diffs = [ttft[(p, "cold")] - ttft[(p, "warm")] for p in sorted({p for p, _ in ttft}) if (p, "warm") in ttft]
    summary["paired_ttft_diff_ms"] = {
        "definition": "cold - warm ttft_ms per valid pair; positive means the Guard-served read was faster",
        "n": len(diffs),
        "median": statistics.median(diffs) if diffs else None,
        "ci95": _median_ci(diffs),
    }
    return summary


def _latency_claim(summary: dict, evidence: list[str]) -> dict:
    """For pairs > 1: PROVEN only with at least 8 valid pairs whose median-difference 95% CI is above 0."""
    paired = summary["paired_ttft_diff_ms"]
    ci = paired["ci95"]
    proven = paired["n"] >= 8 and ci is not None and ci["low"] > 0
    return {
        "claim": "latency improved",
        "status": "PROVEN" if proven else "MISSING",
        "evidence": evidence,
        "detail": {
            "rule": "PROVEN only with at least 8 valid pairs and a 95% CI of the median cold - warm TTFT above 0",
            **summary,
        },
    }


def _later_pairs(
    ctx: DriverContext,
    args: DriverArgs,
    frontend: dict,
    worker: dict,
    producer: _Producer,
    hashes: list[int],
    carrier: list[int],
    measured: list[int],
    probes: list[dict],
) -> tuple[set[int], str | None]:
    """
    Run pairs 1..pairs-1, appending each completed probe to probes; return the valid pairs and why the loop stopped.

    Each later pair repeats pair 0's clear and invalidate before its warm read. The clear empties the GPU prefix cache
    the previous warm read filled; the Guard-served read does not re-create the Worker's records of the seeded blocks,
    which pair 0's invalidate removed, so a later invalidate answers FAILED with every hash not_found, accepted for
    pair index >= 1 only. Each pair is validated on its own scrapes; a failure stops the loop, keeping pair 0's proofs.
    """
    valid: set[int] = set()
    for pair in range(1, args.pairs):
        try:
            _clear_and_invalidate(ctx, args, frontend, worker, producer, hashes, carrier, f"-p{pair}")
            # Pair i's cold prompt starts one token after pair i-1's, so its first block, hence its whole block chain
            # (block hashes chain on the parent), differs from every other prompt's.
            cold = list(range(3000 + pair, 3000 + pair + len(measured)))
            for kind, prompt in (("warm", measured), ("cold", cold)):
                stage = f"{kind}-p{pair}"
                probes.append(
                    {"pair": pair, "kind": kind, "stage": stage, **_probe(ctx, args, frontend, worker, stage, prompt)}
                )
            _pair_valid(ctx, producer.worker_id, pair, args.seed_blocks, args.block_size)
            valid.add(pair)
        except Exception as error:  # e.g. the run's time_limit: score what completed
            return valid, f"pair {pair}: {type(error).__name__}: {error}"
    return valid, None


_CLAIMS = ("cache survived", "Guard served", "consumer reused", "latency improved")


def _pair_0_invalid(ctx: DriverContext, args: DriverArgs, worker_id: int, claims: list[dict]) -> str | None:
    """Return why pair 0 is invalid, None when its Guard served and consumer reused are PROVEN and _pair_valid holds."""
    if claims[1]["status"] != "PROVEN" or claims[2]["status"] != "PROVEN":
        return f"Guard served {claims[1]['status']}, consumer reused {claims[2]['status']}"
    try:
        _pair_valid(ctx, worker_id, 0, args.seed_blocks, args.block_size)
    except (ValueError, KeyError, TypeError, OSError) as error:
        return str(error)
    return None


def _fail_unless_every_pair_valid(
    args: DriverArgs, probes: list[dict], stopped: str | None, n_failed: int, invalid_0: str | None
) -> None:
    """Raise RuntimeError if a pair stopped, fewer pairs completed than requested, or a probe failed or was invalid."""
    completed = len({p["pair"] for p in probes if p["kind"] == "cold"})
    if stopped is None and completed == args.pairs and n_failed == 0:
        return
    problems = [f"{completed} of {args.pairs} pairs completed", f"{n_failed} probes failed or invalid"]
    if stopped is not None:
        problems.append(f"stopped at {stopped}")
    if invalid_0 is not None:
        problems.append(f"pair 0 invalid: {invalid_0}")
    raise RuntimeError("dram-guard run failed: " + "; ".join(problems))


def run(ctx: DriverContext, args: DriverArgs) -> None:
    """Seed one worker, empty its own copies, read from the Guard, run a cold control and score the four claims."""
    try:
        _run(ctx, args)
    except BaseException as error:
        # Every exit path leaves a four-claims.json; on failure every claim is MISSING with the failure reason.
        failed = [
            {
                "claim": name,
                "status": "MISSING",
                "evidence": [],
                "detail": f"driver failed: {type(error).__name__}: {error}",
            }
            for name in _CLAIMS
        ]
        # An OSError means it was already written by the run itself, or the output dir is unusable.
        with contextlib.suppress(OSError):
            _save(ctx, "four-claims.json", failed)
        raise


def _run(ctx: DriverContext, args: DriverArgs) -> None:
    if args.frontend_component.casefold() == args.worker_component.casefold():
        raise ValueError("Frontend and worker must be distinct DGD components.")
    control_names = ("main", "kvcr-service", _GUARD_PRODUCER)
    worker_names = ("main", "kv-state-agent", "seed-client")
    frontend = _wait_containers(ctx, args.frontend_component, control_names)
    worker = _stamp(wait_for_pod(ctx, args.worker_component), worker_names)
    _save(ctx, "pods-before.json", {"frontend": frontend, "worker": worker})
    producer = _producer(ctx, args, worker, "producer")
    # v2 has no bootstrap publication; wait for the Frontend to be ready with its Guard unchanged.
    if _stamp(wait_for_pod(ctx, args.frontend_component), control_names) != frontend:
        raise RuntimeError("Frontend or Guard changed before it became ready.")
    _same(ctx, args.worker_component, worker)
    _guard_producer(ctx, args, frontend, worker, producer)

    size = args.block_size
    count = args.seed_blocks * size + 1
    measured = list(range(1000, 1000 + count))
    primer = list(range(2000, 2000 + count))
    cold = list(range(3000, 3000 + count))
    # The invalidate carrier must share no block with measured, primer, cold or warmup (4000..). Past 1000 tokens the
    # ranges overlap, but block hashes chain on the parent, so distinct first blocks keep every chain distinct.
    carrier = list(range(5000, 5000 + count))
    frontend_http = {"host": frontend["ip"], "port": args.frontend_port}
    if args.warmup_requests:
        _exec(
            ctx,
            worker,
            args.worker_component,
            "seed-client",
            _WARMUP,
            {
                **frontend_http,
                "request": _request(args, list(range(4000, 4000 + count))),
                "count": args.warmup_requests,
                "request_id": f"{ctx.run_id}-warmup",
            },
            "warmup.jsonl",
            seconds=180,
        )
    _same(ctx, args.frontend_component, frontend)
    requests = {
        **frontend_http,
        "native_endpoint": producer.raw_endpoint,
        "topic": producer.raw_topic,
        "primer": _request(args, primer),
        "primer_id": f"{ctx.run_id}-primer",
        "request": _request(args, measured),
        "request_id": f"{ctx.run_id}-measured",
    }
    _save(ctx, "capture-requests.json", requests)
    capture = _exec(ctx, worker, args.worker_component, "seed-client", _CAPTURE, requests, "native-frames.jsonl")
    hashes = _hashes(capture, primer, measured, size)
    _save(ctx, "native-hashes.json", hashes)
    if _producer(ctx, args, worker, "producer-post-capture") != producer:
        raise RuntimeError("Producer identity changed while capturing native KV events.")
    _seed(ctx, args, frontend, worker, producer, measured, hashes)
    _cut(ctx, args, frontend, "before")

    # v2 keeps the Worker: no Pod deletion. Both Pods must be unchanged before the clear and the probes.
    _same(ctx, args.worker_component, worker)
    _same(ctx, args.frontend_component, frontend)
    _clear_and_invalidate(ctx, args, frontend, worker, producer, hashes, carrier)
    warm = _probe(ctx, args, frontend, worker, "warm", measured)
    cold_0 = _probe(ctx, args, frontend, worker, "cold", cold)
    _cut(ctx, args, frontend, "after")
    elapsed = {"warm": warm["elapsed_ms"], "cold": cold_0["elapsed_ms"]}
    probes = [
        {"pair": 0, "kind": "warm", "stage": "warm", **warm},
        {"pair": 0, "kind": "cold", "stage": "cold", **cold_0},
    ]
    valid, stopped = _later_pairs(ctx, args, frontend, worker, producer, hashes, carrier, measured, probes)
    claims = _claims(ctx, args, producer.worker_id, _guard_endpoint(frontend), hashes, count, elapsed)
    invalid_0 = _pair_0_invalid(ctx, args, producer.worker_id, claims)
    if invalid_0 is None:
        valid.add(0)
    for probe in probes:
        probe["valid"] = probe["pair"] in valid
    summary = _latency(probes, args.pairs)
    if args.pairs > 1:
        claims[3] = _latency_claim(summary, [f"{p['stage']}-response.json" for p in probes])
    _save(ctx, "four-claims.json", claims)
    clean = stopped is None and summary["n_failed"] == 0 and invalid_0 is None and len(valid) == args.pairs
    workflow = "completed" if clean else "stopped"
    _save(
        ctx,
        "dram-guard-result.json",
        {
            "workflow": workflow,
            "seeded_blocks": len(hashes),
            "http_elapsed_ms": elapsed,
            "guard_kv_producer": "guard-kv-producer.json",
            "claims": "four-claims.json",
            # Additive (r5).
            "timing": "one streamed request per probe: ttft_ms to the first data event with a choice, elapsed_ms "
            "(and http_elapsed_ms) to the end of the same stream",
            "prompt_tokens": count,
            "pairs_requested": args.pairs,
            "pairs_stopped": stopped,
            "requests": probes,
            **summary,
        },
    )
    # After both saves, so the artifacts stand; the raise withholds the runner's success marker (any pairs value).
    _fail_unless_every_pair_valid(args, probes, stopped, summary["n_failed"], invalid_0)
