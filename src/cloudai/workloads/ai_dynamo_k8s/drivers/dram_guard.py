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


"""Seed a stable standalone DRAM Guard from one worker and probe it without deleting the worker."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
import subprocess
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from .pods import list_pods, object_dict, pod_metadata, wait_for_pod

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


_OWNER = r"[0-9a-f]{32}:[0-9a-f]{32}/[0-9a-f]{16}/[0-9a-f]{32}"
_MISSING = {
    "cache_survived": "missing continuous residency proof",
    "guard_served": "missing request, transfer and key joins",
    "consumer_reused": "missing Guard delivery and vLLM load join",
    "latency_improved": "missing controlled latency comparison",
}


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
    owner, publisher = _only(
        re.findall(rf"KV state source advertised\s+cache_owner=({_OWNER})\s+publisher_id=(\d+)", helper),
        "worker cache owner and publisher",
    )
    if _owner_string(source_meta["cache_owner_id"]) != owner or int(publisher) != source_meta["publisher_id"]:
        raise RuntimeError("The advertised source differs from the helper startup identity.")
    _require_slot_zero(ctx, component, pod, owner)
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
        int(publisher),
        worker_id,
        namespace,
        ad["raw_zmq_endpoint"],
        ad["raw_topic"],
        digest,
    )


_GROVE_INDEX = "grove.io/podclique-pod-index"


def _require_slot_zero(ctx: DriverContext, component: str, pod: Any, owner: str) -> None:
    """Grove labels the Pod index; without Grove the component label must select exactly this one Pod."""
    index = (pod.metadata.labels or {}).get(_GROVE_INDEX)
    if index is None:
        pods = list_pods(ctx, component)
        if len(pods) != 1 or pod_metadata(pods[0]).uid != pod.metadata.uid:
            raise RuntimeError(f"Without a Grove Pod index, {component} must have exactly one Pod; found {len(pods)}.")
    elif index != "0":
        raise RuntimeError(f"The standalone Guard PoC requires the {component} Pod at Grove index zero.")
    if int(owner.rsplit("/", 1)[1], 16) != 0:
        raise RuntimeError("The standalone Guard PoC requires exactly one worker in slot zero.")


def _owner_string(raw: dict) -> str:
    pool = raw["pool"]
    domain = pool["indexer_domain"]

    def hex_identity(value: Any) -> str:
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

_BOOTSTRAP = """
import tempfile
from pathlib import Path

if (os.environ.get("POD_NAMESPACE"), os.environ.get("GRAPH_LABEL")) != (data["namespace"], data["graph"]):
    sys.exit("frontend graph identity changed before bootstrap")
base = Path("/guard-bootstrap")
target = base / "ready"
if os.path.lexists(target):
    sys.exit("Guard bootstrap already published")
with tempfile.TemporaryDirectory(dir=base) as tmp:
    staged = Path(tmp) / "ready"
    staged.mkdir(mode=0o755)
    for name, body in data["files"].items():
        (staged / name).write_text(body)
    (staged / "GO").write_text(data["digest"] + "\\n")
    staged.rename(target)
for name, body in data["files"].items():
    if (target / name).read_text() != body:
        sys.exit("published Guard bootstrap differs")
print((target / "GO").read_text().strip())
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
    await asyncio.wait_for(client.wait_for_instances(), timeout=15)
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

_REQUEST = (
    _HTTP
    + """
result = call("/v1/completions", data["request"], data["request_id"])
print(json.dumps(result), flush=True)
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
    seconds: float = 45,
) -> str:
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
    with (ctx.output_dir / artifact).open("x") as stdout, (ctx.output_dir / f"{artifact}.stderr").open("x") as stderr:
        result = subprocess.run(command, stdout=stdout, stderr=stderr, timeout=timeout, check=False)
    _same(ctx, component, stamp)
    if result.returncode:
        raise RuntimeError(f"DRAM Guard call failed ({result.returncode}); see {artifact}.stderr.")
    return (ctx.output_dir / artifact).read_text()


def _bootstrap(ctx: DriverContext, args: DriverArgs, frontend: dict, producer: _Producer) -> None:
    endpoint = f"tcp://{_address(frontend['ip'])}:23380"
    owner = producer.owner.rsplit("/", 1)[0] + f"/{1:032x}"
    guard = {
        "compatibility_digest": producer.digest,
        "sources": [
            {
                "endpoint": producer.endpoint,
                "incarnation": producer.incarnation,
                "source_id": producer.owner,
                "source_incarnation": str(producer.publisher),
            }
        ],
    }
    router = {
        "endpoint": f"{producer.namespace}/backend/generate",
        "model_name": args.model,
        "block_size": args.block_size,
        "owner_id": owner,
        "control_endpoint": endpoint,
        "snapshot_path": "/guard-residency/residency.json",
    }
    _save(ctx, "guard.json", guard)
    _save(ctx, "router.json", router)
    files = {
        f"{key}.json": json.dumps(value, sort_keys=True) + "\n" for key, value in (("guard", guard), ("router", router))
    }
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    published = _exec(
        ctx,
        frontend,
        args.frontend_component,
        "main",
        _BOOTSTRAP,
        {"namespace": ctx.namespace, "graph": ctx.name, "files": files, "digest": digest},
        "bootstrap.txt",
    )
    if published.strip() != digest:
        raise RuntimeError("No matching Guard bootstrap publication was observed.")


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

_WAIT_SEED = """
import time
from pathlib import Path

path = Path("/dram-guard/inventory.jsonl")
while True:
    if path.is_symlink():
        sys.exit("Guard inventory must be a regular file")
    if path.is_file():
        with path.open() as source:
            content = source.read(8 * 1024 * 1024 + 1)
        if len(content) > 8 * 1024 * 1024:
            sys.exit("Guard inventory exceeds capture limit")
        for line in content.splitlines(keepends=True):
            if not line.endswith("\\n"):
                continue
            event = json.loads(line)
            if event.get("kind") == "hint_completed" and event.get("message_id") == data["message_id"]:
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


def _seed_ack(inventory: str, message_id: str, hashes: list[int]) -> None:
    live: dict[str, int] = {}
    acknowledgements = []
    for line in inventory.splitlines():
        row = json.loads(line)
        if row.get("kind") == "hint_completed":
            if row.get("message_id") == message_id:
                acknowledgements.append(row)
        elif row["removed"]:
            for key in row["keys"]:
                live.pop(key, None)
            remove_hashes = set(row["block_hashes"])
            live = {key: alias for key, alias in live.items() if alias not in remove_hashes}
        else:
            live.update(zip(row["keys"], row["block_hashes"], strict=True))
    ack = _only(acknowledgements, "Guard acknowledgement of the direct seed")
    if (
        ack.get("action_type") != "kv.prefetch"
        or ack.get("action_id") != "a1"
        or sorted(ack["block_hashes"]) != sorted(hashes)
        or any(list(live.values()).count(h) != 1 for h in hashes)
    ):
        raise RuntimeError("Guard inventory does not confirm every seed block.")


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
                        "destination_control_endpoint": f"tcp://{_address(frontend['ip'])}:23380",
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
    inventory = _exec(
        ctx,
        frontend,
        args.frontend_component,
        "kvcr-service",
        _WAIT_SEED,
        {"message_id": message_id},
        "inventory-before.jsonl",
    )
    _seed_ack(inventory, message_id, hashes)


def _cut(ctx: DriverContext, args: DriverArgs, frontend: dict, stage: str) -> None:
    # The v2 copy feed is mounted in kvcr-service (its writer) and guard-kv-producer, not in main.
    _exec(
        ctx,
        frontend,
        args.frontend_component,
        "kvcr-service",
        _READ,
        {"path": "/guard-residency/confirmed-copies.json"},
        f"confirmed-copies-{stage}.json",
    )
    _log_to(ctx, frontend, args.frontend_component, "main", f"router-{stage}.log")
    _log_to(ctx, frontend, args.frontend_component, "kvcr-service", f"guard-{stage}.log")


def _log_to(ctx: DriverContext, stamp: dict, component: str, container: str, artifact: str) -> None:
    _save(ctx, artifact, _log(ctx, stamp, component, container))


def _probe(
    ctx: DriverContext,
    args: DriverArgs,
    frontend: dict,
    worker: dict,
    stage: str,
    prompt: list[int],
) -> float:
    data = {"host": worker["ip"], "port": args.metrics_port}
    _exec(ctx, worker, args.worker_component, "seed-client", _METRICS, data, f"{stage}-before.prom")
    request = _request(args, prompt)
    _save(ctx, f"{stage}-request.json", request)
    _same(ctx, args.frontend_component, frontend)
    raw = _exec(
        ctx,
        worker,
        args.worker_component,
        "seed-client",
        _REQUEST,
        {"host": frontend["ip"], "port": args.frontend_port, "request": request, "request_id": f"{ctx.run_id}-{stage}"},
        f"{stage}-response.json",
    )
    _same(ctx, args.frontend_component, frontend)
    _exec(ctx, worker, args.worker_component, "seed-client", _METRICS, data, f"{stage}-after.prom")
    _log_to(ctx, worker, args.worker_component, "main", f"{stage}-consumer.log")
    return float(json.loads(raw)["elapsed_ms"])


def run(ctx: DriverContext, args: DriverArgs) -> None:
    """Warm and seed one worker, then archive two isolated probes against the same worker."""
    if args.frontend_component.casefold() == args.worker_component.casefold():
        raise ValueError("Frontend and worker must be distinct DGD components.")
    control_names = ("main", "kvcr-service")
    worker_names = ("main", "kv-state-agent", "seed-client")
    frontend = _wait_containers(ctx, args.frontend_component, control_names)
    worker = _stamp(wait_for_pod(ctx, args.worker_component), worker_names)
    _save(ctx, "pods-before.json", {"frontend": frontend, "worker": worker})
    producer = _producer(ctx, args, worker, "producer")
    _bootstrap(ctx, args, frontend, producer)
    if _stamp(wait_for_pod(ctx, args.frontend_component), control_names) != frontend:
        raise RuntimeError("Frontend or Guard changed during bootstrap.")
    _same(ctx, args.worker_component, worker)

    size = args.block_size
    count = 4 * size + 1
    measured = list(range(1000, 1000 + count))
    primer = list(range(2000, 2000 + count))
    cold = list(range(3000, 3000 + count))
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

    # v2 keeps the Worker: no Pod deletion. Both Pods must be unchanged before the probes.
    _same(ctx, args.worker_component, worker)
    _same(ctx, args.frontend_component, frontend)
    warm_ms = _probe(ctx, args, frontend, worker, "warm", measured)
    cold_ms = _probe(ctx, args, frontend, worker, "cold", cold)
    _exec(
        ctx,
        frontend,
        args.frontend_component,
        "kvcr-service",
        _READ,
        {"path": "/dram-guard/inventory.jsonl"},
        "inventory-after.jsonl",
    )
    _cut(ctx, args, frontend, "after")
    _save(
        ctx,
        "dram-guard-result.json",
        {
            "workflow": "completed",
            "seeded_blocks": len(hashes),
            "http_elapsed_ms": {"warm": warm_ms, "cold": cold_ms},
            "claims": _MISSING,
        },
    )
