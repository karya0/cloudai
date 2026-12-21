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

import asyncio
import json
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cloudai.systems.kubernetes.kubernetes_job import RUN_ID_LABEL
from cloudai.workloads.ai_dynamo_k8s.drivers import base, dram_guard
from cloudai.workloads.ai_dynamo_k8s.drivers import pods as pods_module
from cloudai.workloads.ai_dynamo_k8s.drivers.base import DriverContext
from cloudai.workloads.ai_dynamo_k8s.drivers.pods import COMPONENT_LABEL, GRAPH_LABEL


def _jsonl(*records):
    return "\n".join(json.dumps(record) for record in records)


def _store(tokens, hashes):
    return {
        "type": "BlockStored",
        "medium": "CPU",
        "ownership": "kvcr",
        "token_ids": tokens,
        "block_size": 2,
        "block_hashes": hashes,
    }


def test_extracts_ordered_native_hashes_after_the_primer():
    barrier = {"seq": 7, "events": [_store([10, 11], [212])]}
    frames = {"seq": 8, "events": [_store([20, 21, 22, 23], [302, 301])]}
    capture = _jsonl({"barrier": barrier}, {"frame": frames}, {"end": True})
    assert dram_guard._hashes(capture, [10, 11], [20, 21, 22, 23, 24], 2) == [302, 301]


@pytest.mark.parametrize("bad", ["gap", "primer_duplicate", "removed"])
def test_rejects_ambiguous_or_stale_native_chain(bad):
    barrier = {"seq": 7, "events": [_store([10, 11], [212])]}
    frames = {"seq": 8, "events": [_store([20, 21], [301])]}
    if bad == "gap":
        frames["seq"] += 1
    if bad == "primer_duplicate":
        barrier["events"].append(_store([20, 21], [301]))
    if bad == "removed":
        frames["events"].append(
            {
                "type": "BlockRemoved",
                "medium": "CPU",
                "ownership": "kvcr",
                "block_hashes": [301],
            }
        )
    capture = _jsonl({"barrier": barrier}, {"frame": frames}, {"end": True})
    with pytest.raises(RuntimeError):
        dram_guard._hashes(capture, [10, 11], [20, 21], 2)


_GUARD = "tcp://192.0.2.1:23380"
_FEED = {"guard_incarnation": "a" * 32, "guard_endpoint": _GUARD, "complete_native_ids": [41, 42]}


def test_seed_ack_accepts_exactly_the_seeded_ids():
    dram_guard._seed_ack(json.dumps(_FEED), _GUARD, [42, 41])


@pytest.mark.parametrize(
    "change",
    [
        {"guard_endpoint": "tcp://192.0.2.9:23380"},
        {"complete_native_ids": [42]},
        {"complete_native_ids": [41, 42, 43]},
        {"complete_native_ids": [41, "42"]},
        {"guard_incarnation": ""},
        {"sequence": 1},
    ],
)
def test_seed_ack_rejects_other_guard_ids_or_shape(change):
    with pytest.raises(RuntimeError, match="copy feed"):
        dram_guard._seed_ack(json.dumps({**_FEED, **change}), _GUARD, [41, 42])


def test_wait_seed_script_compiles():
    compile(dram_guard._EXEC + dram_guard._WAIT_SEED, "wait-seed", "exec")


def test_seed_waits_on_the_copy_feed_in_kvcr_service(monkeypatch, tmp_path):
    reply = json.dumps({"seed_target": 2, "message_id": "test-guard-seed"})
    exec_ = Mock(side_effect=[reply, json.dumps(_FEED)])
    monkeypatch.setattr(dram_guard, "_exec", exec_)
    frontend, worker = {"uid": "frontend", "ip": "192.0.2.1"}, {"uid": "original", "ip": "192.0.2.2"}
    producer = dram_guard._Producer(_GUARD, "inc", "owner", 1, 2, "dynamo", "tcp://x", "t", "digest")

    dram_guard._seed(_ctx(tmp_path), dram_guard.DriverArgs(), frontend, worker, producer, [1, 2], [41, 42])

    _, stamp, component, container, script, data, artifact = exec_.call_args.args
    assert (stamp, component, container, script) == (frontend, "Frontend", "kvcr-service", dram_guard._WAIT_SEED)
    assert data == {"path": "/guard-residency/confirmed-copies.json", "endpoint": _GUARD, "hashes": [41, 42]}
    assert artifact == "confirmed-copies-seed.json"
    assert exec_.call_args.kwargs == {"retries": dram_guard._READ_RETRIES}
    # The seed itself is a send: never retried.
    assert exec_.call_args_list[0].kwargs == {}


def _ctx(tmp_path, core_v1=None):
    return DriverContext(
        name="graph",
        uid="graph-uid",
        namespace="bench",
        api_version="nvidia.com/v1beta1",
        run_id="test",
        core_v1=core_v1 or Mock(),
        custom_objects_api=Mock(),
        output_dir=tmp_path,
        deadline=time.monotonic() + 60,
        kube_config_path=tmp_path / "config",
        kube_context="bench",
    )


def _patch_run(monkeypatch, seed=None):
    frontend = {"uid": "frontend", "ip": "192.0.2.1"}
    worker = {"uid": "original", "ip": "192.0.2.2"}
    producer = dram_guard._Producer(
        "tcp://192.0.2.2:23280", "inc", "owner", 1, 2, "dynamo", "tcp://192.0.2.2:23080", "topic", "digest"
    )
    # Two Pod waits only: any wait for a replacement Worker exhausts the side effects.
    monkeypatch.setattr(dram_guard, "_wait_containers", Mock(return_value=frontend))
    wait = Mock(side_effect=[worker, frontend])
    monkeypatch.setattr(dram_guard, "wait_for_pod", wait)
    monkeypatch.setattr(dram_guard, "_stamp", lambda pod, _: pod)
    monkeypatch.setattr(dram_guard, "_producer", Mock(return_value=producer))
    monkeypatch.setattr(dram_guard, "_same", Mock())
    monkeypatch.setattr(dram_guard, "_exec", Mock())
    monkeypatch.setattr(dram_guard, "_log_to", Mock())
    monkeypatch.setattr(dram_guard, "_hashes", Mock(return_value=[3]))
    monkeypatch.setattr(dram_guard, "_seed", seed or Mock())
    monkeypatch.setattr(dram_guard, "_guard_producer", Mock())
    monkeypatch.setattr(dram_guard, "_clear_and_invalidate", Mock())
    monkeypatch.setattr(dram_guard, "_claims", Mock(return_value=[]))
    probe = Mock(return_value=1.0)
    monkeypatch.setattr(dram_guard, "_probe", probe)
    return worker, probe, wait


def _assert_nothing_deleted(ctx):
    ctx.core_v1.delete_namespaced_pod.assert_not_called()
    ctx.custom_objects_api.delete_namespaced_custom_object.assert_not_called()


def test_failed_seed_writes_no_result(monkeypatch, tmp_path):
    _patch_run(monkeypatch, seed=Mock(side_effect=RuntimeError("no seed acknowledgement")))
    core_v1 = Mock()
    ctx = _ctx(tmp_path, core_v1)

    with pytest.raises(RuntimeError, match="no seed acknowledgement"):
        dram_guard.run(ctx, dram_guard.DriverArgs(warmup_requests=0))

    _assert_nothing_deleted(ctx)
    assert not (tmp_path / "dram-guard-result.json").exists()
    claims = json.loads((tmp_path / "four-claims.json").read_text())
    assert [c["claim"] for c in claims] == list(dram_guard._CLAIMS)
    assert {c["status"] for c in claims} == {"MISSING"}
    assert all("no seed acknowledgement" in c["detail"] for c in claims)


def test_run_probes_the_seeded_worker_without_deleting_it(monkeypatch, tmp_path):
    worker, probe, wait = _patch_run(monkeypatch)
    exec_ = Mock()
    monkeypatch.setattr(dram_guard, "_exec", exec_)
    core_v1 = Mock()
    ctx = _ctx(tmp_path, core_v1)

    dram_guard.run(ctx, dram_guard.DriverArgs(warmup_requests=0))

    _assert_nothing_deleted(ctx)
    assert [c.args[3] for c in probe.call_args_list] == [worker, worker]
    assert wait.call_count == 2
    # No bootstrap publication and no inventory read: only the capture and the two copy-feed cuts.
    artifacts = [c.args[6] for c in exec_.call_args_list]
    assert artifacts == ["native-frames.jsonl", "confirmed-copies-before.json", "confirmed-copies-after.json"]
    dram_guard._clear_and_invalidate.assert_called_once()
    assert (tmp_path / "dram-guard-result.json").exists()
    assert (tmp_path / "four-claims.json").exists()


def test_cut_reads_the_v2_copy_feed_through_kvcr_service(monkeypatch, tmp_path):
    exec_ = Mock()
    monkeypatch.setattr(dram_guard, "_exec", exec_)
    monkeypatch.setattr(dram_guard, "_log_to", Mock())
    frontend = {"uid": "frontend", "ip": "192.0.2.1"}

    dram_guard._cut(_ctx(tmp_path), dram_guard.DriverArgs(), frontend, "before")

    _, stamp, component, container, script, data, artifact = exec_.call_args.args
    assert (stamp, component, container, script) == (frontend, "Frontend", "kvcr-service", dram_guard._READ)
    assert data == {"path": "/guard-residency/confirmed-copies.json"}
    assert artifact == "confirmed-copies-before.json"


_SLOT_ZERO = f"{'01' * 16}:{'02' * 16}/{'03' * 8}/{0:032x}"


def _pod(uid, labels):
    return SimpleNamespace(metadata=SimpleNamespace(uid=uid, labels=labels))


@pytest.mark.parametrize("labels", [{"grove.io/podclique-pod-index": "0"}, {"pod-template-hash": "89b464755"}, None])
def test_slot_zero_accepts_grove_index_or_no_index(labels):
    dram_guard._require_slot_zero("worker", _pod("worker-uid", labels), _SLOT_ZERO)


@pytest.mark.parametrize(
    ("labels", "owner"),
    [
        ({"grove.io/podclique-pod-index": "1"}, _SLOT_ZERO),
        ({}, _SLOT_ZERO[:-1] + "1"),
    ],
)
def test_slot_zero_rejects_nonzero_index_or_owner_slot(labels, owner):
    with pytest.raises(RuntimeError, match="zero"):
        dram_guard._require_slot_zero("worker", _pod("worker-uid", labels), owner)


def _graph_pod(name, uid):
    labels = {COMPONENT_LABEL: "worker", GRAPH_LABEL: "graph", RUN_ID_LABEL: "test"}
    owner = SimpleNamespace(
        controller=True, api_version="nvidia.com/v1beta1", kind="DynamoGraphDeployment", name="graph", uid="graph-uid"
    )
    return SimpleNamespace(
        metadata=SimpleNamespace(
            name=name, uid=uid, labels=labels, namespace="bench", deletion_timestamp=None, owner_references=[owner]
        ),
        status=SimpleNamespace(pod_ip="192.0.2.2", container_statuses=[]),
    )


@pytest.mark.parametrize(("pods", "error"), [(["a"], None), (["a", "b"], "Expected one worker, found 2")])
def test_run_requires_the_one_worker_pod_through_the_real_selector(monkeypatch, tmp_path, pods, error):
    real_same, real_stamp = dram_guard._same, dram_guard._stamp
    _patch_run(monkeypatch)
    core_v1 = Mock()
    core_v1.list_namespaced_pod.return_value = SimpleNamespace(items=[_graph_pod(n, f"{n}-uid") for n in pods])
    ctx = _ctx(tmp_path, core_v1)
    ctx.custom_objects_api.get_namespaced_custom_object.return_value = {
        "metadata": {"uid": "graph-uid", "name": "graph", "namespace": "bench", "labels": {RUN_ID_LABEL: "test"}}
    }
    reached = []

    def producer(ctx, args, stamp, phase):
        with monkeypatch.context() as m:
            m.setattr(dram_guard, "_stamp", real_stamp)  # _same must compare real stamps, not the identity patch
            pod = real_same(ctx, args.worker_component, real_stamp(_graph_pod("a", "a-uid"), ()))
        dram_guard._require_slot_zero(args.worker_component, pod, _SLOT_ZERO)
        reached.append(pod.metadata.uid)
        return dram_guard._Producer("tcp://192.0.2.2:23280", "inc", "owner", 1, 2, "dynamo", "tcp://x", "t", "digest")

    monkeypatch.setattr(dram_guard, "_producer", producer)

    if error:
        with pytest.raises(RuntimeError, match=error):
            dram_guard.run(ctx, dram_guard.DriverArgs(warmup_requests=0))
    else:
        dram_guard.run(ctx, dram_guard.DriverArgs(warmup_requests=0))
        # run() reads the producer twice: once at start and once to re-check its identity after capture.
        assert reached == ["a-uid", "a-uid"]
    _assert_nothing_deleted(ctx)


# Trimmed, anonymized replay of the identity-bearing lines and discovery records of a real v2 worker.
_R1 = Path(__file__).parents[3] / "ref_data" / "dram-guard-v2-r1"


def test_producer_replays_r1_v2_discovery_identity(monkeypatch, tmp_path):
    logs = {c: (_R1 / f"producer-{c.replace('kv-', '')}.txt").read_text() for c in ("main", "kv-state-agent")}
    assert "KV state source advertised" not in logs["kv-state-agent"]  # the v1 line r1 never printed
    records = json.loads((_R1 / "producer-metadata.json").read_text())
    stamp = {
        "name": "dgd-worker-0",
        "uid": "00000000-0000-0000-0000-000000000001",
        "ip": "10.0.0.1",
    }
    # The digest env is not in the r1 evidence; any literal 64-hex value passes the driver's check.
    env = [SimpleNamespace(name="KVCR_COMPATIBILITY_DIGEST", value="ab" * 32)]
    pod = SimpleNamespace(
        spec=SimpleNamespace(containers=[SimpleNamespace(name="main", env=env)]),
        metadata=SimpleNamespace(labels={"grove.io/podclique-pod-index": "0"}),
    )
    monkeypatch.setattr(dram_guard, "_same", Mock(return_value=pod))
    monkeypatch.setattr(dram_guard, "_log", lambda _c, _s, _component, container: logs[container])
    monkeypatch.setattr(dram_guard, "_metadata", lambda _c, _s, suffix: records["state_agent" if suffix else "worker"])

    producer = dram_guard._producer(_ctx(tmp_path), dram_guard.DriverArgs(), stamp, "producer")

    source = next(r for r in records["state_agent"]["event_sources"].values() if r["topic"] == "kv-state-sources-v2")
    assert dram_guard._owner_string(source["metadata"]["cache_owner_id"]) == _SLOT_ZERO
    assert (producer.owner, producer.publisher, producer.worker_id) == (_SLOT_ZERO, 3581648220082870, 0x10C752B2E8A566)
    assert (producer.raw_endpoint, producer.raw_topic) == ("tcp://10.0.0.1:23080", "b63c8253127ddaf1")
    assert producer.incarnation == "2ed4eea1c608422fae81f933b48bf437"


# Clear-and-invalidate (ruling C). Worker identity of the replay: DGD "graph" in namespace "bench", run "replay".
_WORKER_ID = 2125561218019640
_RUNTIME_NS = "bench-graph-2b151f46"
_REPLAY = Path(__file__).parents[3] / "ref_data" / "dram-guard-v2-clear"
_R24_HASHES = [8498126366148878364, 320462051779686362, 6673584948444819451, 10944118617442981928]
_REPLAY_GUARD = "tcp://10.0.0.2:23380"


def _producer_for(namespace=_RUNTIME_NS):
    return dram_guard._Producer(
        "tcp://10.0.0.1:23280", "inc", "owner", 1, _WORKER_ID, namespace, "tcp://10.0.0.1:23080", "t", "d" * 64
    )


def _worker_pod(uid="worker-uid", owner_uid="graph-uid", **labels):
    base = {
        COMPONENT_LABEL: "worker",
        GRAPH_LABEL: "graph",
        RUN_ID_LABEL: "replay",
        "nvidia.com/dynamo-namespace": "bench-graph",
        "nvidia.com/dynamo-worker-hash": "2b151f46",
    }
    owner = SimpleNamespace(
        controller=True, api_version="nvidia.com/v1beta1", kind="DynamoGraphDeployment", name="graph", uid=owner_uid
    )
    return SimpleNamespace(
        metadata=SimpleNamespace(
            name="graph-worker-0",
            uid=uid,
            labels={**base, **labels},
            namespace="bench",
            deletion_timestamp=None,
            owner_references=[owner],
        ),
        status=SimpleNamespace(pod_ip="10.0.0.1", container_statuses=[]),
    )


def _replay_ctx(tmp_path, core_v1=None):
    ctx = replace(_ctx(tmp_path, core_v1), run_id="replay", deadline=time.monotonic() + 600)
    ctx.custom_objects_api.get_namespaced_custom_object.return_value = {
        "metadata": {"uid": "graph-uid", "name": "graph", "namespace": "bench", "labels": {RUN_ID_LABEL: "replay"}}
    }
    return ctx


_WORKER_STAMP = {"name": "graph-worker-0", "uid": "worker-uid", "ip": "10.0.0.1", "containers": {}}


@pytest.mark.parametrize(
    ("pod", "namespace", "error"),
    [
        (_worker_pod(owner_uid="dram-guard-graph-uid"), _RUNTIME_NS, "belongs to another graph"),
        (_worker_pod(**{"nvidia.com/dynamo-namespace": "bench-dram-guard-r27"}), _RUNTIME_NS, "not this run's own"),
        (_worker_pod(**{GRAPH_LABEL: "dram-guard-r27"}), _RUNTIME_NS, "Expected one worker, found 0"),
        (_worker_pod(), "bench-dram-guard-r27-2b151f46", "not this run's own"),
    ],
)
def test_clear_refuses_a_foreign_dgd_or_worker_and_sends_nothing(monkeypatch, tmp_path, pod, namespace, error):
    core_v1 = Mock()
    core_v1.list_namespaced_pod.return_value = SimpleNamespace(items=[pod])
    run = Mock()
    monkeypatch.setattr(dram_guard.subprocess, "run", run)

    with pytest.raises(RuntimeError, match=error):
        dram_guard._clear_and_invalidate(
            _replay_ctx(tmp_path, core_v1),
            dram_guard.DriverArgs(),
            {"ip": "10.0.0.2"},
            _WORKER_STAMP,
            _producer_for(namespace),
            _R24_HASHES,
            [5000, 5001],
        )
    run.assert_not_called()
    assert not (tmp_path / "clear-result.jsonl").exists()


def _kubectl(outputs):
    """Fake subprocess.run: each call writes its next (returncode, stdout) or raises it."""
    calls = []

    def run(command, stdout, stderr, timeout, check):
        calls.append(command)
        result = outputs.pop(0)
        if isinstance(result, BaseException):
            raise result
        code, text = result
        stdout.write(text)
        return SimpleNamespace(returncode=code)

    return run, calls


_CLEAR_OK = '{"status": "success"}\n{"mode": "clear", "target": 2125561218019640, "reply_count": 1}\n'


@pytest.mark.parametrize(
    ("outputs", "sent", "error"),
    [
        ([(1, "")], 1, RuntimeError),
        ([subprocess.TimeoutExpired("kubectl", 1)], 1, subprocess.TimeoutExpired),
        ([(0, _CLEAR_OK.replace("success", "error"))], 1, RuntimeError),
        ([(0, _CLEAR_OK), (1, "")], 2, RuntimeError),
        ([(0, _CLEAR_OK), subprocess.TimeoutExpired("kubectl", 1)], 2, subprocess.TimeoutExpired),
    ],
)
def test_clear_and_invalidate_are_sent_once_never_retried(monkeypatch, tmp_path, outputs, sent, error):
    run, calls = _kubectl(outputs)
    monkeypatch.setattr(dram_guard.subprocess, "run", run)
    monkeypatch.setattr(dram_guard, "_same", Mock(return_value=_worker_pod()))
    log = Mock()
    monkeypatch.setattr(dram_guard, "_log", log)

    with pytest.raises(error):
        dram_guard._clear_and_invalidate(
            _replay_ctx(tmp_path), dram_guard.DriverArgs(), {"ip": "10.0.0.2"}, _WORKER_STAMP, _producer_for(), [1], [2]
        )
    assert len(calls) == sent
    assert [json.loads(c[-1])["mode"] for c in calls] == ["clear", "invalidate"][:sent]
    log.assert_not_called()


def test_reads_retry_and_keep_each_failed_attempt(monkeypatch, tmp_path):
    run, calls = _kubectl([(1, "partial"), subprocess.TimeoutExpired("kubectl", 1), (0, "feed")])
    monkeypatch.setattr(dram_guard.subprocess, "run", run)
    monkeypatch.setattr(dram_guard, "_same", Mock())
    stamp = {"name": "front", "uid": "front-uid"}

    feed = dram_guard._exec(
        _replay_ctx(tmp_path), stamp, "Frontend", "kvcr-service", dram_guard._READ, {}, "cut.json", retries=3
    )

    assert (feed, len(calls)) == ("feed", 3)
    assert (tmp_path / "cut.json.attempt1").read_text() == "partial"
    assert (tmp_path / "cut.json.attempt2").exists() and (tmp_path / "cut.json.attempt2.stderr").exists()


@pytest.mark.parametrize(
    ("line", "result"),
    [
        ("status=COMPLETED reason=None failures=None message_id=m", "ok"),
        ("status=COMPLETED reason=None failures=None message_id=other", None),
        ("status=FAILED reason=None failures=None message_id=m", "error"),
        ("status=COMPLETED reason=None failures=['protected'] message_id=m", "error"),
        ("status=COMPLETED reason=protected failures=None message_id=m", "error"),
    ],
)
def test_invalidate_result_requires_completed_and_unprotected(line, result):
    log = f"x DEBUG kvcr.hints.dispatcher KV hint result; action_id=a1 action_type=kv.invalidate {line}\n"
    if result == "error":
        with pytest.raises(RuntimeError, match=r"kv\.invalidate"):
            dram_guard._invalidate_result(log, "m")
    else:
        assert (dram_guard._invalidate_result(log, "m") is None) == (result is None)


def _bump(prom, deltas):
    lines = []
    for line in prom.splitlines():
        name, value = line.rsplit(" ", 1)
        metric = name.split("{", 1)[0].removeprefix("vllm:").removesuffix("_total")
        lines.append(f"{name} {float(value) + deltas.get(metric, 0)}")
    return "\n".join(lines) + "\n"


def _replay(monkeypatch, tmp_path, router=None, worker_edit=None, local_deliver_bump=0):
    """Drive run() with _exec, _same, _log, _producer and _hashes mocked, over trimmed r24 consumer-read responses.

    This is a mocked replay of the scoring path, not an end-to-end run: no kubectl, Pod or in-pod script executes.
    """
    frontend = {
        "name": "graph-frontend-0",
        "uid": "frontend-uid",
        "ip": "10.0.0.2",
        "containers": {"main": "c://m", "kvcr-service": "c://k", "guard-kv-producer": "c://g"},
    }
    worker = dict(_WORKER_STAMP)
    monkeypatch.setattr(dram_guard, "_wait_containers", Mock(return_value=frontend))
    monkeypatch.setattr(dram_guard, "wait_for_pod", Mock(side_effect=[worker, frontend]))
    monkeypatch.setattr(dram_guard, "_stamp", lambda pod, _: pod)
    monkeypatch.setattr(dram_guard, "_producer", Mock(return_value=_producer_for()))
    monkeypatch.setattr(dram_guard, "_hashes", Mock(return_value=_R24_HASHES))
    pods = {"worker": _worker_pod(), "Frontend": SimpleNamespace()}
    monkeypatch.setattr(dram_guard, "_same", lambda _ctx, component, _stamp: pods[component])
    scope = {"worker_uid": "worker-uid", "kv_state_endpoint": f"{_RUNTIME_NS}/backend/generate", "rank": 0}
    logs = {
        "main@worker": worker_edit((_REPLAY / "worker.txt").read_text())
        if worker_edit
        else (_REPLAY / "worker.txt").read_text(),
        "main@Frontend": router if router is not None else (_REPLAY / "router.txt").read_text(),
        "kvcr-service@Frontend": (_REPLAY / "guard.txt").read_text(),
        "guard-kv-producer@Frontend": "KVCR Guard producer scope: " + json.dumps(scope) + "\n",
    }
    monkeypatch.setattr(dram_guard, "_log", lambda _ctx, _s, component, container: logs[f"{container}@{component}"])
    warm_after = _bump(
        (_REPLAY / "metrics-after.prom").read_text(), {"kvcr_duration_seconds_count": local_deliver_bump}
    )
    prompt = 4 * 64 + 1
    feed = json.dumps(
        {
            "guard_incarnation": "eacdc8a3335149688d2ac1b9b7b4a176",
            "guard_endpoint": _REPLAY_GUARD,
            "complete_native_ids": _R24_HASHES,
        }
    )
    responses = {
        "native-frames.jsonl": "",
        "seed-result.jsonl": json.dumps({"seed_target": _WORKER_ID, "message_id": "replay-guard-seed"}),
        "clear-result.jsonl": '{"status": "success", "message": "KV cache cleared"}\n'
        + json.dumps({"mode": "clear", "target": _WORKER_ID, "reply_count": 1}),
        "invalidate-result.jsonl": json.dumps({"index": 0, "token_ids": [35], "finish_reason": "length"})
        + "\n"
        + json.dumps({"mode": "invalidate", "target": _WORKER_ID, "reply_count": 1}),
        "warm-before.prom": (_REPLAY / "metrics-before.prom").read_text(),
        "warm-after.prom": warm_after,
        "cold-before.prom": warm_after,
        "cold-after.prom": _bump(warm_after, {"prefix_cache_queries": prompt, "external_prefix_cache_queries": prompt}),
        "warm-response.json": json.dumps({"elapsed_ms": 81.9}),
        "cold-response.json": json.dumps({"elapsed_ms": 60.1}),
    }
    calls = []

    def exec_(ctx, stamp, component, container, script, data, artifact, seconds=120.0, retries=0):
        calls.append(SimpleNamespace(script=script, data=data, artifact=artifact, retries=retries))
        text = feed if artifact.startswith("confirmed-copies-") else responses[artifact]
        (ctx.output_dir / artifact).write_text(text)
        return text

    monkeypatch.setattr(dram_guard, "_exec", exec_)
    ctx = _replay_ctx(tmp_path)
    dram_guard.run(ctx, dram_guard.DriverArgs(warmup_requests=0))
    _assert_nothing_deleted(ctx)
    claims = json.loads((tmp_path / "four-claims.json").read_text())
    return calls, {c["claim"]: c for c in claims}


def test_mocked_replay_scores_four_claims(monkeypatch, tmp_path):
    calls, claims = _replay(monkeypatch, tmp_path)

    assert {name: c["status"] for name, c in claims.items()} == {
        "cache survived": "MISSING",
        "Guard served": "PROVEN",
        "consumer reused": "PROVEN",
        "latency improved": "MISSING",
    }
    survived = claims["cache survived"]
    assert survived["evidence"] == [f"confirmed-copies-{s}.json" for s in ("seed", "before", "cleared", "after")]
    assert "ruling C" in survived["detail"] and "listed every seeded block" in survived["detail"]
    served = claims["Guard served"]["detail"]
    assert (served["op"], served["bytes"]) == ("588221500886495", 29360128)
    assert served["request_id"] == "2ca29d97-8af8-4ab5-993c-443605dc7466-8d227852"
    reused = claims["consumer reused"]["detail"]
    assert reused["warm"] == {
        "prefix_cache_queries": 257,
        "prefix_cache_hits": 0,
        "external_prefix_cache_queries": 257,
        "external_prefix_cache_hits": 256,
    }
    assert (reused["vllm_load_line"], reused["local_deliver_delta"]) == ("present", 0)
    assert claims["Guard served"]["warm_route_overlap_blocks"] == "0"
    for claim in claims.values():
        assert all((tmp_path / path).is_file() for path in claim["evidence"])
    producer = json.loads((tmp_path / "guard-kv-producer.json").read_text())
    assert (producer["container_id"], producer["scope"]["worker_uid"]) == ("c://g", "worker-uid")
    assert "status=COMPLETED" in (tmp_path / "invalidate-status.txt").read_text()

    # Send-once: one clear and one invalidate on the run's own runtime namespace, neither retried.
    dispatches = [c for c in calls if c.script == dram_guard._DISPATCH]
    assert [(c.data["mode"], c.data["endpoint"], c.retries) for c in dispatches] == [
        ("clear", f"{_RUNTIME_NS}.backend.clear_kv_blocks", 0),
        ("invalidate", f"{_RUNTIME_NS}.backend.generate", 0),
    ]
    invalidate = dispatches[1].data["payload"]
    assert invalidate["kv_hint"]["actions"][0]["payload"]["block_hashes"] == _R24_HASHES
    assert not set(invalidate["token_ids"]) & set(range(1000, 5000))  # measured, primer, cold and warmup ranges
    # Retries only on idempotent reads, waits and polls.
    retried = [c for c in calls if c.retries]
    assert {c.script for c in retried} == {dram_guard._READ, dram_guard._METRICS, dram_guard._WAIT_SEED}


def test_mocked_replay_without_a_guard_hint_records_missing(monkeypatch, tmp_path):
    lines = (_REPLAY / "router.txt").read_text().splitlines()
    router = "\n".join(line for line in lines if "Guard cache owner selected" not in line)

    _, claims = _replay(monkeypatch, tmp_path, router=router)

    assert {name: c["status"] for name, c in claims.items()} == dict.fromkeys(
        ("cache survived", "Guard served", "consumer reused", "latency improved"), "MISSING"
    )
    assert "Guard owner selection for the warm read" in claims["Guard served"]["detail"]
    assert claims["consumer reused"]["detail"] == "requires Guard served"


def _drop(marker):
    return lambda text: "\n".join(line for line in text.splitlines() if marker not in line)


_FOREIGN = ":".join(f"{n:072x}" for n in range(1, 5))


def _edit_keys(line, fn):
    if "remote_deliver_keys" not in line:
        return line
    head, keys = line.split("block_keys=")
    rest = keys.split(" ", 1)
    new = ":".join(fn(k) for k in rest[0].split(":"))
    return head + "block_keys=" + new + (" " + rest[1] if len(rest) > 1 else "")


def test_guard_served_stays_proven_with_altered_hash_prefix_and_names_the_join(monkeypatch, tmp_path):
    # Bytes [0:48] are not compared: altering them keeps the claim PROVEN, and the detail names that limit.
    edit = lambda t: "\n".join(_edit_keys(line, lambda k: "f" * 48 + k[48:]) for line in t.splitlines())  # noqa: E731
    _, claims = _replay(monkeypatch, tmp_path, worker_edit=edit)

    assert claims["Guard served"]["status"] == "PROVEN"
    join = claims["Guard served"]["detail"]["join"]
    assert "native hash (key[48:64]) + zero group suffix" in join
    assert "[0:48] not compared" in join
    assert "no seed-time full-key source in KVCR v2" in join


@pytest.mark.parametrize(
    ("edit", "bump", "failed", "reason"),
    [
        (None, 0, None, None),
        (_drop("KVCR load completed"), 0, "consumer reused", "vLLM KVCR load line for the warm request, found 0"),
        # The negative case: a local KVCR-tier hit during the warm read.
        (None, 1, "consumer reused", "rose by 1"),
        (
            # Same delivered op and count, but the load names four other keys.
            lambda t: "\n".join(
                line.split("block_keys=")[0] + "block_keys=" + _FOREIGN if "KVCR load completed" in line else line
                for line in t.splitlines()
            ),
            0,
            "consumer reused",
            "other keys",
        ),
        (
            # The matching load row explicitly reports a failed load.
            lambda t: "\n".join(
                line.replace("result=success", "result=error") if "KVCR load completed" in line else line
                for line in t.splitlines()
            ),
            0,
            "consumer reused",
            "result=error",
        ),
        (
            # Same-count substitution: the Worker delivered four unrelated distinct keys.
            lambda t: "\n".join(
                line.split("block_keys=")[0] + "block_keys=" + _FOREIGN if "remote_deliver_keys" in line else line
                for line in t.splitlines()
            ),
            0,
            "Guard served",
            "not the seeded native hashes",
        ),
        (
            # Native hashes kept, but every delivered key has a nonzero group suffix.
            lambda t: "\n".join(_edit_keys(line, lambda k: k[:64] + "00000001") for line in t.splitlines()),
            0,
            "Guard served",
            "zero group suffix",
        ),
    ],
)
def test_consumer_reused_and_guard_served_need_their_joins(monkeypatch, tmp_path, edit, bump, failed, reason):
    _, claims = _replay(monkeypatch, tmp_path, worker_edit=edit, local_deliver_bump=bump)

    status = {name: c["status"] for name, c in claims.items()}
    if failed is None:
        assert status["Guard served"] == status["consumer reused"] == "PROVEN"
        return
    assert status["Guard served"] == ("MISSING" if failed == "Guard served" else "PROVEN")
    assert status["consumer reused"] == "MISSING"
    assert reason in claims[failed]["detail"]


_LD = 'vllm:kvcr_duration_seconds_count{{scope="local_deliver",worker_id="{}"}} {}'


def _local_scrapes(tmp_path, before, after):
    for edge, series in (("before", before), ("after", after)):
        text = "\n".join(_LD.format(w, v) for w, v in series) + "\nvllm:other_total{} 1\n"
        (tmp_path / f"warm-{edge}.prom").write_text(text)
    return _replay_ctx(tmp_path)


@pytest.mark.parametrize(
    ("before", "after", "reason"),
    [
        ([("a", 4)], [("a", 4)], None),
        ([], [], None),
        ([("a", 4)], [("a", 5)], "rose by 1"),
        # +1 on one series cancelled by -1 on another: a summed delta would be 0.
        ([("a", 4), ("b", 4)], [("a", 5), ("b", 3)], "rose by 1"),
        ([("a", 4), ("b", 3)], [("a", 4), ("b", 2)], "fell"),
        # The reviewer's case: one series rises 4 -> 5 while another (at 1) disappears.
        ([("a", 4), ("b", 1)], [("a", 5)], "rose by 1"),
        ([("a", 4), ("b", 1)], [("a", 4)], "appeared or disappeared"),
        ([("a", 4)], [("a", 4), ("b", 1)], "appeared or disappeared"),
        ([("a", 4), ("a", 5)], [("a", 4)], "duplicate"),
    ],
)
def test_local_deliver_is_checked_per_series(tmp_path, before, after, reason):
    ctx = _local_scrapes(tmp_path, before, after)
    if reason is None:
        assert dram_guard._local_deliver(ctx, "warm") == 0
    else:
        with pytest.raises(ValueError, match=reason):
            dram_guard._local_deliver(ctx, "warm")


class _Clock:
    """A fake monotonic clock; sleeping and slow Kubernetes reads advance it."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _fake_clock(monkeypatch):
    clock = _Clock()
    for module in (dram_guard, base, pods_module):
        monkeypatch.setattr(module, "time", clock)
    return clock


def _timed_ctx(tmp_path, clock, core_v1, deadline):
    ctx = replace(_replay_ctx(tmp_path, core_v1), deadline=deadline)
    ctx.custom_objects_api.get_namespaced_custom_object.return_value = {
        "metadata": {"uid": "graph-uid", "name": "graph", "namespace": "bench", "labels": {RUN_ID_LABEL: "replay"}}
    }
    return ctx


def test_every_kubernetes_read_is_bounded_by_the_time_limit(monkeypatch, tmp_path):
    """The real bound on driver time is the time_limit deadline, not a sum of exec budgets."""
    clock = _fake_clock(monkeypatch)
    seen = []

    def api(result):
        def call(*_args, _request_timeout, **_kwargs):
            seen.append((sum(_request_timeout), 100.0 - clock.now))
            clock.now += sum(_request_timeout)  # worst case: the read takes its whole timeout
            return result

        return Mock(side_effect=call)

    core_v1 = Mock()
    core_v1.list_namespaced_pod = api(SimpleNamespace(items=[]))
    core_v1.read_namespaced_pod_log = api("log")
    ctx = _timed_ctx(tmp_path, clock, core_v1, deadline=100.0)
    stamp = {"name": "graph-worker-0", "uid": "worker-uid", "containers": {}}

    # A log read and a readiness wait that never succeeds each take min(per-call timeout, remaining).
    monkeypatch.setattr(dram_guard, "_same", Mock())
    assert dram_guard._log(ctx, stamp, "worker", "main") == "log"
    assert seen[0][0] == 100.0  # the remaining budget, not the 120 s default
    clock.now = 90.0
    with pytest.raises(TimeoutError):
        dram_guard.wait_for_pod(ctx, "worker")
    assert len(seen) > 1 and all(used <= remaining for used, remaining in seen)
    # Past the deadline no API call is made at all.
    calls = len(seen)
    with pytest.raises(TimeoutError):
        dram_guard._log(ctx, stamp, "worker", "main")
    assert len(seen) == calls


def test_exec_is_bounded_by_the_remaining_time_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(dram_guard, "_same", Mock())
    seen = []

    def run(command, stdout, stderr, timeout, check):
        seen.append(timeout)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(dram_guard.subprocess, "run", run)
    ctx = replace(_replay_ctx(tmp_path), deadline=time.monotonic() + 30)
    dram_guard._exec(ctx, {"name": "p", "uid": "u"}, "worker", "main", "pass", {}, "short.txt")
    assert 0 < seen[0] <= 30  # not the 120 s per-call default
    ctx = replace(ctx, deadline=time.monotonic() + 1)
    with pytest.raises(TimeoutError):
        dram_guard._exec(ctx, {"name": "p", "uid": "u"}, "worker", "main", "pass", {}, "none.txt")
    assert len(seen) == 1


def _slow_real_identity(monkeypatch, tmp_path, deadline=100.0, slow=30.0):
    """A ctx whose every Kubernetes read and exec is slow, with the real _same identity reads and the real _stamp."""
    clock = _fake_clock(monkeypatch)
    seen = []

    def slow_call(result):
        def call(*_args, _request_timeout, **_kwargs):
            used = min(slow, sum(_request_timeout))
            seen.append((sum(_request_timeout), deadline - clock.now))
            clock.now += used
            return result() if callable(result) else result

        return Mock(side_effect=call)

    core_v1 = Mock()
    core_v1.list_namespaced_pod = slow_call(lambda: SimpleNamespace(items=[_worker_pod()]))
    core_v1.read_namespaced_pod_log = slow_call("log")
    ctx = _timed_ctx(tmp_path, clock, core_v1, deadline=deadline)
    graph = ctx.custom_objects_api.get_namespaced_custom_object.return_value
    ctx.custom_objects_api.get_namespaced_custom_object = slow_call(lambda: graph)

    def run(command, stdout, stderr, timeout, check):
        seen.append((timeout, deadline - clock.now))
        clock.now += min(slow, timeout)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(dram_guard.subprocess, "run", run)
    return ctx, clock, seen


def test_real_identity_reads_around_a_log_read_are_bounded_by_the_time_limit(monkeypatch, tmp_path):
    ctx, clock, seen = _slow_real_identity(monkeypatch, tmp_path)

    # The first identity read lists and verifies the Pod (2 calls), then the log, then two more reads: the real _same.
    with pytest.raises(TimeoutError):
        for _ in range(3):
            dram_guard._log(ctx, _WORKER_STAMP, "worker", "main")
    assert len(seen) > 3 and all(used <= remaining for used, remaining in seen)
    assert clock.now <= 100.0
    calls = len(seen)
    with pytest.raises(TimeoutError):
        dram_guard._log(ctx, _WORKER_STAMP, "worker", "main")
    assert len(seen) == calls  # past the deadline no read is made


def test_real_identity_reads_around_an_exec_are_bounded_by_the_time_limit(monkeypatch, tmp_path):
    ctx, clock, seen = _slow_real_identity(monkeypatch, tmp_path)

    with pytest.raises(TimeoutError):
        for i in range(3):
            dram_guard._exec(ctx, _WORKER_STAMP, "worker", "main", "pass", {}, f"slow{i}.txt")
    assert len(seen) > 3 and all(used <= remaining for used, remaining in seen)
    assert clock.now <= 100.0
    calls = len(seen)
    with pytest.raises(TimeoutError):
        dram_guard._exec(ctx, _WORKER_STAMP, "worker", "main", "pass", {}, "late.txt")
    assert len(seen) == calls


def _poll_fixture(monkeypatch, tmp_path, log_text):
    """Drive _clear_and_invalidate to its poll with a Worker log read that always takes its whole timeout."""
    clock = _fake_clock(monkeypatch)
    monkeypatch.setattr(dram_guard, "_INVALIDATE_POLL_SECONDS", 30.0)
    monkeypatch.setattr(dram_guard, "_same", Mock(return_value=_worker_pod()))
    reads = []

    def read(name, namespace, container, _request_timeout):
        reads.append((clock.now, sum(_request_timeout)))
        clock.now += sum(_request_timeout)
        return log_text

    core_v1 = Mock()
    core_v1.read_namespaced_pod_log.side_effect = read
    ctx = _timed_ctx(tmp_path, clock, core_v1, deadline=600.0)
    outputs = [(0, _CLEAR_OK), (0, '{"mode": "invalidate", "target": 2125561218019640, "reply_count": 1}\n')]
    run, _ = _kubectl(outputs)
    monkeypatch.setattr(dram_guard.subprocess, "run", run)
    monkeypatch.setattr(dram_guard, "_cut", Mock(return_value=json.dumps(_FEED)))
    return ctx, clock, reads


def test_invalidate_poll_bounds_each_log_read_by_the_poll_window(monkeypatch, tmp_path):
    ctx, clock, reads = _poll_fixture(monkeypatch, tmp_path, "no result yet\n")
    start = clock.now

    with pytest.raises(RuntimeError, match="never appeared"):
        dram_guard._clear_and_invalidate(
            ctx, dram_guard.DriverArgs(), {"ip": "10.0.0.2"}, _WORKER_STAMP, _producer_for(), [1], [2]
        )

    # Each read would take its whole timeout (up to 120 s); none may run past start + 30 s.
    assert reads and all(at + used <= start + 30.0 for at, used in reads)
    assert (tmp_path / "invalidate-worker.log").read_text() == "no result yet\n"


def test_failed_invalidate_result_still_saves_the_worker_log(monkeypatch, tmp_path):
    line = "KV hint result; action_type=kv.invalidate status=FAILED failures=None message_id=replay-guard-invalidate\n"
    ctx, _, _ = _poll_fixture(monkeypatch, tmp_path, line)

    with pytest.raises(RuntimeError, match=r"kv\.invalidate did not complete"):
        dram_guard._clear_and_invalidate(
            ctx, dram_guard.DriverArgs(), {"ip": "10.0.0.2"}, _WORKER_STAMP, _producer_for(), [1], [2]
        )
    assert (tmp_path / "invalidate-worker.log").read_text() == line


class _FakeClient:
    def __init__(self, instances):
        self.instances = instances
        self.sent = []

    async def wait_for_instances(self):
        return None

    def instance_ids(self):
        return self.instances

    async def direct(self, payload, target):
        self.sent.append((payload, target))

        async def replies():
            yield SimpleNamespace(data=lambda: {"status": "success"})

        return replies()


def _run_dispatch(monkeypatch, instances, mode="clear"):
    """Execute the real in-pod _DISPATCH source against a fake discovery listing."""
    client = _FakeClient(instances)
    endpoint = SimpleNamespace(client=lambda: asyncio.sleep(0, result=client))
    runtime = SimpleNamespace(endpoint=lambda _name: endpoint)
    fake = SimpleNamespace(dynamo_worker=lambda: lambda fn: lambda: fn(runtime))
    monkeypatch.setitem(sys.modules, "dynamo", SimpleNamespace(runtime=fake))
    monkeypatch.setitem(sys.modules, "dynamo.runtime", fake)
    data = {"endpoint": "ns.backend.clear_kv_blocks", "worker_id": 7, "mode": mode, "payload": {}}
    monkeypatch.setattr(sys, "argv", ["-c", "pod-uid", "60", json.dumps(data)])
    monkeypatch.setenv("POD_UID", "pod-uid")
    try:
        exec(dram_guard._EXEC + dram_guard._DISPATCH, {"__name__": "__dispatch__"})
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    return client


def test_dispatch_refuses_when_discovery_lists_another_worker(monkeypatch):
    with pytest.raises(SystemExit, match="singleton Worker"):
        _run_dispatch(monkeypatch, [7, 8])
    with pytest.raises(SystemExit, match="singleton Worker"):
        _run_dispatch(monkeypatch, [8])


def test_dispatch_sends_once_to_the_one_listed_worker(monkeypatch, capsys):
    client = _run_dispatch(monkeypatch, [7])

    assert client.sent == [({}, 7)]
    assert '"reply_count": 1' in capsys.readouterr().out
