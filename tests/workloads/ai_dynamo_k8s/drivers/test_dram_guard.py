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
from typing import cast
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


def _get_object(ctx):
    """The context's mocked get_namespaced_custom_object."""
    return cast(Mock, ctx.custom_objects_api.get_namespaced_custom_object)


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
    # Pair 0 valid: Guard served and consumer reused PROVEN, and every pair passes _pair_valid unless a test says not.
    proven = ("Guard served", "consumer reused")
    claims = [{"claim": n, "status": "PROVEN" if n in proven else "MISSING"} for n in dram_guard._CLAIMS]
    monkeypatch.setattr(dram_guard, "_claims", Mock(side_effect=lambda *_: [dict(c) for c in claims]))
    monkeypatch.setattr(dram_guard, "_pair_valid", Mock())
    probe = Mock(return_value={"ttft_ms": 1.0, "elapsed_ms": 2.0})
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
    cast(Mock, dram_guard._clear_and_invalidate).assert_called_once()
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
    _get_object(ctx).return_value = {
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
# r24 and r35 seeded the same four native hashes.
_R24_HASHES = [8498126366148878364, 320462051779686362, 6673584948444819451, 10944118617442981928]


def _producer_for(namespace=_RUNTIME_NS, worker_id=_WORKER_ID):
    return dram_guard._Producer(
        "tcp://10.0.0.1:23280", "inc", "owner", 1, worker_id, namespace, "tcp://10.0.0.1:23080", "t", "d" * 64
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
    _get_object(ctx).return_value = {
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


# The r5 pair-1 shape (W:344 in reasoner-20261222T103120Z), cut to two hashes.
_NOT_FOUND_7_9 = "status=FAILED reason=None failures={7: 'not_found', 9: 'not_found'} request_id=r message_id=m"


@pytest.mark.parametrize(
    ("line", "result"),
    [
        ("status=COMPLETED reason=None failures=None message_id=m", "ok"),
        ("status=COMPLETED reason=None failures=None message_id=other", None),
        ("status=FAILED reason=None failures=None message_id=m", "error"),
        ("status=COMPLETED reason=None failures=['protected'] message_id=m", "error"),
        ("status=COMPLETED reason=protected failures=None message_id=m", "error"),
        # Pairs >= 1 (sent = {7, 9}): pair 0's invalidate already removed the records, so not_found is clean.
        (_NOT_FOUND_7_9, "later"),
        (_NOT_FOUND_7_9, "error"),  # pair 0 stays strict
        (_NOT_FOUND_7_9.replace("9: ", "8: "), "error-later"),  # a key outside the sent set
        (_NOT_FOUND_7_9.replace("9: 'not_found'", "9: 'protected'"), "error-later"),
        (_NOT_FOUND_7_9.replace("reason=None", "reason=protected"), "error-later"),
        (_NOT_FOUND_7_9.replace("reason=None", "reason=timeout"), "error-later"),
        ("status=FAILED reason=None failures=None message_id=m", "error-later"),
    ],
)
def test_invalidate_result_requires_completed_and_unprotected(line, result):
    log = f"x DEBUG kvcr.hints.dispatcher KV hint result; action_id=a1 action_type=kv.invalidate {line}\n"
    absent_ok = {7, 9} if result in ("later", "error-later") else None
    if str(result).startswith("error"):
        with pytest.raises(RuntimeError, match=r"kv\.invalidate"):
            dram_guard._invalidate_result(log, "m", absent_ok)
    else:
        assert (dram_guard._invalidate_result(log, "m", absent_ok) is None) == (result is None)


# Real rows, copied verbatim: the r35 consumer read (dram-guard component-seed r35 v2, Guard-served and reused under
# stock vLLM) and r2's cloudai cold control (r35 ran none). Sources and sha256 are in the commit message.
_R35 = Path(__file__).parents[3] / "ref_data" / "dram-guard-v2-r35"
_R2_COLD = Path(__file__).parents[3] / "ref_data" / "dram-guard-v2-r2-cold"
_R35_WORKER = 626827228295816
_R35_ROUTE = "3a7c067e-dca8-4a6a-b3b1-6e792223d60a"
_R2_COLD_ROUTE = "5830c578-1918-45aa-a6ab-e318043b2ad3"
# The only edits of the real rows: identities the driver derives from its own run ID and Worker are set to this
# replay's (run "replay"), since r35 ran outside the driver and r2 ran against another Worker.
_AS_REPLAY = {
    "8c8e551c-0a09-4525-a7af-613298ff1285": "replay-warm",  # r35 client X-Request-ID: route row and HTTP header
    "60683d62-8d95-45da-9233-6e6b5d6e5700": "replay-guard-invalidate",  # r35 kv.invalidate message ID
    "ae2c170e9e6a4bc88af94549e87d5981-cold": "replay-cold",  # r2 run ID
    "7916155511777093": str(_R35_WORKER),  # r2's Worker in its cold route row
    'worker_id="1c1fb395442745"': f'worker_id="{_R35_WORKER:x}"',  # r2's Worker in its cold scrapes
}


def _tier(chunk_hits, read_bytes):
    """Tier counters of the warm scrape (r3 twin run, same stock-vLLM image; r35's fixture scrape omits them)."""
    labels = f'engine="0",tier="1:kvcr",worker_id="{_R35_WORKER:x}"'
    if not chunk_hits:
        primary = f'engine="0",tier="0:primary",worker_id="{_R35_WORKER:x}"'
        return f"vllm:kv_offload_tiering_chunk_queries_total{{{primary}}} 4.0\n"
    return (
        f"vllm:kv_offload_tiering_chunk_hits_total{{{labels}}} {chunk_hits}\n"
        f"vllm:kv_offload_tiering_read_bytes_total{{{labels}}} {read_bytes}\n"
    )


def _fixture(path):
    text = path.read_text()
    for real, replay in _AS_REPLAY.items():
        text = text.replace(real, replay)
    return text


def _replay(monkeypatch, tmp_path, edits=None, errors=None):
    """
    Drive run() with _exec, _same, _log, _producer and _hashes mocked, over the real r35 and r2 rows.

    This is a mocked replay of the scoring path, not an end-to-end run: no kubectl, Pod or in-pod script executes.
    edits maps a Worker or Frontend log ("main@worker", "main@Frontend") or an exec artifact to a function of its text.
    """
    frontend = {
        "name": "graph-frontend-0",
        "uid": "frontend-uid",
        "ip": "192.0.2.1",  # r35's Guard endpoint is tcp://192.0.2.1:23380
        "containers": {"main": "c://m", "kvcr-service": "c://k", "guard-kv-producer": "c://g"},
    }
    worker = dict(_WORKER_STAMP)
    monkeypatch.setattr(dram_guard, "_wait_containers", Mock(return_value=frontend))
    monkeypatch.setattr(dram_guard, "wait_for_pod", Mock(side_effect=[worker, frontend]))
    monkeypatch.setattr(dram_guard, "_stamp", lambda pod, _: pod)
    monkeypatch.setattr(dram_guard, "_producer", Mock(return_value=_producer_for(worker_id=_R35_WORKER)))
    monkeypatch.setattr(dram_guard, "_hashes", Mock(return_value=_R24_HASHES))
    pods = {"worker": _worker_pod(), "Frontend": SimpleNamespace()}
    monkeypatch.setattr(dram_guard, "_same", lambda _ctx, component, _stamp: pods[component])
    scope = {"worker_uid": "worker-uid", "kv_state_endpoint": f"{_RUNTIME_NS}/backend/generate", "rank": 0}
    logs = {
        "main@worker": _fixture(_R35 / "worker.txt") + _fixture(_R2_COLD / "consumer.txt"),
        "main@Frontend": _fixture(_R35 / "frontend.txt") + _fixture(_R2_COLD / "router.txt"),
        "kvcr-service@Frontend": _fixture(_R35 / "guard.txt"),
        "guard-kv-producer@Frontend": "KVCR Guard producer scope: " + json.dumps(scope) + "\n",
    }
    feed = json.dumps(json.loads(_fixture(_R35 / "confirmed-feed.json"))["cut"])
    # r35's client saved start and end, not the driver's elapsed_ms (end - start = 87.253 ms).
    warm = {**json.loads(_fixture(_R35 / "consumer-response.json")), "elapsed_ms": 87.253, "ttft_ms": 80.0}
    cold = {**json.loads(_fixture(_R2_COLD / "response.json")), "ttft_ms": 20.0}
    responses = {
        "native-frames.jsonl": "",
        "seed-result.jsonl": json.dumps({"seed_target": _R35_WORKER, "message_id": "replay-guard-seed"}),
        "clear-result.jsonl": '{"status": "success", "message": "KV cache cleared"}\n'
        + json.dumps({"mode": "clear", "target": _R35_WORKER, "reply_count": 1}),
        "invalidate-result.jsonl": json.dumps({"index": 0, "token_ids": [35], "finish_reason": "length"})
        + "\n"
        + json.dumps({"mode": "invalidate", "target": _R35_WORKER, "reply_count": 1}),
        "warm-before.prom": _fixture(_R35 / "metrics-before.prom") + _tier(0, 0),
        "warm-after.prom": _fixture(_R35 / "metrics-after.prom") + _tier("4.0", "2.9360128e+07"),
        "cold-before.prom": _fixture(_R2_COLD / "metrics-before.prom"),
        "cold-after.prom": _fixture(_R2_COLD / "metrics-after.prom"),
        "warm-response.json": json.dumps(warm),
        "cold-response.json": json.dumps(cold),
    }
    for key, edit in (edits or {}).items():
        target = logs if key in logs else responses
        target[key] = edit(target[key])
    monkeypatch.setattr(dram_guard, "_log", lambda _ctx, _s, component, container: logs[f"{container}@{component}"])
    calls = []

    def exec_(ctx, stamp, component, container, script, data, artifact, seconds=120.0, retries=0):
        calls.append(SimpleNamespace(script=script, data=data, artifact=artifact, retries=retries))
        text = feed if artifact.startswith("confirmed-copies-") else responses[artifact]
        (ctx.output_dir / artifact).write_text(text)
        return text

    monkeypatch.setattr(dram_guard, "_exec", exec_)
    ctx = _replay_ctx(tmp_path)
    try:
        dram_guard.run(ctx, dram_guard.DriverArgs(warmup_requests=0))
    except RuntimeError as error:
        if errors is not None:
            errors.append(str(error))
        # A MISSING Guard served or consumer reused claim leaves pair 0 invalid, which fails the run after scoring.
        assert "pair 0 invalid: Guard served" in str(error)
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
    assert (served["op"], served["bytes"]) == ("246928639341171", 29360128)
    assert (served["route_request_id"], served["request_id"]) == (_R35_ROUTE, f"{_R35_ROUTE}-94cf9d0b")
    reused = claims["consumer reused"]["detail"]
    assert reused["warm"] == {
        "prefix_cache_queries": 257,
        "prefix_cache_hits": 0,
        "external_prefix_cache_queries": 257,
        "external_prefix_cache_hits": 256,
    }
    assert reused["prompt_tokens_by_source"] == {"local_compute": 1, "local_cache_hit": 0, "external_kv_transfer": 256}
    assert reused["local_deliver_delta"] == 0
    assert 'result="success",scope="remote_deliver"' in reused["remote_deliver_series"]
    assert reused["http_usage"]["prompt_tokens_details"]["cached_tokens"] == 256
    assert claims["Guard served"]["warm_route_overlap_blocks"] == "0"
    # The real _pair_valid accepts pair 0 from the same scrapes, so the run did not raise.
    result = json.loads((tmp_path / "dram-guard-result.json").read_text())
    assert ([r["valid"] for r in result["requests"]], result["n_failed"]) == ([True, True], 0)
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


def _drop(marker):
    return lambda text: "\n".join(line for line in text.splitlines() if marker not in line)


@pytest.mark.parametrize(
    ("key", "edit"),
    [("main@worker", _drop("remote_hint_admitted")), ("warm-after.prom", _drop('scope="remote_deliver"'))],
)
def test_pairs_1_run_with_a_missing_claim_raises(monkeypatch, tmp_path, key, edit):
    # Real scoring path (no _pair_valid or _claims mocks), pairs=1: the first edit leaves Guard served MISSING, the
    # second leaves consumer reused MISSING. The run must raise, not finish cleanly.
    errors = []
    _, claims = _replay(monkeypatch, tmp_path, {key: edit}, errors)

    assert "MISSING" in {c["status"] for c in claims.values() if c["claim"] in ("Guard served", "consumer reused")}
    assert len(errors) == 1 and "pair 0 invalid: Guard served" in errors[0]
    assert json.loads((tmp_path / "dram-guard-result.json").read_text())["workflow"] == "stopped"


def test_mocked_replay_without_a_guard_hint_records_missing(monkeypatch, tmp_path):
    _, claims = _replay(monkeypatch, tmp_path, {"main@worker": _drop("remote_hint_admitted")})

    assert {name: c["status"] for name, c in claims.items()} == dict.fromkeys(
        ("cache survived", "Guard served", "consumer reused", "latency improved"), "MISSING"
    )
    assert "Worker kv.fetch admission" in claims["Guard served"]["detail"]
    assert claims["consumer reused"]["detail"] == "requires Guard served"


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
    _, claims = _replay(monkeypatch, tmp_path, {"main@worker": edit})

    assert claims["Guard served"]["status"] == "PROVEN"
    join = claims["Guard served"]["detail"]["join"]
    assert "native hash (key[48:64]) + zero group suffix" in join
    assert "[0:48] not compared" in join
    assert "no seed-time full-key source in KVCR v2" in join


def _metric(fragment, value):
    """Set the value of the scrape line that contains fragment (one line in the r35 fixture)."""
    return lambda text: "\n".join(
        line.rsplit(" ", 1)[0] + f" {value}" if fragment in line else line for line in text.splitlines()
    )


def _cold_hint(text):
    """Append the warm hint admission row as if the cold request had been admitted from the Guard."""
    row = next(line for line in text.splitlines() if "remote_hint_admitted" in line)
    return text + row.replace(_R35_ROUTE, _R2_COLD_ROUTE) + "\n"


def _cold_fetch_result(text):
    """Append a kv.fetch result row for the cold request, as if the Worker had rejected the fetch."""
    row = next(line for line in text.splitlines() if "KV hint result;" in line and "kv.fetch" in line)
    return text + row.replace(_R35_ROUTE, _R2_COLD_ROUTE).replace("ACCEPTED", "REJECTED") + "\n"


def _load_row(result="success", keys=None, op="246928639341171"):
    """A KVCR load row for the warm request; keys default to the ones the Guard delivered."""
    delivered = next(line for line in (_R35 / "worker.txt").read_text().splitlines() if "remote_deliver_keys" in line)
    keys = keys or delivered.split("block_keys=")[1].split()[0]
    return (
        f"2026-12-21T22:55:54.940Z DEBUG vllm KVCR load completed request_id={_R35_ROUTE}-94cf9d0b op={op} "
        f"result={result} block_keys={keys}\n"
    )


def _other_worker(fragment, also=""):
    """Change only the worker_id label of the scrape line(s) that contain fragment (and also)."""
    return lambda text: "\n".join(
        line.replace(f'worker_id="{_R35_WORKER:x}"', 'worker_id="deadbeef"')
        if fragment in line and also in line
        else line
        for line in text.splitlines()
    )


@pytest.mark.parametrize(
    ("key", "edit", "failed", "reason"),
    [
        (None, None, None, None),
        ("main@worker", _cold_hint, "Guard served", "cold control reached a remote source"),
        (
            "main@Frontend",
            lambda t: dram_guard._ANSI.sub("", t).replace("request.attempt=0", "request.attempt=1"),
            "Guard served",
            "first attempt",
        ),
        (
            # Same-count substitution: the Worker delivered four unrelated distinct keys.
            "main@worker",
            lambda t: "\n".join(
                line.split("block_keys=")[0] + "block_keys=" + _FOREIGN if "remote_deliver_keys" in line else line
                for line in t.splitlines()
            ),
            "Guard served",
            "not the seeded native hashes",
        ),
        (
            # Native hashes kept, but every delivered key has a nonzero group suffix.
            "main@worker",
            lambda t: "\n".join(_edit_keys(line, lambda k: k[:64] + "00000001") for line in t.splitlines()),
            "Guard served",
            "zero group suffix",
        ),
        # The cold negative needs the cold request's own completion row, then no kv.fetch result row.
        ("main@worker", _drop(_R2_COLD_ROUTE), "Guard served", "no completion row for the cold request"),
        ("main@worker", _cold_fetch_result, "Guard served", "cold control reached a remote source"),
        (
            # Only the cold route has a retried attempt.
            "main@Frontend",
            lambda t: "\n".join(
                dram_guard._ANSI.sub("", line).replace("request.attempt=0", "request.attempt=1")
                if "replay-cold" in line
                else line
                for line in t.splitlines()
            ),
            "Guard served",
            "first attempt",
        ),
        # A KVCR load row that agrees with the Guard's delivery leaves both claims PROVEN.
        ("main@worker", lambda t: t + _load_row(), None, None),
        # Recorded KVCR load evidence for the warm request that contradicts the Guard's delivery.
        ("main@worker", lambda t: t + _load_row(result="error"), "consumer reused", "result=error"),
        ("main@worker", lambda t: t + _load_row(keys=_FOREIGN), "consumer reused", "other keys"),
        ("main@worker", lambda t: t + _load_row(op="1"), "consumer reused", "another operation"),
        # Another Worker's series: only the after-only remote_deliver series, or any one metric family, differs.
        ("warm-after.prom", _other_worker('scope="remote_deliver"'), "consumer reused", "not the verified Worker"),
        (
            "warm-after.prom",
            _other_worker("time_to_first_token_seconds_count"),
            "consumer reused",
            "time_to_first_token",
        ),
        (
            "warm-after.prom",
            _other_worker("prompt_tokens_by_source_total{", 'source="external'),
            "consumer reused",
            "prompt_tokens_by_source",
        ),
        # The Worker's own primary tier hit, or the KVCR tier not serving every block.
        (
            "warm-after.prom",
            lambda t: (
                t
                + 'vllm:kv_offload_tiering_chunk_hits_total{engine="0",tier="0:primary",worker_id="'
                + f'{_R35_WORKER:x}"}} 1.0\n'
            ),
            "consumer reused",
            "primary tier",
        ),
        ("warm-after.prom", _metric("tiering_chunk_hits_total", 3.0), "consumer reused", "KVCR tier did not serve"),
        ("warm-after.prom", _metric("tiering_read_bytes_total", 1.0), "consumer reused", "KVCR tier did not serve"),
        # The negative case: a local KVCR-tier hit during the warm read.
        ("warm-after.prom", _metric('scope="local_deliver"', 2.0), "consumer reused", "rose by 1"),
        ("warm-after.prom", _drop('scope="remote_deliver"'), "consumer reused", "did not rise by one successful"),
        ("warm-after.prom", _metric('source="external_kv_transfer"', 511.0), "consumer reused", "tokens by source"),
        ("warm-after.prom", _metric('finished_reason="stop"', 1.0), "consumer reused", "another request"),
        ("warm-after.prom", _metric("time_to_first_token_seconds_count", 6.0), "consumer reused", "one TTFT"),
        (
            "warm-response.json",
            lambda t: t.replace("replay-warm", "replay-other"),
            "consumer reused",
            "not the routed warm request",
        ),
    ],
)
def test_consumer_reused_and_guard_served_need_their_joins(monkeypatch, tmp_path, key, edit, failed, reason):
    _, claims = _replay(monkeypatch, tmp_path, {key: edit} if key else None)

    status = {name: c["status"] for name, c in claims.items()}
    if failed is None:
        assert status["Guard served"] == status["consumer reused"] == "PROVEN"
        return
    assert status["Guard served"] == ("MISSING" if failed == "Guard served" else "PROVEN")
    assert status["consumer reused"] == "MISSING"
    assert reason in claims[failed]["detail"]


def _primary(model, value):
    # "model" is not part of the Worker's identity, so both series match the check yet differ as label sets.
    labels = f'engine="0",model="m{model}",tier="0:primary",worker_id="{_R35_WORKER:x}"'
    return f"vllm:kv_offload_tiering_chunk_hits_total{{{labels}}} {value}\n"


def test_primary_series_swap_at_same_value_is_still_a_primary_hit(monkeypatch, tmp_path):
    # A primary series disappears while another appears at the same value: a label-less subtraction reads 0.
    edits = {
        "warm-before.prom": lambda t: t + _primary(0, "1.0"),
        "warm-after.prom": lambda t: t + _primary(1, "1.0"),
    }
    _, claims = _replay(monkeypatch, tmp_path, edits)

    assert claims["consumer reused"]["status"] == "MISSING"
    assert "primary tier" in claims["consumer reused"]["detail"]


@pytest.mark.parametrize(
    ("before", "after", "delta"),
    [
        ([], [(0, 2)], 2),  # after-only: a first observation
        ([(0, 1)], [(1, 1)], 1),  # swap: the vanished series is not subtracted from the new one
        ([(0, 1)], [(0, 3)], 2),  # paired by full label set
        ([(0, 1)], [], 0),
    ],
)
def test_tier_delta_pairs_by_full_label_set(tmp_path, before, after, delta):
    for edge, series in (("before", before), ("after", after)):
        (tmp_path / f"warm-{edge}.prom").write_text("".join(_primary(e, f"{v}.0") for e, v in series))
    ctx = _replay_ctx(tmp_path)

    got = dram_guard._tier_delta(ctx, "warm", "kv_offload_tiering_chunk_hits_total", tier="0:primary")
    assert got == delta


def _kvcr_bytes(labels, value):
    return f"vllm:kv_offload_tiering_read_bytes_total{{{labels}}} {value}\n"


def _kvcr_hits(labels, value):
    return f"vllm:kv_offload_tiering_chunk_hits_total{{{labels}}} {value}\n"


def test_reordered_labels_on_unchanged_kvcr_counters_are_not_new_hits(monkeypatch, tmp_path):
    w = f"{_R35_WORKER:x}"
    ordered = f'engine="0",tier="1:kvcr",worker_id="{w}"'
    reordered = f'worker_id="{w}",tier="1:kvcr",engine="0"'
    # The same counters (4 hits, 29360128 bytes) before and after, only the label order differs: zero real hits.
    edits = {
        "warm-before.prom": lambda t: t + _kvcr_hits(ordered, "4.0") + _kvcr_bytes(ordered, "2.9360128e+07"),
        "warm-after.prom": lambda t: t.replace(ordered, reordered),
    }
    _, claims = _replay(monkeypatch, tmp_path, edits)

    assert claims["consumer reused"]["status"] == "MISSING"
    assert "KVCR tier did not serve" in claims["consumer reused"]["detail"]


def test_escaped_quote_label_values_stay_distinct(tmp_path):
    (tmp_path / "warm-before.prom").write_text(_kvcr_hits(r'tier="0:primary",model="a\"old"', "1.0"))
    (tmp_path / "warm-after.prom").write_text(_kvcr_hits(r'tier="0:primary",model="a\"new"', "1.0"))

    got = dram_guard._tier_delta(_replay_ctx(tmp_path), "warm", "kv_offload_tiering_chunk_hits_total", tier="0:primary")
    assert got == 1


def test_empty_label_value_is_the_same_series_as_absent(monkeypatch, tmp_path):
    w = f"{_R35_WORKER:x}"
    ordered = f'engine="0",tier="1:kvcr",worker_id="{w}"'
    # Prometheus treats model="" as absent: the after series is the before series, so no hit was added.
    edits = {
        "warm-before.prom": lambda t: t + _kvcr_hits(ordered, "4.0") + _kvcr_bytes(ordered, "2.9360128e+07"),
        "warm-after.prom": lambda t: t.replace(ordered, ordered + ',model=""'),
    }
    _, claims = _replay(monkeypatch, tmp_path, edits)

    assert claims["consumer reused"]["status"] == "MISSING"
    assert "KVCR tier did not serve" in claims["consumer reused"]["detail"]


def test_kvcr_scope_is_matched_exactly_not_by_substring(tmp_path):
    line = 'vllm:kvcr_duration_seconds_count{result="success",scope="local_deliver",backup_scope="remote_deliver",'
    line += 'worker_id="w",engine="0"} 1\n'
    (tmp_path / "warm-before.prom").write_text("")
    (tmp_path / "warm-after.prom").write_text(line)

    with pytest.raises(ValueError, match="did not rise"):
        dram_guard._remote_deliver(_replay_ctx(tmp_path), "warm", _WHO)


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        (r'vllm:kv_offload_tiering_chunk_hits_total{tier="0:primary",model="a\q"} 1.0', "unknown escape"),
        ('vllm:kv_offload_tiering_chunk_hits_total{tier="0:primary",model="a\u2028b"} 1.0', "control character"),
        ('vllm:kv_offload_tiering_chunk_hits_total{tier="0:primary"} 1.0\x0b', "control character"),
        ('vllm:kv_offload_tiering_chunk_hits_total{tier="0:primary"} 1.0 1700000000000', "unparseable"),
    ],
)
def test_tier_delta_rejects_unknown_escape_control_character_and_timestamp(tmp_path, line, reason):
    (tmp_path / "warm-before.prom").write_text("")
    (tmp_path / "warm-after.prom").write_text(line + "\n")

    with pytest.raises(ValueError, match=reason):
        dram_guard._tier_delta(_replay_ctx(tmp_path), "warm", "kv_offload_tiering_chunk_hits_total", tier="0:primary")


def test_crlf_scrape_still_parses(tmp_path):
    (tmp_path / "warm-before.prom").write_text("")
    (tmp_path / "warm-after.prom").write_text(_kvcr_hits('tier="0:primary"', "2.0").replace("\n", "\r\n"))

    got = dram_guard._tier_delta(_replay_ctx(tmp_path), "warm", "kv_offload_tiering_chunk_hits_total", tier="0:primary")
    assert got == 2


def test_unparseable_vllm_line_fails(tmp_path):
    (tmp_path / "warm-before.prom").write_text("")
    (tmp_path / "warm-after.prom").write_text('vllm:kv_offload_tiering_chunk_hits_total{tier="0:primary" 1.0\n')

    with pytest.raises(ValueError, match="unparseable"):
        dram_guard._tier_delta(_replay_ctx(tmp_path), "warm", "kv_offload_tiering_chunk_hits_total", tier="0:primary")


def test_reordered_label_duplicate_is_rejected(tmp_path):
    (tmp_path / "warm-before.prom").write_text("")
    (tmp_path / "warm-after.prom").write_text(
        _kvcr_hits('engine="0",tier="0:primary"', "1.0") + _kvcr_hits('tier="0:primary",engine="0"', "1.0")
    )
    with pytest.raises(ValueError, match="duplicate"):
        dram_guard._tier_delta(_replay_ctx(tmp_path), "warm", "kv_offload_tiering_chunk_hits_total", tier="0:primary")


@pytest.mark.parametrize(("before", "after"), [("-4.0", "0.0"), ("0.5", "4.5"), ("4.0", "3.0")])
def test_tier_delta_rejects_invalid_counters(tmp_path, before, after):
    (tmp_path / "warm-before.prom").write_text(_kvcr_hits('tier="0:primary"', before))
    (tmp_path / "warm-after.prom").write_text(_kvcr_hits('tier="0:primary"', after))
    with pytest.raises(ValueError, match=r"invalid|fell"):
        dram_guard._tier_delta(_replay_ctx(tmp_path), "warm", "kv_offload_tiering_chunk_hits_total", tier="0:primary")


def test_tier_delta_rejects_duplicate_full_label_series(tmp_path):
    (tmp_path / "warm-before.prom").write_text("")
    (tmp_path / "warm-after.prom").write_text(_primary(0, "1.0") + _primary(0, "2.0"))
    ctx = _replay_ctx(tmp_path)

    with pytest.raises(ValueError, match="duplicate"):
        dram_guard._tier_delta(ctx, "warm", "kv_offload_tiering_chunk_hits_total", tier="0:primary")


_RD = 'vllm:kvcr_duration_seconds_count{{result="{}",scope="remote_deliver",worker_id="w",engine="0"}} {}'
_WHO = {"worker_id": "w", "engine": "0"}


@pytest.mark.parametrize(
    ("before", "after", "reason"),
    [
        ([], [("success", 1)], None),  # r35: absent before counts as 0
        ([("success", 3)], [("success", 4)], None),
        ([], [], "did not rise"),
        ([], [("success", 2)], "did not rise"),
        ([], [("error", 1)], "did not rise"),
        ([], [("success", 1), ("error", 1)], "did not rise"),
        ([("error", 1)], [("success", 1)], "disappeared"),
    ],
)
def test_remote_deliver_rises_by_one_successful_observation(tmp_path, before, after, reason):
    for edge, series in (("before", before), ("after", after)):
        (tmp_path / f"warm-{edge}.prom").write_text("\n".join(_RD.format(r, v) for r, v in series) + "\n")
    ctx = _replay_ctx(tmp_path)
    if reason is None:
        assert 'result="success"' in dram_guard._remote_deliver(ctx, "warm", _WHO)
    else:
        with pytest.raises(ValueError, match=reason):
            dram_guard._remote_deliver(ctx, "warm", _WHO)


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
    _get_object(ctx).return_value = {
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
    graph = _get_object(ctx).return_value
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


def _capture_prompt(monkeypatch, tmp_path, **args):
    _patch_run(monkeypatch)
    dram_guard.run(_ctx(tmp_path), dram_guard.DriverArgs(warmup_requests=0, **args))
    return json.loads((tmp_path / "capture-requests.json").read_text())["request"]["prompt"]


def test_defaults_keep_the_four_block_prompt_and_one_pair(monkeypatch, tmp_path):
    args = dram_guard.DriverArgs()
    assert (args.seed_blocks, args.pairs) == (4, 1)
    assert _capture_prompt(monkeypatch, tmp_path) == list(range(1000, 1257))
    probe = cast(Mock, dram_guard._probe)
    assert [c.args[4] for c in probe.call_args_list] == ["warm", "cold"]
    assert len(probe.call_args_list[1].args[5]) == 257
    result = json.loads((tmp_path / "dram-guard-result.json").read_text())
    assert result["http_elapsed_ms"] == {"warm": 2.0, "cold": 2.0}
    assert [(r["pair"], r["kind"]) for r in result["requests"]] == [(0, "warm"), (0, "cold")]
    # Pair 0 is valid; with one pair the latency claim keeps its r4 form.
    assert (result["n_warm"], result["n_cold"], result["n_failed"]) == (1, 1, 0)
    latency = json.loads((tmp_path / "four-claims.json").read_text())[3]
    assert latency == {"claim": "latency improved", "status": "MISSING"}


def test_seed_blocks_sets_the_prompt_length(monkeypatch, tmp_path):
    assert len(_capture_prompt(monkeypatch, tmp_path, seed_blocks=128)) == 8193


def test_driver_args_forbid_unknown_fields_and_bound_the_prompt():
    with pytest.raises(ValueError, match="extra"):
        dram_guard.DriverArgs(seed_block=8)
    with pytest.raises(ValueError, match="8192"):
        dram_guard.DriverArgs(seed_blocks=128, block_size=128)
    for bad in ({"pairs": 0}, {"pairs": 65}, {"seed_blocks": 0}):
        with pytest.raises(ValueError):
            dram_guard.DriverArgs(**bad)


def test_pairs_reclear_before_each_warm_read_and_stop_on_an_invalid_pair(monkeypatch, tmp_path):
    _patch_run(monkeypatch)
    # Pairs 1 and 2 from the loop, then pair 0 after the claims are scored.
    valid = Mock(side_effect=[None, ValueError("pair 2 warm read was not served by the KVCR tier alone"), None])
    monkeypatch.setattr(dram_guard, "_pair_valid", valid)
    # The stopped pair fails the run, after both artifacts are written.
    with pytest.raises(RuntimeError, match=r"3 of 4 pairs completed; 4 probes failed or invalid; stopped at pair 2: "):
        dram_guard.run(_ctx(tmp_path), dram_guard.DriverArgs(warmup_requests=0, pairs=4))

    assert [c.args[2:] for c in valid.call_args_list] == [(1, 4, 64), (2, 4, 64), (0, 4, 64)]
    clears = cast(Mock, dram_guard._clear_and_invalidate).call_args_list
    assert [c.args[7:] for c in clears] == [(), ("-p1",), ("-p2",)]
    probes = cast(Mock, dram_guard._probe).call_args_list
    assert [c.args[4] for c in probes] == ["warm", "cold", "warm-p1", "cold-p1", "warm-p2", "cold-p2"]
    colds = [c.args[5] for c in probes if c.args[4].startswith("cold")]
    assert [p[0] for p in colds] == [3000, 3001, 3002] and {len(p) for p in colds} == {257}
    result = json.loads((tmp_path / "dram-guard-result.json").read_text())
    assert [r["valid"] for r in result["requests"]] == [True, True, True, True, False, False]
    assert (result["n_warm"], result["n_cold"], result["n_failed"]) == (2, 2, 4)
    assert result["pairs_stopped"].startswith("pair 2: ValueError")
    assert result["workflow"] == "stopped"
    latency = json.loads((tmp_path / "four-claims.json").read_text())[3]
    assert latency["status"] == "MISSING" and latency["detail"]["paired_ttft_diff_ms"]["n"] == 2


def test_latency_stats_on_a_fixed_list():
    values = [float(v) for v in range(1, 11)]
    assert dram_guard._percentile(values, 0.5) == 5.5
    assert dram_guard._percentile(values, 0.9) == pytest.approx(9.1)
    assert dram_guard._percentile([], 0.5) is None
    # n=10: k=2 covers 1 - 2*11/1024 = 0.9785; k=3 covers 0.8906 < 0.95.
    assert dram_guard._median_ci(values) == {
        "low": 2.0,
        "high": 9.0,
        "coverage": pytest.approx(1 - 22 / 1024),
        "method": "order statistic",
    }
    assert dram_guard._median_ci(values[:5]) is None  # [min, max] covers 0.9375
    rows = [
        {"pair": p, "kind": k, "ttft_ms": t, "elapsed_ms": t + 1, "valid": True}
        for p in range(8)
        for k, t in (("warm", 10.0 + p), ("cold", 30.0 + 2 * p))
    ]
    summary = dram_guard._latency(rows, 8)
    assert (summary["n_warm"], summary["n_cold"], summary["n_failed"]) == (8, 8, 0)
    assert summary["warm_ttft_ms"]["p50"] == 13.5
    paired = summary["paired_ttft_diff_ms"]
    assert (paired["n"], paired["median"], paired["ci95"]["low"], paired["ci95"]["high"]) == (8, 23.5, 20.0, 27.0)
    assert dram_guard._latency_claim(summary, [])["status"] == "PROVEN"
    for row in rows[:6]:
        row["valid"] = False
    assert dram_guard._latency_claim(dram_guard._latency(rows, 8), [])["status"] == "MISSING"


def test_stream_script_reassembles_the_non_streaming_body(tmp_path):
    import http.server
    import threading

    chunks = [
        {"id": "cmpl-r", "created": 1, "model": "m", "choices": [{"index": 0, "text": "", "finish_reason": None}]},
        {"id": "cmpl-r", "created": 1, "model": "m", "choices": [{"index": 0, "text": "D", "finish_reason": "length"}]},
        {"id": "cmpl-r", "created": 1, "model": "m", "choices": [], "usage": {"prompt_tokens": 257}},
    ]

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("X-Request-ID", self.headers["X-Request-ID"])
            self.end_headers()
            for chunk in chunks:
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *_):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        data = {"host": "127.0.0.1", "port": server.server_port, "request": {"stream": True}, "request_id": "r-warm"}
        out = subprocess.run(
            [sys.executable, "-c", dram_guard._EXEC + dram_guard._STREAM, "pod-uid", "30", json.dumps(data)],
            env={"POD_UID": "pod-uid"},
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        ).stdout
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    result = json.loads(out)
    assert 0 < result["ttft_ms"] <= result["elapsed_ms"] and result["chunks"] == 3
    body = json.loads(result["body"])
    assert body["id"] == "cmpl-r" and body["usage"] == {"prompt_tokens": 257}
    assert body["choices"] == [{"text": "D", "index": 0, "finish_reason": "length"}]


def _pair_scrapes(tmp_path, pair, edit=None, cold_edit=None):
    """A pair's scrapes (pair 0's stages have no suffix): r35's warm read (with the r3 tier counters) and r2's cold."""
    stage = f"-p{pair}" if pair else ""
    warm_after = _fixture(_R35 / "metrics-after.prom") + _tier("4.0", "2.9360128e+07")
    cold_after = _fixture(_R2_COLD / "metrics-after.prom")
    files = {
        f"warm{stage}-before.prom": _fixture(_R35 / "metrics-before.prom") + _tier(0, 0),
        f"warm{stage}-after.prom": edit(warm_after) if edit else warm_after,
        f"cold{stage}-before.prom": _fixture(_R2_COLD / "metrics-before.prom"),
        f"cold{stage}-after.prom": cold_edit(cold_after) if cold_edit else cold_after,
    }
    for name, text in files.items():
        (tmp_path / name).write_text(text)


def test_pair_valid_scores_a_later_pair_from_its_own_scrapes(tmp_path):
    _pair_scrapes(tmp_path, 1)
    dram_guard._pair_valid(_ctx(tmp_path), _R35_WORKER, 1, 4, 64)


@pytest.mark.parametrize(
    "edit, reason",
    [
        (_metric("external_prefix_cache_hits_total", 300.0), "loaded externally"),
        (_metric("tiering_chunk_hits_total", 3.0), "KVCR tier alone"),
        (_metric('scope="local_deliver"', 2.0), "rose by 1"),
        (_drop('scope="remote_deliver"'), "did not rise by one successful"),
    ],
)
def test_pair_valid_rejects_a_warm_read_the_guard_did_not_serve(tmp_path, edit, reason):
    _pair_scrapes(tmp_path, 2, edit)
    with pytest.raises(ValueError, match=reason):
        dram_guard._pair_valid(_ctx(tmp_path), _R35_WORKER, 2, 4, 64)


@pytest.mark.parametrize(
    ("args", "cold_edit", "reason"),
    [
        ({}, None, None),
        ({}, _metric("vllm:prefix_cache_hits_total{", 9536.0), "pair 1 cold control was not cold"),
        # The expected count is the run's seed_blocks: 5 blocks expected, the warm read loaded 4.
        ({"seed_blocks": 5}, None, "pair 1 warm read was not every seeded block loaded externally"),
    ],
)
def test_an_invalid_pair_counts_as_failed_and_fails_the_run(monkeypatch, tmp_path, args, cold_edit, reason):
    real_pair_valid = dram_guard._pair_valid
    _patch_run(monkeypatch)
    monkeypatch.setattr(dram_guard, "_producer", Mock(return_value=_producer_for(worker_id=_R35_WORKER)))
    monkeypatch.setattr(dram_guard, "_pair_valid", real_pair_valid)
    _pair_scrapes(tmp_path, 0)
    _pair_scrapes(tmp_path, 1, cold_edit=cold_edit)
    driver_args = dram_guard.DriverArgs(warmup_requests=0, pairs=2, **args)

    if reason is None:
        dram_guard.run(_ctx(tmp_path), driver_args)
    else:
        with pytest.raises(RuntimeError, match=f"stopped at pair 1: ValueError: {reason}"):
            dram_guard.run(_ctx(tmp_path), driver_args)
    result = json.loads((tmp_path / "dram-guard-result.json").read_text())
    # seed_blocks=5 also invalidates pair 0, from its own scrapes.
    assert result["n_failed"] == (0 if reason is None else 2 if not args else 4)
    assert (tmp_path / "four-claims.json").exists()
