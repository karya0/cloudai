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

import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cloudai.systems.kubernetes.kubernetes_job import RUN_ID_LABEL
from cloudai.workloads.ai_dynamo_k8s.drivers import dram_guard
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
    assert (tmp_path / "dram-guard-result.json").exists()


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
