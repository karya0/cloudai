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
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cloudai.workloads.ai_dynamo_k8s.drivers import dram_guard
from cloudai.workloads.ai_dynamo_k8s.drivers.base import DriverContext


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


def test_seed_ack_requires_live_inventory_and_matching_message():
    store = {"keys": ["block"], "block_hashes": [42], "removed": False}
    ack = {
        "kind": "hint_completed",
        "message_id": "seed",
        "action_id": "a1",
        "action_type": "kv.prefetch",
        "block_hashes": [42],
    }
    dram_guard._seed_ack(_jsonl(store, ack), "seed", [42])
    with pytest.raises(RuntimeError):
        dram_guard._seed_ack(_jsonl(store, {**ack, "message_id": "wrong"}), "seed", [42])
    with pytest.raises(RuntimeError):
        dram_guard._seed_ack(_jsonl(store, ack, {**store, "removed": True}), "seed", [42])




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
    monkeypatch.setattr(dram_guard, "_bootstrap", Mock())
    monkeypatch.setattr(dram_guard, "_same", Mock())
    monkeypatch.setattr(dram_guard, "_exec", Mock())
    monkeypatch.setattr(dram_guard, "_log_to", Mock())
    monkeypatch.setattr(dram_guard, "_hashes", Mock(return_value=[3]))
    monkeypatch.setattr(dram_guard, "_seed", seed or Mock())
    probe = Mock(return_value=1.0)
    monkeypatch.setattr(dram_guard, "_probe", probe)
    return worker, probe, wait


def test_failed_seed_writes_no_result(monkeypatch, tmp_path):
    _patch_run(monkeypatch, seed=Mock(side_effect=RuntimeError("no seed acknowledgement")))
    core_v1 = Mock()
    ctx = _ctx(tmp_path, core_v1)

    with pytest.raises(RuntimeError, match="no seed acknowledgement"):
        dram_guard.run(ctx, dram_guard.DriverArgs(warmup_requests=0))

    core_v1.delete_namespaced_pod.assert_not_called()
    assert not (tmp_path / "dram-guard-result.json").exists()


def test_run_probes_the_seeded_worker_without_deleting_it(monkeypatch, tmp_path):
    worker, probe, wait = _patch_run(monkeypatch)
    core_v1 = Mock()
    ctx = _ctx(tmp_path, core_v1)

    dram_guard.run(ctx, dram_guard.DriverArgs(warmup_requests=0))

    core_v1.delete_namespaced_pod.assert_not_called()
    assert [c.args[3] for c in probe.call_args_list] == [worker, worker]
    assert wait.call_count == 2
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
def test_slot_zero_accepts_grove_index_or_a_single_component_pod(monkeypatch, tmp_path, labels):
    pod = _pod("worker-uid", labels)
    monkeypatch.setattr(dram_guard, "list_pods", Mock(return_value=[pod]))

    dram_guard._require_slot_zero(_ctx(tmp_path), "worker", pod, _SLOT_ZERO)


def test_slot_zero_without_grove_index_rejects_more_than_one_pod(monkeypatch, tmp_path):
    pod = _pod("worker-uid", {"pod-template-hash": "89b464755"})
    monkeypatch.setattr(dram_guard, "list_pods", Mock(return_value=[pod, _pod("other-uid", {})]))

    with pytest.raises(RuntimeError, match="exactly one Pod; found 2"):
        dram_guard._require_slot_zero(_ctx(tmp_path), "worker", pod, _SLOT_ZERO)


@pytest.mark.parametrize(
    ("labels", "owner"),
    [
        ({"grove.io/podclique-pod-index": "1"}, _SLOT_ZERO),
        ({}, _SLOT_ZERO[:-1] + "1"),
    ],
)
def test_slot_zero_rejects_nonzero_index_or_owner_slot(monkeypatch, tmp_path, labels, owner):
    pod = _pod("worker-uid", labels)
    monkeypatch.setattr(dram_guard, "list_pods", Mock(return_value=[pod]))

    with pytest.raises(RuntimeError, match="zero"):
        dram_guard._require_slot_zero(_ctx(tmp_path), "worker", pod, owner)
