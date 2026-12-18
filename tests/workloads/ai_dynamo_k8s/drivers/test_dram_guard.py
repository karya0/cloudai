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


def test_failed_seed_cannot_delete_worker(monkeypatch, tmp_path):
    frontend = {"uid": "frontend", "ip": "192.0.2.1"}
    worker = {"uid": "original", "ip": "192.0.2.2"}
    producer = dram_guard._Producer(
        "tcp://192.0.2.2:23280", "inc", "owner", 1, 2, "dynamo", "tcp://192.0.2.2:23080", "topic", "digest"
    )
    monkeypatch.setattr(dram_guard, "_wait_containers", Mock(return_value=frontend))
    monkeypatch.setattr(dram_guard, "wait_for_pod", Mock(side_effect=[worker, frontend]))
    monkeypatch.setattr(dram_guard, "_stamp", lambda pod, _: pod)
    monkeypatch.setattr(dram_guard, "_producer", Mock(return_value=producer))
    monkeypatch.setattr(dram_guard, "_bootstrap", Mock())
    monkeypatch.setattr(dram_guard, "_same", Mock())
    monkeypatch.setattr(dram_guard, "_exec", Mock())
    monkeypatch.setattr(dram_guard, "_hashes", Mock(return_value=[3]))
    monkeypatch.setattr(dram_guard, "_seed", Mock(side_effect=RuntimeError("no seed acknowledgement")))
    delete = Mock()
    monkeypatch.setattr(dram_guard, "delete_pod", delete)
    ctx = DriverContext(
        name="graph",
        uid="graph-uid",
        namespace="bench",
        api_version="nvidia.com/v1beta1",
        run_id="test",
        core_v1=Mock(),
        custom_objects_api=Mock(),
        output_dir=tmp_path,
        deadline=time.monotonic() + 60,
        kube_config_path=tmp_path / "config",
        kube_context="bench",
    )

    with pytest.raises(RuntimeError, match="no seed acknowledgement"):
        dram_guard.run(ctx, dram_guard.DriverArgs(warmup_requests=0))

    delete.assert_not_called()
    assert not (tmp_path / "dram-guard-result.json").exists()
