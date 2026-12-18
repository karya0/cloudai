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
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from kubernetes import client
from pydantic import ValidationError

from cloudai.workloads.ai_dynamo_k8s.drivers import gaas, pods
from cloudai.workloads.ai_dynamo_k8s.drivers.base import DriverContext

ARGS = {
    "producer": "A",
    "consumer": "B",
    "guard_selector": "app=isolated-guard",
    "model": "Qwen/Qwen3-0.6B",
    "prompt": "Describe cache layers.",
}
START = datetime(2026, 12, 18, 11, 0, tzinfo=timezone.utc)
SLOT = "test/graph/0"


def test_promotion_requires_new_event_and_exact_producer_slot() -> None:
    stale = "2026-12-18T10:59:59Z"
    fresh = "2026-12-18T11:00:01Z"
    promotion = "KVCR_EVENT guard_promoted guard=0 pool=pool_0 recovered_blocks=125"
    serving = "KVCR_EVENT guard_data_pool_serving guard=0 slot={} base=0x1234 bytes=2048 regions=1"
    assert gaas._promotion(f"{stale} {promotion}\n{fresh} {serving.format(SLOT)}\n", 0, SLOT, START) is None
    assert gaas._promotion(f"{fresh} {promotion}\n{fresh} {serving.format('other/graph/0')}\n", 0, SLOT, START) is None
    matched = f"{fresh} {promotion}\n{fresh} {serving.format(SLOT)}\n"
    assert gaas._promotion(matched, 0, SLOT, START) == matched
    with pytest.raises(RuntimeError, match="without recovered cache"):
        gaas._promotion(matched.replace("recovered_blocks=125", "recovered_blocks=0"), 0, SLOT, START)


def test_scale_requires_expected_topology_and_sends_fenced_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = Mock()
    ctx = DriverContext(
        name="graph",
        uid="graph-uid",
        namespace="bench",
        api_version="nvidia.com/v1beta1",
        run_id="run-id",
        core_v1=Mock(),
        custom_objects_api=api,
        output_dir=tmp_path,
        deadline=time.monotonic() + 60,
        kube_config_path=tmp_path / "config",
        kube_context="bench",
    )
    args = gaas.DriverArgs.model_validate(ARGS)
    components = [
        {"name": "Frontend", "replicas": 1, "type": "frontend"},
        {"name": "A", "replicas": 1, "type": "worker"},
        {"name": "B", "replicas": 0, "type": "worker"},
    ]
    meta = {
        "name": "graph",
        "namespace": "bench",
        "uid": "graph-uid",
        "resourceVersion": "42",
        "labels": {"cloudai.nvidia.com/run-id": "run-id"},
    }
    api.get_namespaced_custom_object.return_value = {"metadata": meta, "spec": {"components": components}}
    response = {
        "metadata": {**meta, "resourceVersion": "43"},
        "spec": {
            "components": [*components[:2], {**components[2], "replicas": 1}],
        },
    }
    kube = Mock(return_value=json.dumps(response))
    monkeypatch.setattr(gaas, "kubectl", kube)

    components[2]["replicas"] = 1
    with pytest.raises(RuntimeError, match="replicas=0"):
        gaas._set_replicas(ctx, args, tmp_path, "B", (1, 0), 1)
    kube.assert_not_called()
    components[2]["replicas"] = 0
    components.append({"name": "C", "replicas": 1, "type": "worker"})
    with pytest.raises(RuntimeError, match="Unexpected active DGD component 'C'"):
        gaas._set_replicas(ctx, args, tmp_path, "B", (1, 0), 1)
    kube.assert_not_called()
    components.pop()

    gaas._set_replicas(ctx, args, tmp_path, "B", (1, 0), 1)
    call = kube.call_args.args
    patch = json.loads(call[call.index("-p") + 1])
    assert patch == [
        {"op": "test", "path": "/metadata/uid", "value": "graph-uid"},
        {"op": "test", "path": "/metadata/resourceVersion", "value": "42"},
        {"op": "test", "path": "/spec/components/2/name", "value": "B"},
        {"op": "replace", "path": "/spec/components/2/replicas", "value": 1},
    ]
    assert (tmp_path / "scale-B-1.intent.json").is_file()
    assert (tmp_path / "scale-B-1.result.json").is_file()


def test_measurement_rejects_consumer_replaced_during_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = Mock()
    args = gaas.DriverArgs.model_validate({**ARGS, "requests": 1})
    frontend = client.V1Pod(metadata=client.V1ObjectMeta(name="frontend", uid="frontend-uid"))
    consumer = client.V1Pod(metadata=client.V1ObjectMeta(name="consumer", uid="consumer-uid"))
    graph = {
        "spec": {
            "components": [
                {"name": "Frontend", "replicas": 1, "type": "frontend"},
                {"name": "A", "replicas": 0, "type": "worker"},
                {"name": "B", "replicas": 1, "type": "worker"},
            ]
        }
    }
    monkeypatch.setattr(gaas, "owned_graph", Mock(return_value=graph))
    monkeypatch.setattr(gaas, "list_pods", Mock(return_value=[]))
    stable = Mock(side_effect=[consumer, frontend, RuntimeError("Consumer changed")])
    monkeypatch.setattr(gaas, "_require_stable", stable)
    kube = Mock(return_value="{}")
    monkeypatch.setattr(gaas, "kubectl", kube)

    with pytest.raises(RuntimeError, match="Consumer changed"):
        gaas._run_traffic(ctx, args, frontend, consumer, tmp_path, "measure")
    assert "frontend-uid" in kube.call_args.args
    assert stable.call_args.args == (ctx, consumer, args.consumer)
    assert json.loads((tmp_path / "measure-requests.jsonl").read_text())["status"] == "failed"


def test_driver_arguments_reject_same_component() -> None:
    with pytest.raises(ValidationError, match="distinct DGD components"):
        gaas.DriverArgs.model_validate({**ARGS, "consumer": "a"})


@pytest.mark.parametrize("parent_uid", ["clique-uid", "replacement-uid"])
def test_pod_ownership_walks_grove_v1beta1_and_checks_live_uid(parent_uid: str) -> None:
    pod = SimpleNamespace(
        metadata=SimpleNamespace(
            name="worker",
            namespace="bench",
            uid="pod-uid",
            labels={pods.GRAPH_LABEL: "graph", pods.COMPONENT_LABEL: "A", pods.RUN_ID_LABEL: "run-id"},
            owner_references=[
                SimpleNamespace(
                    controller=True,
                    name="clique",
                    kind="PodClique",
                    api_version="grove.io/v1beta1",
                    uid="clique-uid",
                )
            ],
        )
    )
    meta = {"name": "graph", "uid": "graph-uid", "namespace": "bench", "labels": {pods.RUN_ID_LABEL: "run-id"}}
    cluster = Mock()
    cluster.list_namespaced_pod.return_value.items = [pod]
    objects = Mock()
    objects.get_namespaced_custom_object.side_effect = [
        {
            "metadata": {
                "name": "clique",
                "uid": parent_uid,
                "namespace": "bench",
                "ownerReferences": [
                    {
                        "controller": True,
                        "apiVersion": "grove.io/v1beta1",
                        "kind": "PodCliqueSet",
                        "name": "clique-set",
                        "uid": "clique-set-uid",
                    }
                ],
            }
        },
        {
            "metadata": {
                "name": "clique-set",
                "uid": "clique-set-uid",
                "namespace": "bench",
                "ownerReferences": [
                    {
                        "controller": True,
                        "apiVersion": "nvidia.com/v1beta1",
                        "kind": "DynamoGraphDeployment",
                        "name": "graph",
                        "uid": "graph-uid",
                    }
                ],
            }
        },
        {"metadata": meta},
    ]
    ctx = DriverContext(
        name="graph",
        uid="graph-uid",
        namespace="bench",
        api_version="nvidia.com/v1beta1",
        run_id="run-id",
        core_v1=cluster,
        custom_objects_api=objects,
        output_dir=Path("out"),
        deadline=time.monotonic() + 30,
        kube_config_path=Path("kubeconfig"),
        kube_context="bench",
    )
    if parent_uid == "clique-uid":
        assert pods.list_pods(ctx, "A") == [pod]
        assert objects.get_namespaced_custom_object.call_count == 3
    else:
        with pytest.raises(RuntimeError, match="changed identity"):
            pods.list_pods(ctx, "A")
        assert objects.get_namespaced_custom_object.call_count == 1
