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

import subprocess
import time
from typing import TYPE_CHECKING, Any

from cloudai.systems.kubernetes.kubernetes_job import RUN_ID_LABEL
from cloudai.util.lazy_imports import lazy

if TYPE_CHECKING:
    from kubernetes.client import V1ObjectMeta, V1Pod

    from .base import DriverContext

GRAPH_LABEL = "nvidia.com/dynamo-graph-deployment-name"
COMPONENT_LABEL = "nvidia.com/dynamo-component"
COMPONENT_TYPE_LABEL = "nvidia.com/dynamo-component-type"
PLURAL = "dynamographdeployments"

# Both Dynamo's native Kubernetes and Grove scheduling paths are supported.
_OWNERS = {
    ("apps", "ReplicaSet"): (("v1",), "replicasets"),
    ("apps", "Deployment"): (("v1",), "deployments"),
    ("nvidia.com", "DynamoComponentDeployment"): (("v1alpha1", "v1beta1"), "dynamocomponentdeployments"),
    ("grove.io", "PodClique"): (("v1alpha1", "v1beta1"), "podcliques"),
    ("grove.io", "PodCliqueSet"): (("v1alpha1", "v1beta1"), "podcliquesets"),
}


def object_dict(value: object, description: str) -> dict[str, Any]:
    """Require a JSON object at the Kubernetes custom resource API boundary."""
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected an object for {description}")
    return value


def pod_metadata(pod: V1Pod) -> V1ObjectMeta:
    if pod.metadata is None:
        raise RuntimeError("Pod metadata is missing")
    return pod.metadata


def owned_graph(ctx: DriverContext) -> dict[str, Any]:
    group, version = ctx.api_version.split("/", 1)
    result = ctx.custom_objects_api.get_namespaced_custom_object(
        group, version, ctx.namespace, PLURAL, ctx.name, _request_timeout=ctx.request_timeout()
    )
    obj = object_dict(result, "DGD")
    meta = object_dict(obj.get("metadata"), "DGD metadata")
    if (
        meta["uid"] != ctx.uid
        or meta["name"] != ctx.name
        or meta["namespace"] != ctx.namespace
        or (meta.get("labels") or {}).get(RUN_ID_LABEL) != ctx.run_id
        or meta.get("deletionTimestamp")
    ):
        raise RuntimeError(f"DGD {ctx.name!r} has changed identity or is terminating")
    return obj


def _controller(owners: list[dict[str, Any]]) -> dict[str, Any]:
    controllers = [owner for owner in owners if owner.get("controller") is True]
    if len(controllers) != 1:
        raise RuntimeError("Expected exactly one controller owner")
    return controllers[0]


def _verify_owner(ctx: DriverContext, pod: V1Pod) -> None:
    pod_meta = pod_metadata(pod)
    owners = [
        {
            "controller": owner.controller,
            "apiVersion": owner.api_version,
            "kind": owner.kind,
            "name": owner.name,
            "uid": owner.uid,
        }
        for owner in pod_meta.owner_references or []
    ]
    for _ in range(4):
        owner = _controller(owners)
        kind = owner["kind"]
        group, version = owner["apiVersion"].split("/", 1)
        if kind == "DynamoGraphDeployment":
            if (
                group != "nvidia.com"
                or version not in ("v1alpha1", "v1beta1")
                or owner["name"] != ctx.name
                or owner["uid"] != ctx.uid
            ):
                raise RuntimeError(f"Pod {pod_meta.name!r} belongs to another graph")
            owned_graph(ctx)
            return

        versions, resource = _OWNERS.get((group, kind), ((), ""))
        if version not in versions:
            raise RuntimeError(f"Unsupported owner {kind!r} at {owner['apiVersion']!r}")
        result = ctx.custom_objects_api.get_namespaced_custom_object(
            group, version, ctx.namespace, resource, owner["name"], _request_timeout=ctx.request_timeout()
        )
        obj = object_dict(result, f"{kind} owner")
        meta = object_dict(obj.get("metadata"), f"{kind} owner metadata")
        if meta["uid"] != owner["uid"] or meta["name"] != owner["name"] or meta["namespace"] != ctx.namespace:
            raise RuntimeError(f"Owner {kind}/{owner['name']} changed identity")
        owners = meta.get("ownerReferences") or []
    raise RuntimeError(f"Pod {pod_meta.name!r} has no supported owner chain to DGD {ctx.name!r}")


def _component_pods(ctx: DriverContext, component: str) -> list[V1Pod]:
    selector = f"{GRAPH_LABEL}={ctx.name},{RUN_ID_LABEL}={ctx.run_id}"
    pods = ctx.core_v1.list_namespaced_pod(
        ctx.namespace, label_selector=selector, _request_timeout=ctx.request_timeout()
    ).items
    matches = []
    for pod in pods:
        metadata = pod_metadata(pod)
        labels = metadata.labels or {}
        if (
            labels.get(COMPONENT_LABEL) == component
            and labels.get(GRAPH_LABEL) == ctx.name
            and labels.get(RUN_ID_LABEL) == ctx.run_id
            and metadata.namespace == ctx.namespace
        ):
            matches.append(pod)
    return matches


def list_pods(ctx: DriverContext, component: str) -> list[V1Pod]:
    """List verified pods of one component, including a terminating pod if its owners still exist."""
    pods = _component_pods(ctx, component)
    for pod in pods:
        _verify_owner(ctx, pod)
    return pods


def pod_ready(pod: V1Pod) -> bool:
    status = pod.status
    return (
        not pod_metadata(pod).deletion_timestamp
        and status is not None
        and status.phase == "Running"
        and any(condition.type == "Ready" and condition.status == "True" for condition in status.conditions or [])
    )


def wait_for_pod(ctx: DriverContext, component: str, *, different_uid: str | None = None, ready: bool = True) -> V1Pod:
    while True:
        candidates = []
        for pod in _component_pods(ctx, component):
            meta = pod_metadata(pod)
            if meta.uid != different_uid and not meta.deletion_timestamp:
                candidates.append(pod)
        if len(candidates) > 1:
            raise RuntimeError(f"Expected one live pod for component {component!r}")
        if candidates and (not ready or pod_ready(candidates[0])):
            _verify_owner(ctx, candidates[0])
            return candidates[0]
        time.sleep(ctx.timeout(1))


def require_same_pod(ctx: DriverContext, pod: V1Pod, component: str) -> V1Pod:
    expected = pod_metadata(pod)
    live = [candidate for candidate in list_pods(ctx, component) if not pod_metadata(candidate).deletion_timestamp]
    if (
        not expected.uid
        or len(live) != 1
        or pod_metadata(live[0]).uid != expected.uid
        or pod_metadata(live[0]).name != expected.name
    ):
        raise RuntimeError(f"Component {component!r} no longer has the one expected pod {expected.name!r}")
    return live[0]


def delete_pod(ctx: DriverContext, pod: V1Pod, *, component: str) -> None:
    current = require_same_pod(ctx, pod, component)
    meta = pod_metadata(current)
    if not pod_ready(current):
        raise RuntimeError(f"Refusing to delete a pod that is not Ready: {meta.name}")
    if (meta.labels or {}).get(COMPONENT_TYPE_LABEL) == "frontend":
        raise RuntimeError(f"Refusing to delete a frontend pod: {meta.name}")
    ctx.core_v1.delete_namespaced_pod(
        meta.name,
        ctx.namespace,
        body=lazy.k8s.client.V1DeleteOptions(preconditions=lazy.k8s.client.V1Preconditions(uid=meta.uid)),
        _request_timeout=ctx.request_timeout(),
    )


def wait_for_pod_gone(ctx: DriverContext, pod: V1Pod, *, component: str) -> None:
    expected = pod_metadata(pod)
    if (expected.labels or {}).get(COMPONENT_LABEL) != component or not expected.uid:
        raise RuntimeError(f"Expected a pod identity for component {component!r}")
    # Check the name directly. A terminating pod can lose its labels or owner before it is removed.
    while True:
        try:
            current = ctx.core_v1.read_namespaced_pod(
                expected.name, ctx.namespace, _request_timeout=ctx.request_timeout()
            )
        except lazy.k8s.client.ApiException as error:
            if error.status != 404:
                raise
            return
        if not isinstance(current, lazy.k8s.client.V1Pod):
            raise RuntimeError(f"Unexpected response when checking Pod {expected.name!r}")
        if pod_metadata(current).uid != expected.uid:
            return
        time.sleep(ctx.timeout(1))


def kubectl(ctx: DriverContext, *args: str, max_seconds: float = 30.0) -> str:
    return subprocess.run(
        [
            "kubectl",
            "--kubeconfig",
            str(ctx.kube_config_path),
            "--context",
            ctx.kube_context,
            "--namespace",
            ctx.namespace,
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=ctx.timeout(max_seconds),
    ).stdout
