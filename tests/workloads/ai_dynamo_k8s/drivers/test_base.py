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

import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from cloudai.workloads.ai_dynamo_k8s.drivers import get_driver
from cloudai.workloads.ai_dynamo_k8s.drivers.base import DriverContext
from cloudai.workloads.ai_dynamo_k8s.drivers.pods import pod_ready


def test_deadline_and_cancellation(tmp_path: Path) -> None:
    ctx = DriverContext(
        name="graph",
        uid="uid",
        namespace="namespace",
        api_version="nvidia.com/v1beta1",
        run_id="run",
        core_v1=Mock(),
        custom_objects_api=Mock(),
        output_dir=tmp_path,
        deadline=time.monotonic() + 10,
        kube_config_path=tmp_path / "kubeconfig",
        kube_context="context",
    )
    assert ctx.timeout(2) == 2
    assert ctx.request_timeout(2) == (1, 1)
    assert replace(ctx, deadline=time.monotonic() + 300).request_timeout() == (60, 60)
    assert 0 < ctx.timeout(20) <= 10
    with pytest.raises(TimeoutError):
        replace(ctx, deadline=time.monotonic() - 1).timeout()
    with pytest.raises(InterruptedError):
        replace(ctx, cancelled=lambda: True).timeout()


def test_driver_names_are_allowlisted() -> None:
    with pytest.raises(ValueError, match="Unknown Dynamo driver"):
        get_driver("module:function")


def test_pod_ready_needs_the_ready_condition_not_an_empty_status_list() -> None:
    from kubernetes.client import V1ObjectMeta, V1Pod, V1PodCondition, V1PodStatus

    def pod(conditions: list[V1PodCondition] | None) -> V1Pod:
        status = V1PodStatus(phase="Running", container_statuses=[], conditions=conditions)
        return V1Pod(metadata=V1ObjectMeta(name="p"), status=status)

    assert not pod_ready(pod(None))
    assert not pod_ready(pod([V1PodCondition(type="Ready", status="False")]))
    assert pod_ready(pod([V1PodCondition(type="Ready", status="True")]))
