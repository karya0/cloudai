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

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from cloudai.util.utils import kubernetes_request_timeout

if TYPE_CHECKING:
    from kubernetes.client import CoreV1Api, CustomObjectsApi


@dataclass(frozen=True)
class DriverContext:
    """Identity, clients and time budget for one owned Dynamo graph."""

    name: str
    uid: str
    namespace: str
    api_version: str
    run_id: str
    core_v1: CoreV1Api
    custom_objects_api: CustomObjectsApi
    output_dir: Path
    deadline: float
    kube_config_path: Path
    kube_context: str
    cancelled: Callable[[], bool] | None = None

    def timeout(self, max_seconds: float = 30.0) -> float:
        """Bound an operation by the remaining monotonic deadline."""
        if self.cancelled is not None and self.cancelled():
            raise InterruptedError("Dynamo experiment driver was cancelled")
        if max_seconds <= 0:
            raise ValueError("Operation timeout must be positive")
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Dynamo experiment driver exceeded time_limit")
        return min(max_seconds, remaining)

    def request_timeout(self, max_seconds: float = 120.0) -> tuple[float, float]:
        """Return the connect and read timeout pair (60/60 s by default) for a Python Kubernetes API call."""
        return kubernetes_request_timeout(self.timeout(max_seconds))
