# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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


import datetime
from dataclasses import dataclass

from cloudai.core import BaseJob

RUN_ID_LABEL = "cloudai.nvidia.com/run-id"


@dataclass
class KubernetesJob(BaseJob):
    """A job class for execution on a Kubernetes system."""

    kind: str
    name: str
    api_version: str = ""
    uid: str | None = None
    run_id: str | None = None  # per-run label value stamped on an owned DGD and its pods
    driver_started: bool = False
    cleanup_verified: bool = False
    start: datetime.datetime | None = None
