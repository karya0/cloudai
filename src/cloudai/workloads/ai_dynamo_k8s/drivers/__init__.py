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

from importlib import import_module
from types import ModuleType

DRIVERS = {"command", "dram_guard", "gaas"}


def get_driver(name: str) -> ModuleType:
    """Resolve a driver bundled with CloudAI."""
    if name not in DRIVERS:
        raise ValueError(f"Unknown Dynamo driver '{name}'. Choose from {sorted(DRIVERS)}")
    return import_module(f".{name}", __name__)
