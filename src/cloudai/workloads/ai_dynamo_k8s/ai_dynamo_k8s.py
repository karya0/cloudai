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


import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from cloudai.core import File, Installable, JobStatusResult, TestRun
from cloudai.models.workload import CmdArgs, TestDefinition
from cloudai.workloads.ai_dynamo.ai_dynamo import AIPERF_ARTIFACTS_DIR, AIDynamoTestDefinition

DNS1123_LABEL = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
AIPERF_JSON = "profile_export_aiperf.json"
AIPERF_CSV = "profile_export_aiperf.csv"


class AIDynamoK8sAIPerf(BaseModel):
    """aiperf client run by kubectl exec in a sidecar container of the frontend pod."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    cmd: str = Field(default="aiperf profile", description="aiperf launch command inside the container.")
    report_name: str = Field(default="aiperf_report.csv", alias="report-name")
    container: str = Field(default="aiperf", description="Frontend pod container that runs aiperf.")
    args: dict[str, Any] = Field(default_factory=dict, description="Flags passed to 'aiperf profile' as --key value.")
    script: File = File(Path(__file__).parent.parent / "dynamo_mocker/aiperf.sh")

    @property
    def installables(self) -> list[Installable]:
        return [self.script]


class AIDynamoK8sCmdArgs(CmdArgs):
    """Arguments for a native DynamoGraphDeployment template run on Kubernetes."""

    model_config = ConfigDict(extra="forbid")

    dgd_template: Path = Field(description="Path to a DynamoGraphDeployment YAML template.")
    dgd_name: str = Field(description="metadata.name of the created DynamoGraphDeployment.")
    image: str = Field(description="Image for the 'main' container of every component.")
    model: str = Field(description="Value for every '--model' argument in the template.")
    replicas: dict[str, int] = Field(default_factory=dict, description="Replicas per component name.")
    router_mode: str | None = Field(default=None, description="DYN_ROUTER_MODE for frontend components.")
    extra_env: dict[str, str] = Field(default_factory=dict, description="Env set on every 'main' container.")
    port: int = Field(default=8000, description="Dynamo frontend HTTP port inside the frontend pod.")
    endpoint: str = "v1/chat/completions"
    aiperf: AIDynamoK8sAIPerf = Field(default_factory=AIDynamoK8sAIPerf)

    @field_validator("dgd_name")
    @classmethod
    def validate_dgd_name(cls, v: str) -> str:
        if len(v) > 63 or not DNS1123_LABEL.match(v):
            raise ValueError(f"dgd_name '{v}' must be a lowercase RFC 1123 label of at most 63 characters")
        return v


class AIDynamoK8sTestDefinition(TestDefinition):
    """
    Test definition for a native DynamoGraphDeployment template on Kubernetes.

    Requires 'kube_context' in the system config and iterations = 1. Known limits: the time_limit deadline is
    checked only between monitor polls, the kubectl cp/exec calls use fixed timeouts, and the installer does not
    use the pinned context.
    """

    model_config = ConfigDict(extra="forbid")
    cmd_args: AIDynamoK8sCmdArgs
    success_marker: str = "success-marker.txt"

    @property
    def installables(self) -> list[Installable]:
        return [*self.cmd_args.aiperf.installables, *super().installables]

    def was_run_successful(self, tr: TestRun) -> JobStatusResult:
        success_marker = tr.output_path / self.success_marker
        if not success_marker.exists():
            return JobStatusResult(False, error_message=f"Success marker file not found: {success_marker.absolute()}")
        artifacts = tr.output_path / AIPERF_ARTIFACTS_DIR
        if AIDynamoTestDefinition.parse_aiperf_json(artifacts / AIPERF_JSON) is not None:
            return JobStatusResult(True)
        for csv_file in (artifacts / AIPERF_CSV, tr.output_path / self.cmd_args.aiperf.report_name):
            if csv_file.is_file():
                return JobStatusResult(True)
        return JobStatusResult(False, error_message=f"aiperf results not found under {tr.output_path.absolute()}")
