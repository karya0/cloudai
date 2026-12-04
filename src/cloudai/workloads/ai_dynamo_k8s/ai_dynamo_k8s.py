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
import math
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from cloudai.core import File, Installable, JobStatusResult, TestRun
from cloudai.models.workload import CmdArgs, TestDefinition
from cloudai.workloads.ai_dynamo.ai_dynamo import AIPERF_ARTIFACTS_DIR

DNS1123_LABEL = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
AIPERF_JSON = "profile_export_aiperf.json"
AIPERF_CSV = "profile_export_aiperf.csv"
# Flags dynamo_mocker/aiperf.sh sets itself; a user value would duplicate or contradict them.
WRAPPER_FLAGS = frozenset({"model", "url", "artifact-dir", "endpoint-type", "streaming", "no-server-metrics"})
DEFAULT_ENDPOINT = "v1/chat/completions"


def aiperf_export_problem(path: Path) -> str | None:
    """
    Return why an aiperf JSON export is not a complete, error-free run, or None when it is.

    Keys per aiperf 0.13.0 export_models.py (JsonExportData): request_count and error_request_count are
    {"unit", "avg", ...}; error_request_count is omitted when there were no errors (exclude_none).
    aiperf itself exits 0 unless every request failed, so the exit code is not enough.
    """
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        return f"{path} is missing or not valid JSON: {e}"
    if not isinstance(data, dict):
        return f"{path} is not a JSON object"

    def count(name: str) -> float | None:
        """Return the metric's finite numeric avg, else None."""
        metric = data.get(name)
        value = metric.get("avg") if isinstance(metric, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return None
        return float(value)

    requests = count("request_count")
    if requests is None or requests <= 0:
        return f"{path} has no successful requests (request_count={requests})"
    errors = 0.0
    if data.get("error_request_count") is not None:  # omitted by aiperf when there were no errors
        parsed = count("error_request_count")
        if parsed is None:
            return f"{path} has a malformed error_request_count: {data['error_request_count']!r}"
        errors = parsed
    if errors > 0 or data.get("error_summary"):
        return f"{path} reports failed requests (error_request_count={errors}, successful={requests})"
    return None


class AIDynamoK8sAIPerf(BaseModel):
    """aiperf client run by kubectl exec in a sidecar container of the frontend pod."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    cmd: str = Field(default="aiperf profile", description="aiperf launch command inside the container.")
    report_name: str = Field(default="aiperf_report.csv", alias="report-name")
    container: str = Field(default="aiperf", description="Frontend pod container that runs aiperf.")
    timeout: int = Field(default=600, gt=0, description="Seconds before the aiperf exec is abandoned and killed.")
    args: dict[str, Any] = Field(default_factory=dict, description="Flags passed to 'aiperf profile' as --key value.")
    # A copy of dynamo_mocker/aiperf.sh under a distinct name: installs go to install_path/<name>, and
    # ai_dynamo/aiperf.sh and dynamo_mocker/aiperf.sh would otherwise collide there.
    script: File = File(Path(__file__).parent / "aiperf_k8s.sh")

    @field_validator("args")
    @classmethod
    def _args_not_owned_by_wrapper(cls, value: dict[str, Any]) -> dict[str, Any]:
        # A "flag=value" key renders as --flag=value, so only the part before "=" names the flag.
        clash = sorted(k for k in value if k.split("=", 1)[0].lstrip("-").replace("_", "-") in WRAPPER_FLAGS)
        if clash:
            raise ValueError(f"aiperf args {clash} are set by the wrapper itself (aiperf_k8s.sh); remove them")
        return value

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
    endpoint: str = DEFAULT_ENDPOINT
    aiperf: AIDynamoK8sAIPerf = Field(default_factory=AIDynamoK8sAIPerf)

    @field_validator("endpoint")
    @classmethod
    def _endpoint_is_fixed(cls, value: str) -> str:
        if value != DEFAULT_ENDPOINT:
            raise ValueError(
                f"endpoint must be '{DEFAULT_ENDPOINT}': the aiperf wrapper hardcodes --endpoint-type chat, "
                "so any other value would be ignored"
            )
        return value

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
        json_path = artifacts / AIPERF_JSON
        if json_path.exists():  # a directory here is a bad export, not an absent one
            problem = aiperf_export_problem(json_path)
            return JobStatusResult(False, error_message=problem) if problem else JobStatusResult(True)
        # CSV is a fallback only when the JSON export is absent.
        for csv_file in (artifacts / AIPERF_CSV, tr.output_path / self.cmd_args.aiperf.report_name):
            if csv_file.is_file():
                return JobStatusResult(True)
        return JobStatusResult(False, error_message=f"aiperf results not found under {tr.output_path.absolute()}")
