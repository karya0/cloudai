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
import os
import re
import stat
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cloudai.core import File, Installable, JobStatusResult, TestRun
from cloudai.models.workload import CmdArgs, TestDefinition
from cloudai.workloads.ai_dynamo.ai_dynamo import AIPERF_ARTIFACTS_DIR

from .drivers import get_driver

DNS1123_LABEL = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
AIPERF_JSON = "profile_export_aiperf.json"
AIPERF_LOG = "aiperf.log"
AIPERF_REFUSED = "aiperf-refused.txt"
# Flags aiperf_k8s.sh sets itself; a user value would duplicate or contradict them.
WRAPPER_FLAGS = frozenset({"model", "url", "artifact-dir", "endpoint-type", "streaming", "no-server-metrics"})
DEFAULT_ENDPOINT = "v1/chat/completions"
OUTPUT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
# Names the run writes into output_path itself (kubernetes_system.py: aiperf.log and <role>_pod.log).
RESERVED_OUTPUT_NAMES = frozenset(
    {AIPERF_ARTIFACTS_DIR, AIPERF_LOG, AIPERF_REFUSED, "decode_pod.log", "prefill_pod.log", "frontend_pod.log"}
)


def output_name_problem(name: str) -> str | None:
    """Return why name cannot be a plain file of its own directly under output_path, or None when it can."""
    if not OUTPUT_NAME.fullmatch(name) or ".." in name:
        return f"'{name}' must match {OUTPUT_NAME.pattern} and contain no '..'"
    if name.casefold() in RESERVED_OUTPUT_NAMES:
        return f"'{name}' is a name the aiperf run writes itself"
    return None


def _lstat(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except OSError:
        return None


def _is_regular_file(path: Path) -> bool:
    """Return whether path is a regular file and not a symlink."""
    st = _lstat(path)
    return st is not None and stat.S_ISREG(st.st_mode)


def _avg(metric: Any) -> float | None:
    """Return a metric's avg when it is a finite, non-bool number, else None."""
    value = metric.get("avg") if isinstance(metric, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)  # OverflowError for an integer beyond the float range
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _read_run(output_path: Path, report_name: str) -> dict | str:
    """Return the parsed export of the run in output_path, or why its files are unusable (lstat, no symlinks)."""
    artifacts = output_path / AIPERF_ARTIFACTS_DIR
    export = artifacts / AIPERF_JSON
    report = output_path / report_name
    st = _lstat(artifacts)
    if st is None or not stat.S_ISDIR(st.st_mode):
        return f"{artifacts} is not a directory"
    if not _is_regular_file(export):
        return f"{export} is not a regular file"
    try:
        data = json.loads(export.read_text())
    except Exception as e:  # incl. RecursionError from deep nesting
        return f"{export} is not valid JSON: {type(e).__name__}"
    if not isinstance(data, dict):
        return f"{export} is not a JSON object"
    if not _is_regular_file(report) or report.lstat().st_size == 0:
        return f"{report} is not a non-empty regular file"
    return data


def aiperf_run_problem(output_path: Path, report_name: str) -> str | None:
    """Total wrapper: never raises; an unexpected exception becomes a problem string."""
    try:
        return _aiperf_run_problem(output_path, report_name)
    except Exception as e:
        return f"export validation error: {type(e).__name__}"


def _aiperf_run_problem(output_path: Path, report_name: str) -> str | None:
    """
    Return why output_path does not hold a complete, error-free aiperf run, or None when it does.

    Shared by the success-marker writer and was_run_successful. Keys per aiperf 0.13.0 export_models.py
    (JsonExportData): request_count and error_request_count are {"unit", "avg", ...}; error_request_count is
    omitted when there were no errors (exclude_none). aiperf exits 0 unless every request failed, so the exit
    code is not enough.
    """
    data = _read_run(output_path, report_name)
    if isinstance(data, str):
        return data
    export = output_path / AIPERF_ARTIFACTS_DIR / AIPERF_JSON
    requests = _avg(data.get("request_count"))
    raw = data.get("request_count")
    raw_avg = raw.get("avg") if isinstance(raw, dict) else None
    if requests is None and isinstance(raw_avg, (int, float)) and not isinstance(raw_avg, bool):
        return f"{export} has a malformed request_count (non-finite or out of range)"
    if requests is None or requests <= 0:
        return f"{export} has no successful requests (request_count={data.get('request_count')!r})"
    if "error_request_count" in data:  # omitted by aiperf when there were no errors
        errors = _avg(data["error_request_count"])
        if errors is None or errors < 0:
            return f"{export} has a malformed error_request_count: {data['error_request_count']!r}"
        if errors != 0:
            return f"{export} reports failed requests (error_request_count={errors}, successful={requests})"
    summary = data.get("error_summary", [])
    if not isinstance(summary, (list, dict)) or summary:
        return f"{export} reports failed requests (error_summary={summary!r})"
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

    @field_validator("report_name")
    @classmethod
    def _report_name_is_plain(cls, value: str) -> str:
        problem = output_name_problem(value)
        if problem:
            raise ValueError(f"aiperf report-name {problem}")
        return value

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
    image: str | None = Field(default=None, description="Image override for every 'main' container.")
    model: str | None = Field(default=None, description="Override for every '--model' argument in the template.")
    replicas: dict[str, int] = Field(default_factory=dict, description="Replicas per component name.")
    router_mode: str | None = Field(default=None, description="DYN_ROUTER_MODE for frontend components.")
    extra_env: dict[str, str] = Field(default_factory=dict, description="Env set on every 'main' container.")
    port: int = Field(default=8000, description="Dynamo frontend HTTP port inside the frontend pod.")
    endpoint: str = DEFAULT_ENDPOINT
    aiperf: AIDynamoK8sAIPerf = Field(default_factory=AIDynamoK8sAIPerf)
    driver: str | None = Field(default=None, description="Bundled Python driver. Omit to run AIPerf.")
    driver_args: dict[str, Any] = Field(default_factory=dict, description="Configuration for the selected driver.")

    @model_validator(mode="after")
    def _validate_driver(self) -> "AIDynamoK8sCmdArgs":
        if self.driver is None:
            if not self.image or not self.model:
                raise ValueError("image and model are required for AIPerf")
            if self.driver_args:
                raise ValueError("driver_args requires a driver")
        else:
            get_driver(self.driver).DriverArgs.model_validate(self.driver_args)
        return self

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
    checked only between monitor polls, the prepare and pkill calls use fixed timeouts, and the installer does not
    use the pinned context. aiperf results are never removed: a run refuses to start over earlier ones.
    Accepted limits of that design: after a timeout, pkill exit 1 means either nothing matched or nothing could
    be signalled; the check for earlier results and the writes after it are not atomic (runner output dirs are
    stamped to the second); in an unwritable output dir a refusal leaves no aiperf-refused.txt, so its ERROR log
    line is the only record; the copy-back kubectl cp has no timeout.
    """

    model_config = ConfigDict(extra="forbid")
    cmd_args: AIDynamoK8sCmdArgs
    success_marker: str = "success-marker.txt"

    @model_validator(mode="after")
    def _driver_args_are_not_swept(self) -> "AIDynamoK8sTestDefinition":
        if self.cmd_args.driver is not None:
            # Drivers validate their own arguments, so a list there is a value and not a set of candidates.
            self.dse_excluded_args = list(dict.fromkeys([*self.dse_excluded_args, "cmd_args.driver_args"]))
        return self

    @model_validator(mode="after")
    def _output_names_are_distinct(self) -> "AIDynamoK8sTestDefinition":
        problem = output_name_problem(self.success_marker)
        if problem:
            raise ValueError(f"success_marker {problem}")
        if self.cmd_args.driver is not None:
            artifacts = {"driver", "driver-pods", "created-dgd.json", "deployment.yaml", "test-run.toml"}
            if self.success_marker.casefold() in artifacts | {"cleanup.txt", "dgd-run.json"}:
                raise ValueError("success_marker conflicts with a CloudAI run artifact")
        elif self.success_marker.casefold() == self.cmd_args.aiperf.report_name.casefold():
            raise ValueError(f"success_marker and aiperf report-name are both '{self.success_marker}'")
        return self

    @property
    def installables(self) -> list[Installable]:
        if self.cmd_args.driver is not None:
            return super().installables
        return [*self.cmd_args.aiperf.installables, *super().installables]

    def was_run_successful(self, tr: TestRun) -> JobStatusResult:
        success_marker = tr.output_path / self.success_marker
        if not _is_regular_file(success_marker):
            return JobStatusResult(False, error_message=f"Success marker file not found: {success_marker.absolute()}")
        if self.cmd_args.driver is not None:
            return JobStatusResult(True)
        refused = tr.output_path / AIPERF_REFUSED
        if os.path.lexists(refused):
            return JobStatusResult(False, error_message=f"aiperf refused to run over earlier results: {refused}")
        problem = aiperf_run_problem(tr.output_path, self.cmd_args.aiperf.report_name)
        return JobStatusResult(False, error_message=problem) if problem else JobStatusResult(True)
