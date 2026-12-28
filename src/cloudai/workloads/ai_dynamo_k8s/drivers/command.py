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

import contextlib
import logging
import os
import signal
import subprocess
import time
from dataclasses import replace
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, field_validator

if TYPE_CHECKING:
    from .base import DriverContext


class DriverArgs(BaseModel):
    """Run one host command while the graph is up."""

    model_config = ConfigDict(extra="forbid")

    command: list[str] = Field(min_length=1)
    stop_grace_seconds: float = Field(default=30.0, gt=0, allow_inf_nan=False)

    @field_validator("command")
    @classmethod
    def _names_a_program(cls, value: list[str]) -> list[str]:
        if not value[0]:
            raise ValueError("the first item of command must name a program")
        return value


def _stop(process: subprocess.Popen, grace: float) -> None:
    """TERM the command's process group, KILL what is left of it after the grace, and reap the command."""
    end = time.monotonic() + grace
    # Either error means that nothing is left to signal: macOS reports a group of zombies as PermissionError.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        try:
            os.killpg(process.pid, signal.SIGTERM)
            while time.monotonic() < end:
                process.poll()
                os.killpg(process.pid, 0)
                time.sleep(0.1)
        finally:
            os.killpg(process.pid, signal.SIGKILL)
    try:
        process.wait(10)
    except subprocess.TimeoutExpired:  # e.g. stuck in I/O; the graph must still be deleted
        logging.error(f"Command process {process.pid} is still there 10s after KILL")


def run(ctx: DriverContext, args: DriverArgs) -> None:
    limited = replace(ctx, deadline=ctx.deadline - args.stop_grace_seconds)
    remaining = limited.deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(f"stop_grace_seconds={args.stop_grace_seconds} leaves no time to run before time_limit")
    limited.timeout()
    env = {
        **os.environ,
        "CLOUDAI_DGD_NAME": ctx.name,
        "CLOUDAI_DGD_UID": ctx.uid,
        "CLOUDAI_DGD_API_VERSION": ctx.api_version,
        "CLOUDAI_RUN_ID": ctx.run_id,
        "CLOUDAI_NAMESPACE": ctx.namespace,
        "CLOUDAI_KUBE_CONTEXT": ctx.kube_context,
        "CLOUDAI_KUBECONFIG": str(ctx.kube_config_path.absolute()),
        "CLOUDAI_OUTPUT_DIR": str(ctx.output_dir.absolute()),
        "CLOUDAI_DEADLINE_EPOCH": str(int(time.time() + remaining)),
    }
    log_path = ctx.output_dir / "command.log"
    with log_path.open("xb") as log:
        process = subprocess.Popen(
            args.command,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    try:
        while process.poll() is None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(limited.timeout(0.5))
        # An exit 0 seen after the deadline is late; another status is reported below. A cancel deletes the graph
        # first, which can fail the command: report the cancel, not that failure.
        (ctx if process.returncode else limited).timeout()
    except BaseException:
        _stop(process, args.stop_grace_seconds)
        raise
    if process.returncode:
        kind = "signal" if process.returncode < 0 else "exit status"
        raise RuntimeError(f"Command ended with {kind} {abs(process.returncode)}; see {log_path}")
