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

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
from kubernetes import client
from pydantic import ValidationError

from cloudai.core import TestScenarioParser
from cloudai.systems.kubernetes import KubernetesRunner, KubernetesSystem
from cloudai.workloads.ai_dynamo_k8s import AIDynamoK8sCmdArgs, AIDynamoK8sTestDefinition
from cloudai.workloads.ai_dynamo_k8s.drivers import command
from cloudai.workloads.ai_dynamo_k8s.drivers.base import DriverContext
from tests.systems.kubernetes.test_ai_dynamo_k8s import TEMPLATE, UID, approve, created_response


def context(output_dir: Path, seconds: float = 20, cancelled: Callable[[], bool] | None = None) -> DriverContext:
    return DriverContext(
        name="graph",
        uid="uid",
        namespace="namespace",
        api_version="nvidia.com/v1beta1",
        run_id="run",
        core_v1=Mock(),
        custom_objects_api=Mock(),
        output_dir=output_dir,
        deadline=time.monotonic() + seconds,
        kube_config_path=Path("kubeconfig"),
        kube_context="context",
        cancelled=cancelled,
    )


def shell(script: str, grace: float = 0.5) -> command.DriverArgs:
    return command.DriverArgs(command=["/bin/sh", "-c", script], stop_grace_seconds=grace)


def test_exit_0_returns_and_the_command_gets_the_graph(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INHERITED", "yes")
    (tmp_path / "driver").mkdir()
    script = "import json, os; print(json.dumps(dict(os.environ)))"
    args = command.DriverArgs(command=[sys.executable, "-c", script], stop_grace_seconds=5)

    command.run(context(Path("driver")), args)

    env = json.loads((tmp_path / "driver" / "command.log").read_text())
    assert int(env["CLOUDAI_DEADLINE_EPOCH"]) == pytest.approx(time.time() + 15, abs=5)
    expected = {
        "INHERITED": "yes",
        "CLOUDAI_DGD_NAME": "graph",
        "CLOUDAI_DGD_UID": "uid",
        "CLOUDAI_DGD_API_VERSION": "nvidia.com/v1beta1",
        "CLOUDAI_RUN_ID": "run",
        "CLOUDAI_NAMESPACE": "namespace",
        "CLOUDAI_KUBE_CONTEXT": "context",
        "CLOUDAI_KUBECONFIG": str(tmp_path / "kubeconfig"),
        "CLOUDAI_OUTPUT_DIR": str(tmp_path / "driver"),
    }
    assert {key: env.get(key) for key in expected} == expected


@pytest.mark.parametrize(("script", "status"), [("exit 3", "exit status 3"), ("kill -9 $$", "signal 9")])
def test_failed_command_raises_with_its_status_and_log(tmp_path: Path, script: str, status: str) -> None:
    with pytest.raises(RuntimeError, match=f"{status}; see {tmp_path / 'command.log'}"):
        command.run(context(tmp_path), shell(script))


def test_deadline_terms_then_kills_the_whole_group(tmp_path: Path) -> None:
    # The background sleep ignores TERM and the shell only reports it, so both need the KILL.
    script = "trap '' TERM; sleep 60 & echo $!; trap 'echo TERM' TERM; while :; do sleep 0.05; done"
    ctx = context(tmp_path, seconds=2)
    with pytest.raises(TimeoutError):
        command.run(ctx, shell(script))
    assert time.monotonic() < ctx.deadline + 0.5

    pid, *output = (tmp_path / "command.log").read_text().split()
    assert "TERM" in output
    for _ in range(50):  # init reaps the orphan
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    pytest.fail("the background process outlived the driver")


def test_cancel_stops_the_command_even_if_it_then_exits_0(tmp_path: Path) -> None:
    log = tmp_path / "command.log"
    ctx = context(tmp_path, cancelled=lambda: log.exists() and "ready" in log.read_text())
    started = time.monotonic()
    with pytest.raises(InterruptedError):
        command.run(ctx, shell("trap 'echo stopped; exit 0' TERM; echo ready; while :; do sleep 0.05; done", grace=5))
    assert time.monotonic() - started < 5
    assert "stopped" in log.read_text()


@pytest.mark.parametrize(
    ("script", "error", "message"),
    [("sleep 0.1", TimeoutError, "time_limit"), ("sleep 0.1; exit 3", RuntimeError, "exit status 3")],
)
def test_exit_seen_after_the_deadline_is_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str, error: type[Exception], message: str
) -> None:
    class LatePopen(subprocess.Popen):
        """The host is too busy to report the exit before the deadline."""

        def wait(self, timeout: float | None = None) -> int:
            time.sleep(0.8)
            return super().wait(timeout)

    monkeypatch.setattr(subprocess, "Popen", LatePopen)
    with pytest.raises(error, match=message):
        command.run(context(tmp_path, seconds=10.5), shell(script, grace=10))


def test_command_that_survives_kill_does_not_block_the_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class StuckPopen(subprocess.Popen):
        """After KILL, the process seems to stay."""

        def wait(self, timeout: float | None = None) -> int:
            if timeout is None or timeout > 1:
                assert timeout is not None and timeout <= 10
                super().wait(timeout)  # leave no zombie behind
                raise subprocess.TimeoutExpired(self.args, timeout)
            return super().wait(timeout)

    monkeypatch.setattr(subprocess, "Popen", StuckPopen)
    log = tmp_path / "command.log"
    ctx = context(tmp_path, cancelled=lambda: log.exists() and "ready" in log.read_text())
    with pytest.raises(InterruptedError):
        command.run(ctx, shell("trap '' TERM; echo ready; while :; do sleep 0.05; done"))
    assert "still there 10s after KILL" in caplog.text


def test_grace_without_time_to_run_starts_nothing(tmp_path: Path) -> None:
    with pytest.raises(TimeoutError, match="leaves no time to run"):
        command.run(context(tmp_path), shell("exit 0", grace=30))
    assert not (tmp_path / "command.log").exists()


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"command": []},
        {"command": [""]},
        {"command": ["true"], "unknown": 1},
        {"command": ["true"], "stop_grace_seconds": 0},
        {"command": ["true"], "stop_grace_seconds": float("inf")},
    ],
)
def test_config_is_rejected(config: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        command.DriverArgs.model_validate(config)


@pytest.mark.parametrize("marker", ["CLEANUP.txt", "cleanup.txt", "dgd-run.json"])
def test_success_marker_cannot_be_a_file_of_the_run(marker: str) -> None:
    cmd_args = AIDynamoK8sCmdArgs(
        dgd_template=TEMPLATE, dgd_name="my-graph", driver="command", driver_args={"command": ["true"]}
    )
    with pytest.raises(ValidationError, match="conflicts with a CloudAI run artifact"):
        AIDynamoK8sTestDefinition(
            name="n", description="d", test_template_name="AIDynamoK8s", cmd_args=cmd_args, success_marker=marker
        )


# The command signals CloudAI itself, so the signal arrives while the driver waits for the command.
SIGNAL_CLOUDAI = "trap 'echo stopped; exit 0' TERM; kill -TERM $PPID; while :; do sleep 0.05; done"


@pytest.mark.parametrize(
    ("script", "error", "read_errors"),
    [
        ("exit 0", None, []),
        ("exit 0", None, [client.ApiException(status=504)]),
        ("exit 0", None, [ConnectionResetError("reset")]),
        ("exit 0", None, [None, client.ApiException(status=504)]),
        ("exit 3", RuntimeError, []),
        (SIGNAL_CLOUDAI, InterruptedError, []),
    ],
    ids=["success", "504-on-observation", "reset-on-observation", "504-on-identity-read", "failure", "signal"],
)
def test_runner_deletes_the_graph_and_marks_only_success(
    k8s_system: KubernetesSystem,
    tmp_path: Path,
    script: str,
    error: type[Exception] | None,
    read_errors: list[Exception | None],  # of the first reads after the create
) -> None:
    pending_errors = list(read_errors)
    k8s_system.kube_context = "test-context"
    k8s_system.monitor_interval = 60 if error else 0  # a failure must not wait for the next monitor pass
    k8s_system.output_path.mkdir(exist_ok=True)
    approve(k8s_system.output_path, "scenario")
    scenario_file = tmp_path / "scenario.toml"
    scenario_file.write_text(
        f'''name = "scenario"
[[Tests]]
id = "smoke"
name = "smoke"
description = "Host command"
test_template_name = "AIDynamoK8s"
time_limit = "2m"
[Tests.cmd_args]
dgd_template = "{TEMPLATE}"
dgd_name = "my-graph"
driver = "command"
[Tests.cmd_args.driver_args]
command = ["/bin/sh", "-c", "{script}"]
'''
    )
    scenario = TestScenarioParser(scenario_file, k8s_system, {}, {}).parse()
    (tr,) = scenario.test_runs
    assert not tr.is_dse_job  # the command is one value, not a sweep over its words
    runner = KubernetesRunner(mode="run", system=k8s_system, test_scenario=scenario, output_path=tmp_path / "run")
    live: dict[str, Any] = {}
    deleted: list[str] = []
    stopped_before_delete: list[bool] = []

    def create(**kwargs: Any) -> dict:
        live.update(created_response(), status={"conditions": [{"type": "Ready", "status": "False"}]})
        live["metadata"]["labels"] = kwargs["body"]["metadata"]["labels"]
        return dict(live)

    def get(*_: Any, **__: Any) -> dict:
        if not live:
            raise client.ApiException(status=404)
        if pending_errors and (read_error := pending_errors.pop(0)):
            raise read_error
        return dict(live)

    def delete(**kwargs: Any) -> None:
        deleted.append(kwargs["body"].preconditions.uid)
        stopped_before_delete.append("stopped" in (tr.output_path / "driver" / "command.log").read_text())
        live.clear()

    def list_pods(**_: Any) -> client.V1PodList:
        assert not (tr.output_path / "success-marker.txt").exists()  # the removal check comes before the marker
        return client.V1PodList(items=[])

    api = k8s_system.custom_objects_api
    started = time.monotonic()
    old_handler = signal.signal(signal.SIGTERM, lambda *_: runner.shutdown())  # as the CLI does
    try:
        with (
            patch.object(api, "create_namespaced_custom_object", side_effect=create),
            patch.object(api, "get_namespaced_custom_object", side_effect=get),
            patch.object(api, "delete_namespaced_custom_object", side_effect=delete),
            patch.object(k8s_system.core_v1, "list_namespaced_pod", side_effect=list_pods),
            pytest.raises(error, match=r"exit status 3|was cancelled") if error else contextlib.nullcontext(),
        ):
            runner.run()
    finally:
        signal.signal(signal.SIGTERM, old_handler)

    assert time.monotonic() - started < 30
    assert not pending_errors
    assert deleted == [UID]
    assert (tr.output_path / "success-marker.txt").exists() is (error is None)
    # On a signal the graph goes first, then the command.
    assert stopped_before_delete == [False]
    assert ("stopped" in (tr.output_path / "driver" / "command.log").read_text()) is (error is InterruptedError)
