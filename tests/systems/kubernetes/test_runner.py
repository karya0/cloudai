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

from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
import yaml
from kubernetes import client

from cloudai.core import JobFailureError, TestRun, TestScenario
from cloudai.systems.kubernetes import KubernetesSystem
from cloudai.systems.kubernetes.kubernetes_runner import KubernetesRunner
from cloudai.workloads.ai_dynamo import AIDynamoArgs, AIDynamoCmdArgs, AIDynamoTestDefinition

GRAPH = {
    "apiVersion": "nvidia.com/v1beta1",
    "kind": "DynamoGraphDeployment",
    "metadata": {"name": "graph"},
    "spec": {
        "components": [
            {
                "name": "worker",
                "type": "worker",
                "podTemplate": {"spec": {"containers": [{"name": "main", "image": "worker:1"}]}},
            }
        ]
    },
}
READY = {"conditions": [{"type": "Ready", "status": "True"}]}


@pytest.fixture
def dgd_api(k8s_system: KubernetesSystem) -> Mock:
    created = {"metadata": {"name": "graph", "uid": "uid-1"}}
    api = Mock()
    api.create_namespaced_custom_object.return_value = created
    api.get_namespaced_custom_object.return_value = {**created, "status": READY}
    k8s_system._custom_objects_api = api
    k8s_system.monitor_interval = 0
    return api


def make_runner(system: KubernetesSystem, tmp_path: Path, mode: str = "run", **cmd_args: Any) -> KubernetesRunner:
    test = AIDynamoTestDefinition(
        name="test_dynamo",
        description="Test AI Dynamo workload",
        test_template_name="AIDynamo",
        cmd_args=AIDynamoCmdArgs(docker_image_url="worker:2", dynamo=AIDynamoArgs(), **cmd_args),
    )
    scenario = TestScenario(name="scenario", test_runs=[TestRun("tr", test, 1, [])], job_status_check=False)
    return KubernetesRunner(mode, system, scenario, tmp_path / "results")


@pytest.fixture
def template(tmp_path: Path) -> Path:
    path = tmp_path / "graph.yaml"
    path.write_text(yaml.safe_dump(GRAPH))
    return path


def deleted_uids(dgd_api: Mock) -> list[str]:
    return [c.kwargs["body"].preconditions.uid for c in dgd_api.delete_namespaced_custom_object.call_args_list]


def test_template_graph_is_created_and_deleted_by_uid(
    k8s_system: KubernetesSystem, dgd_api: Mock, tmp_path: Path, template: Path
) -> None:
    runner = make_runner(k8s_system, tmp_path, dgd_template=template)

    with (
        patch.object(KubernetesSystem, "are_vllm_pods_ready", return_value=True),
        patch.object(KubernetesSystem, "_run_genai_perf") as run_benchmark,
        patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", side_effect=RuntimeError),
        patch("subprocess.run") as mock_run,
    ):
        runner.run()

    dgd_api.create_namespaced_custom_object.assert_called_once()
    assert dgd_api.create_namespaced_custom_object.call_args.kwargs["body"]["metadata"]["name"] == "graph"
    run_benchmark.assert_called_once()
    assert deleted_uids(dgd_api) == ["uid-1"]
    mock_run.assert_not_called()


def test_template_dry_run_touches_nothing(
    k8s_system: KubernetesSystem, dgd_api: Mock, tmp_path: Path, template: Path
) -> None:
    with patch("subprocess.run") as mock_run:
        make_runner(k8s_system, tmp_path, mode="dry-run", dgd_template=template).run()

    assert yaml.safe_load((tmp_path / "results/tr/0/deployment.yaml").read_text())["metadata"]["name"] == "graph"
    assert not dgd_api.mock_calls
    mock_run.assert_not_called()


@pytest.mark.parametrize("uses_template", [True, False], ids=["template", "generated"])
def test_dry_run_killed_before_the_first_poll_deletes_nothing(
    k8s_system: KubernetesSystem, dgd_api: Mock, tmp_path: Path, template: Path, uses_template: bool
) -> None:
    cmd_args: dict[str, Any] = {"dgd_template": template} if uses_template else {}
    runner = make_runner(k8s_system, tmp_path, mode="dry-run", **cmd_args)
    monitor_jobs = runner.monitor_jobs

    def killed_then_polled() -> int:
        runner.shutdown()
        return monitor_jobs()

    with (
        patch.object(runner, "monitor_jobs", side_effect=killed_then_polled),
        patch.object(KubernetesSystem, "get_pod_names_for_job", return_value=[]) as looked_up,
        patch("subprocess.run") as mock_run,
    ):
        runner.run()

    looked_up.assert_called_once()  # The kill reached the job.
    assert not dgd_api.mock_calls
    mock_run.assert_not_called()


@pytest.mark.parametrize(
    "error, failed_deletes, deletes", [(OSError, 3, 3), (KeyboardInterrupt, 3, 3), (OSError, 1, 2)]
)
def test_template_graph_is_deleted_when_the_run_fails(
    k8s_system: KubernetesSystem,
    dgd_api: Mock,
    tmp_path: Path,
    template: Path,
    error: type[BaseException],
    failed_deletes: int,
    deletes: int,
) -> None:
    dgd_api.delete_namespaced_custom_object.side_effect = [client.ApiException(status=500)] * failed_deletes + [None]
    runner = make_runner(k8s_system, tmp_path, dgd_template=template)

    with (
        patch.object(KubernetesSystem, "are_vllm_pods_ready", return_value=True),
        patch.object(KubernetesSystem, "_run_genai_perf", side_effect=error("copy failed")),
        patch("time.sleep"),
        pytest.raises(error, match="copy failed"),
    ):
        runner.run()

    assert deleted_uids(dgd_api) == ["uid-1"] * deletes


@pytest.mark.parametrize("other_uses_template", [True, False], ids=["two-templates", "generated-and-template"])
def test_template_test_must_be_alone_in_its_scenario(
    k8s_system: KubernetesSystem, dgd_api: Mock, tmp_path: Path, template: Path, other_uses_template: bool
) -> None:
    dgd_api.create_namespaced_custom_object.side_effect = AssertionError("a graph was created")
    other_args: dict[str, Any] = {"dgd_template": template, "dgd_name": "other"} if other_uses_template else {}
    runner = make_runner(k8s_system, tmp_path, **other_args)
    template_run = make_runner(k8s_system, tmp_path, dgd_template=template).test_scenario.test_runs[0]
    template_run.name = "template"
    runner.test_scenario.test_runs.append(template_run)

    with patch("subprocess.run") as mock_run, pytest.raises(ValueError, match="needs its own scenario"):
        runner.run()

    assert not dgd_api.mock_calls
    mock_run.assert_not_called()


def test_template_name_conflict_fails_the_run(
    k8s_system: KubernetesSystem, dgd_api: Mock, tmp_path: Path, template: Path
) -> None:
    dgd_api.create_namespaced_custom_object.side_effect = client.ApiException(status=409)

    with patch("subprocess.run") as mock_run, pytest.raises(client.ApiException) as exc_info:
        make_runner(k8s_system, tmp_path, dgd_template=template).run()

    assert exc_info.value.status == 409
    assert not deleted_uids(dgd_api)
    mock_run.assert_not_called()


@pytest.mark.parametrize("after_dry_run", [False, True])
def test_generated_graph_is_still_replaced_and_deleted_by_name(
    k8s_system: KubernetesSystem, dgd_api: Mock, tmp_path: Path, after_dry_run: bool
) -> None:
    dgd_api.create_namespaced_custom_object.return_value = {"metadata": {"name": "test-namespace"}}

    with (
        patch.object(KubernetesSystem, "are_vllm_pods_ready", return_value=True),
        patch.object(KubernetesSystem, "_run_genai_perf"),
        patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", side_effect=RuntimeError),
        patch("subprocess.run", return_value=Mock(returncode=0)) as mock_run,
    ):
        if after_dry_run:
            make_runner(k8s_system, tmp_path, mode="dry-run").run()
            mock_run.assert_not_called()
        make_runner(k8s_system, tmp_path).run()

    delete = ["kubectl", "delete", "dgd", "test-namespace", "-n", "test-namespace"]
    assert [c.args[0] for c in mock_run.call_args_list] == [delete, delete]
    assert dgd_api.create_namespaced_custom_object.call_args.kwargs["version"] == "v1alpha1"
    dgd_api.delete_namespaced_custom_object.assert_not_called()


@pytest.mark.parametrize(
    "mode, step, other_jobs, shutdowns",
    [("run", 0, 1, 1), ("run", 0, 0, 0), ("run", 1, 1, 0), ("dry-run", 0, 1, 0)],
    ids=["run", "no-other-job", "sweep", "dry-run"],
)
def test_malformed_aiperf_arguments_are_refused_before_create(
    k8s_system: KubernetesSystem,
    dgd_api: Mock,
    tmp_path: Path,
    mode: str,
    step: int,
    other_jobs: int,
    shutdowns: int,
) -> None:
    runner = make_runner(k8s_system, tmp_path, mode, workloads="aiperf.sh", aiperf={"extra_args": '--name "a b'})
    test_run = runner.test_scenario.test_runs[0]
    test_run.step = step
    runner.jobs = [Mock()] * other_jobs

    with (
        patch.object(runner, "shutdown") as shutdown,
        patch("subprocess.run") as mock_run,
        pytest.raises(ValueError, match="No closing quotation"),
    ):
        runner.submit_test(test_run)

    assert shutdown.call_count == shutdowns
    assert not dgd_api.mock_calls
    mock_run.assert_not_called()


def test_missing_cni_networks_do_not_cancel_a_run_without_jobs(k8s_system: KubernetesSystem, tmp_path: Path) -> None:
    k8s_system.use_host_network = False
    runner = make_runner(k8s_system, tmp_path)

    with (
        patch.object(KubernetesSystem, "get_network_attachment_definitions", return_value=[]),
        pytest.raises(RuntimeError, match="no NetworkAttachmentDefinitions were found"),
    ):
        runner.run()

    runner.finish_output(successful=False)
    assert runner.experiment_output.experiment.status == "failed"


def test_refused_test_does_not_strand_an_earlier_graph(
    k8s_system: KubernetesSystem, dgd_api: Mock, tmp_path: Path
) -> None:
    runner = make_runner(k8s_system, tmp_path)
    refused = make_runner(k8s_system, tmp_path, workloads="genai_perf.sh,aiperf.sh").test_scenario.test_runs[0]
    refused.name = "refused"
    runner.test_scenario.test_runs.append(refused)

    with (
        patch.object(KubernetesSystem, "get_pod_names_for_job", return_value=[]),
        patch("subprocess.run", return_value=Mock(returncode=0)) as mock_run,
        pytest.raises(ValueError, match="more than one benchmark"),
    ):
        runner.run()

    dgd_api.create_namespaced_custom_object.assert_called_once()
    # Any old graph is deleted before create, and the earlier test's own graph after the refusal.
    assert [c.args[0] for c in mock_run.call_args_list] == [
        ["kubectl", "delete", "dgd", name, "-n", "test-namespace"] for name in ("test-namespace", "graph")
    ]


@pytest.mark.parametrize("uses_template", [True, False], ids=["template", "generated"])
def test_aiperf_output_error_fails_the_test_and_deletes_the_graph(
    k8s_system: KubernetesSystem, dgd_api: Mock, tmp_path: Path, template: Path, uses_template: bool
) -> None:
    cmd_args: dict[str, Any] = {"dgd_template": template} if uses_template else {}
    runner = make_runner(k8s_system, tmp_path, workloads="aiperf.sh", **cmd_args)
    runner.test_scenario.job_status_check = True
    k8s_system._core_v1 = Mock()
    # aiperf.log cannot be opened, and a report and a success marker are already there.
    output_path = tmp_path / "results/tr/0"
    (output_path / "aiperf.log").mkdir(parents=True)
    (output_path / "aiperf_report.csv").write_text("Metric,avg\nRequest Count,5\n")
    (output_path / "success-marker.txt").touch()

    with (
        patch.object(KubernetesSystem, "are_vllm_pods_ready", return_value=True),
        patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", return_value="frontend"),
        patch("subprocess.run", return_value=Mock(returncode=0)) as mock_run,
        pytest.raises(JobFailureError, match=r"aiperf failed: .*aiperf\.log"),
    ):
        runner.run()

    dgd_api.create_namespaced_custom_object.assert_called_once()
    assert deleted_uids(dgd_api) == (["uid-1"] if uses_template else [])
    # A generated graph is deleted by name: any old one before create, then its own.
    names = [] if uses_template else ["test-namespace", "graph"]
    assert [c.args[0] for c in mock_run.call_args_list] == [
        ["kubectl", "delete", "dgd", name, "-n", "test-namespace"] for name in names
    ]
