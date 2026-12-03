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
import time
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest
from kubernetes import client

from cloudai.core import TestRun, TestScenario
from cloudai.handlers import _shutdown_live_jobs, execute_experiment
from cloudai.systems.kubernetes import KubernetesRunner, KubernetesSystem
from cloudai.systems.kubernetes.kubernetes_job import KubernetesJob
from cloudai.systems.kubernetes.kubernetes_system import DGD_NAME_LABEL
from cloudai.workloads.ai_dynamo_k8s import AIDynamoK8sCmdArgs, AIDynamoK8sTestDefinition

TEMPLATE = Path("conf/experimental/ai_dynamo_k8s/dgd/vllm_disagg_router.yaml")
UID = "0f1e2d3c-0000-1111-2222-333344445555"


@pytest.fixture
def owned_tr(base_tr: TestRun) -> TestRun:
    base_tr.test = AIDynamoK8sTestDefinition(
        name="dgd",
        description="d",
        test_template_name="AIDynamoK8s",
        cmd_args=AIDynamoK8sCmdArgs(
            dgd_template=TEMPLATE, dgd_name="my-graph", image="img@sha256:abc", model="Org/Model"
        ),
    )
    base_tr.output_path.mkdir(parents=True, exist_ok=True)
    return base_tr


@pytest.fixture
def owned_job(owned_tr: TestRun) -> KubernetesJob:
    return KubernetesJob(
        test_run=owned_tr,
        id="my-graph",
        name="my-graph",
        kind="dynamographdeployment",
        api_version="nvidia.com/v1beta1",
        uid=UID,
    )


@pytest.fixture
def legacy_job(base_tr: TestRun) -> KubernetesJob:
    return KubernetesJob(test_run=base_tr, id="ns", name="ns", kind="dynamographdeployment")


def created_response(name: str = "my-graph") -> dict:
    return {
        "apiVersion": "nvidia.com/v1beta1",
        "kind": "DynamoGraphDeployment",
        "metadata": {"name": name, "namespace": "test-namespace", "uid": UID},
        "spec": {"components": []},
    }


def dgd_spec(name: str = "my-graph", api_version: str = "nvidia.com/v1beta1") -> dict:
    return {"apiVersion": api_version, "kind": "DynamoGraphDeployment", "metadata": {"name": name}, "spec": {}}


class TestCreateOwnedDgd:
    def test_no_delete_before_create(self, k8s_system: KubernetesSystem) -> None:
        api = k8s_system.custom_objects_api
        with (
            patch("subprocess.run") as mock_run,
            patch.object(api, "create_namespaced_custom_object", return_value=created_response()) as mock_create,
            patch.object(api, "get_namespaced_custom_object", return_value={"metadata": {}}) as mock_get,
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
        ):
            created = k8s_system.create_owned_dgd(dgd_spec())

        assert created["metadata"]["uid"] == UID
        mock_run.assert_not_called()
        mock_delete.assert_not_called()
        assert mock_create.call_args.kwargs["version"] == "v1beta1"
        assert mock_get.call_args.kwargs["version"] == "v1beta1"

    @pytest.mark.parametrize("status", [409, 500])
    def test_create_error_deletes_nothing(self, k8s_system: KubernetesSystem, status: int) -> None:
        api = k8s_system.custom_objects_api
        with (
            patch("subprocess.run") as mock_run,
            patch.object(api, "create_namespaced_custom_object", side_effect=client.ApiException(status=status)),
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
        ):
            expected = RuntimeError if status == 409 else client.ApiException
            with pytest.raises(expected):
                k8s_system.create_owned_dgd(dgd_spec())

        mock_run.assert_not_called()
        mock_delete.assert_not_called()

    def test_unobservable_dgd_is_deleted_by_uid(self, k8s_system: KubernetesSystem) -> None:
        api = k8s_system.custom_objects_api
        with (
            patch.object(api, "create_namespaced_custom_object", return_value=created_response()),
            patch.object(api, "get_namespaced_custom_object", side_effect=client.ApiException(status=404)),
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            pytest.raises(TimeoutError),
        ):
            k8s_system.create_owned_dgd(dgd_spec(), timeout=0)

        assert mock_delete.call_args.kwargs["body"].preconditions.uid == UID


def test_legacy_create_still_deletes_first_and_uses_v1alpha1(k8s_system: KubernetesSystem) -> None:
    api = k8s_system.custom_objects_api
    spec = dgd_spec(name="test-namespace", api_version="nvidia.com/v1alpha1")
    with (
        patch("subprocess.run") as mock_run,
        patch.object(api, "create_namespaced_custom_object", return_value=created_response("test-namespace")) as c,
    ):
        mock_run.return_value = Mock(returncode=0)
        k8s_system._create_dynamo_graph_deployment(spec)

    mock_run.assert_called_once_with(
        ["kubectl", "delete", "dgd", "test-namespace", "-n", "test-namespace"], capture_output=True, text=True
    )
    assert c.call_args.kwargs["version"] == "v1alpha1"


class TestDeleteOwnedDgd:
    def test_uses_uid_precondition(self, k8s_system: KubernetesSystem, owned_job: KubernetesJob) -> None:
        with (
            patch("subprocess.run") as mock_run,
            patch.object(k8s_system.custom_objects_api, "delete_namespaced_custom_object") as mock_delete,
        ):
            k8s_system.delete_owned_dgd(owned_job)

        mock_run.assert_not_called()
        kwargs = mock_delete.call_args.kwargs
        assert kwargs["name"] == "my-graph"
        assert kwargs["version"] == "v1beta1"
        assert kwargs["namespace"] == "test-namespace"
        assert kwargs["body"] == client.V1DeleteOptions(preconditions=client.V1Preconditions(uid=UID))

    @pytest.mark.parametrize("status", [404, 409])
    def test_not_found_or_other_uid_is_not_an_error(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, status: int
    ) -> None:
        with patch.object(
            k8s_system.custom_objects_api,
            "delete_namespaced_custom_object",
            side_effect=client.ApiException(status=status),
        ):
            k8s_system.delete_owned_dgd(owned_job)

    def test_without_uid_deletes_nothing(self, k8s_system: KubernetesSystem, owned_job: KubernetesJob) -> None:
        owned_job.uid = None
        with (
            patch("subprocess.run") as mock_run,
            patch.object(k8s_system.custom_objects_api, "delete_namespaced_custom_object") as mock_delete,
        ):
            k8s_system.delete_owned_dgd(owned_job)
        mock_run.assert_not_called()
        mock_delete.assert_not_called()

    def test_kill_uses_uid_delete(self, k8s_system: KubernetesSystem, owned_job: KubernetesJob) -> None:
        with (
            patch.object(k8s_system, "store_logs_for_job"),
            patch.object(k8s_system, "delete_owned_dgd") as mock_owned,
            patch.object(k8s_system, "delete_job") as mock_by_name,
        ):
            k8s_system.kill(owned_job)
        mock_owned.assert_called_once_with(owned_job)
        mock_by_name.assert_not_called()

    def test_kill_legacy_deletes_by_name(self, k8s_system: KubernetesSystem, legacy_job: KubernetesJob) -> None:
        with (
            patch.object(k8s_system, "store_logs_for_job"),
            patch.object(k8s_system, "delete_owned_dgd") as mock_owned,
            patch.object(k8s_system, "delete_job") as mock_by_name,
        ):
            k8s_system.kill(legacy_job)
        mock_owned.assert_not_called()
        mock_by_name.assert_called_once_with("ns", "dynamographdeployment")


class TestGraphScopedPods:
    def test_role_lookup_scoped(self, k8s_system: KubernetesSystem) -> None:
        pod = Mock()
        pod.metadata.labels = {"nvidia.com/dynamo-component-type": "frontend"}
        pod.metadata.name = "my-graph-frontend-abc"
        with patch.object(k8s_system.core_v1, "list_namespaced_pod", return_value=Mock(items=[pod])) as mock_list:
            assert k8s_system._get_dynamo_pod_by_role("frontend", graph_name="my-graph") == "my-graph-frontend-abc"
        mock_list.assert_called_once_with(namespace="test-namespace", label_selector=f"{DGD_NAME_LABEL}=my-graph")

    def test_role_lookup_legacy_unscoped(self, k8s_system: KubernetesSystem) -> None:
        pod = Mock()
        pod.metadata.labels = {"nvidia.com/dynamo-component-type": "frontend"}
        pod.metadata.name = "frontend-abc"
        with patch.object(k8s_system.core_v1, "list_namespaced_pod", return_value=Mock(items=[pod])) as mock_list:
            assert k8s_system._get_dynamo_pod_by_role("frontend") == "frontend-abc"
        mock_list.assert_called_once_with(namespace="test-namespace")

    def test_readiness_scoped_by_label(self, k8s_system: KubernetesSystem, owned_job: KubernetesJob) -> None:
        out = "NAME READY STATUS\nworker-a 1/1 Running\nworker-b 1/1 Running"
        with patch("subprocess.run", return_value=Mock(stdout=out, returncode=0)) as mock_run:
            assert k8s_system.are_vllm_pods_ready(owned_job)
        assert mock_run.call_args.args[0] == [
            "kubectl",
            "get",
            "pods",
            "-n",
            "test-namespace",
            "-l",
            f"{DGD_NAME_LABEL}=my-graph",
        ]

    def test_readiness_legacy_unscoped(self, k8s_system: KubernetesSystem, legacy_job: KubernetesJob) -> None:
        with patch(
            "subprocess.run", return_value=Mock(stdout="NAME READY STATUS\nns-a 1/1 Running", returncode=0)
        ) as r:
            assert k8s_system.are_vllm_pods_ready(legacy_job)
        assert r.call_args.args[0] == ["kubectl", "get", "pods", "-n", "test-namespace"]

    def test_status_uses_job_api_version(self, k8s_system: KubernetesSystem, owned_job: KubernetesJob) -> None:
        with (
            patch.object(k8s_system, "are_vllm_pods_ready", return_value=False),
            patch.object(k8s_system.custom_objects_api, "get_namespaced_custom_object", return_value={}) as mock_get,
        ):
            assert k8s_system._is_dynamo_graph_deployment_running(owned_job)
        assert mock_get.call_args.kwargs["version"] == "v1beta1"
        assert mock_get.call_args.kwargs["name"] == "my-graph"

    def test_genai_perf_uses_owned_args_and_scoped_frontend(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob
    ) -> None:
        with (
            patch.object(k8s_system, "_get_dynamo_pod_by_role", return_value="fe") as mock_role,
            patch.object(k8s_system, "_copy_genai_perf_results"),
            patch("subprocess.run", return_value=Mock(stdout="", stderr="", returncode=0)) as mock_run,
        ):
            k8s_system._run_genai_perf(owned_job)
        mock_role.assert_called_once_with(role="frontend", graph_name="my-graph")
        wrapper = mock_run.call_args_list[-1].args[0]
        assert wrapper[wrapper.index("--model") + 1] == "Org/Model"
        assert wrapper[wrapper.index("--port") + 1] == "8000"


class TestKubeContext:
    def test_call_site_carries_context(self, k8s_system: KubernetesSystem) -> None:
        k8s_system.kube_context = "test-context"
        with patch("subprocess.run", return_value=Mock(returncode=0)) as mock_run:
            k8s_system._delete_dynamo_graph_deployment("x")
        cmd = mock_run.call_args.args[0]
        assert cmd[:5] == [
            "kubectl",
            "--kubeconfig",
            str(k8s_system.kube_config_path.resolve()),
            "--context",
            "test-context",
        ]

    def test_unset_leaves_kubectl_unchanged(self, k8s_system: KubernetesSystem) -> None:
        assert k8s_system.kubectl_cmd("get", "pods") == ["kubectl", "get", "pods"]

    def test_context_pins_kubeconfig_and_context(self, k8s_system: KubernetesSystem) -> None:
        state = k8s_system.model_dump()
        state["kube_context"] = "test-context"
        with patch("kubernetes.config.load_kube_config") as mock_load:
            system = KubernetesSystem(**state)
        mock_load.assert_called_once_with(
            config_file=str(k8s_system.kube_config_path.resolve()), context="test-context"
        )
        assert system.kubectl_cmd("delete", "dgd", "x") == [
            "kubectl",
            "--kubeconfig",
            str(k8s_system.kube_config_path.resolve()),
            "--context",
            "test-context",
            "delete",
            "dgd",
            "x",
        ]


@pytest.fixture
def runner(k8s_system: KubernetesSystem, owned_tr: TestRun, tmp_path: Path) -> KubernetesRunner:
    scenario = TestScenario(name="s", test_runs=[owned_tr])
    return KubernetesRunner(mode="run", system=k8s_system, test_scenario=scenario, output_path=tmp_path / "scenario")


class TestRunner:
    def test_submit_records_uid_and_created_dgd(
        self, runner: KubernetesRunner, k8s_system: KubernetesSystem, owned_tr: TestRun
    ) -> None:
        with patch.object(k8s_system, "create_owned_dgd", return_value=created_response()) as mock_create:
            job = runner._submit_test(owned_tr)
        assert mock_create.call_args.args[0]["metadata"]["name"] == "my-graph"
        assert job.uid == UID
        assert job.name == "my-graph"
        assert job.api_version == "nvidia.com/v1beta1"
        assert json.loads((owned_tr.output_path / "created-dgd.json").read_text()) == created_response()

    def test_completion_deletes_by_uid(self, runner: KubernetesRunner, owned_job: KubernetesJob) -> None:
        system = runner.system
        with (
            patch.object(system, "delete_owned_dgd") as mock_owned,
            patch.object(system, "_delete_dynamo_graph_deployment") as mock_by_name,
        ):
            runner.on_job_completion(owned_job)
        mock_owned.assert_called_once_with(owned_job)
        mock_by_name.assert_not_called()

    def test_dry_run_completion_touches_nothing(self, runner: KubernetesRunner, owned_job: KubernetesJob) -> None:
        runner.mode = "dry-run"
        system = runner.system
        with (
            patch("subprocess.run") as mock_run,
            patch.object(system, "delete_owned_dgd") as mock_owned,
            patch.object(system, "_delete_dynamo_graph_deployment") as mock_by_name,
        ):
            runner.on_job_completion(owned_job)
        mock_run.assert_not_called()
        mock_owned.assert_not_called()
        mock_by_name.assert_not_called()

    def test_time_limit_expiry_shuts_down_and_fails(self, runner: KubernetesRunner, owned_tr: TestRun) -> None:
        owned_tr.time_limit = "1s"
        with patch.object(runner.system, "create_owned_dgd", return_value=created_response()):
            job = runner._submit_test(owned_tr)
        runner.jobs.append(job)
        runner._deadlines[owned_tr] = time.monotonic() - 1

        with (
            patch.object(runner.system, "store_logs_for_job"),
            patch.object(runner.system, "delete_owned_dgd") as mock_owned,
            pytest.raises(TimeoutError, match="exceeded time_limit"),
        ):
            runner.monitor_jobs()
        mock_owned.assert_called_once_with(job)
        assert runner.shutting_down


class TestShutdownLiveJobs:
    def test_shuts_down_live_jobs_in_run_mode(self) -> None:
        runner = MagicMock(mode="run", jobs=[Mock()], shutting_down=False)
        _shutdown_live_jobs(runner)
        runner.shutdown.assert_called_once()

    def test_retries_after_earlier_shutdown(self) -> None:
        runner = MagicMock(mode="run", jobs=[Mock()], shutting_down=True)
        _shutdown_live_jobs(runner)
        runner.shutdown.assert_called_once()

    @pytest.mark.parametrize("mode,jobs", [("dry-run", [Mock()]), ("run", [])])
    def test_skips(self, mode: str, jobs: list) -> None:
        runner = MagicMock(mode=mode, jobs=jobs, shutting_down=False)
        _shutdown_live_jobs(runner)
        runner.shutdown.assert_not_called()

    def test_execute_experiment_reaps_on_exception(self, monkeypatch: pytest.MonkeyPatch) -> None:
        runner = MagicMock()
        reaper = Mock()
        monkeypatch.setattr("cloudai.handlers._ensure_installation", Mock(side_effect=RuntimeError("boom")))
        monkeypatch.setattr("cloudai.handlers.generate_reports", Mock())
        monkeypatch.setattr("cloudai.handlers._shutdown_live_jobs", reaper)
        with pytest.raises(RuntimeError, match="boom"):
            execute_experiment(runner, [])
        reaper.assert_called_once_with(runner.runner)

    def test_shutdown_error_does_not_mask(self) -> None:
        runner = MagicMock(mode="run", jobs=[Mock()], shutting_down=False)
        runner.shutdown.side_effect = RuntimeError("boom")
        _shutdown_live_jobs(runner)
