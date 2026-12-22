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

import copy
import inspect
import json
import subprocess
from pathlib import Path
from typing import ClassVar, Dict, List
from unittest.mock import MagicMock, Mock, patch

import pytest
import yaml
from kubernetes import client
from pydantic import ValidationError

from cloudai.core import METRIC_ERROR, TestRun
from cloudai.systems.kubernetes import kubernetes_system as kubernetes_system_module
from cloudai.systems.kubernetes.kubernetes_job import KubernetesJob
from cloudai.systems.kubernetes.kubernetes_system import KubernetesSystem
from cloudai.workloads.ai_dynamo import (
    AIDynamoArgs,
    AIDynamoCmdArgs,
    AIDynamoReportGenerationStrategy,
    AIDynamoTestDefinition,
    AIPerf,
)


@pytest.fixture
def k8s_dynamo_job(base_tr: TestRun) -> KubernetesJob:
    return KubernetesJob(test_run=base_tr, id=1, name="k8s-dynamo-job", kind="dynamographdeployment")


def test_initialization(k8s_system):
    """Test that all attributes and Kubernetes API clients are properly initialized."""
    assert k8s_system.name == "test_kubernetes_system"
    assert isinstance(k8s_system.install_path, Path)
    assert isinstance(k8s_system.output_path, Path)
    assert k8s_system.kube_config_path.exists()
    assert k8s_system.default_namespace == "test-namespace"
    assert k8s_system.scheduler == "kubernetes"
    assert k8s_system.global_env_vars == {}
    assert k8s_system.monitor_interval == 1

    assert isinstance(k8s_system.core_v1, client.CoreV1Api)
    assert isinstance(k8s_system.batch_v1, client.BatchV1Api)
    assert isinstance(k8s_system.custom_objects_api, client.CustomObjectsApi)


@pytest.mark.parametrize(
    "pod_output,expected_result",
    [
        # Test case 1: No vLLM pods
        ("NAME  READY  STATUS\npod1  1/1    Running", False),
        # Test case 2: vLLM pod running and ready
        ("NAME                READY   STATUS\nvllm-v1-agg-pod  1/1     Running", True),
        # Test case 3: vLLM pod not ready
        ("NAME                READY   STATUS\nvllm-v1-agg-pod  0/1     Running", False),
        # Test case 4: vLLM pod terminating
        ("NAME                READY   STATUS\nvllm-v1-agg-pod  1/1     Terminating", False),
        # Test case 5: Multiple pods, vLLM pod ready
        (
            "NAME                READY   STATUS\n"
            "pod1                1/1     Running\n"
            "vllm-v1-agg-pod    1/1     Running",
            True,
        ),
        # Test case 6: Multiple vLLM pods, all must be ready
        (
            "NAME                READY   STATUS\n"
            "vllm-v1-agg-pod1   1/1     Running\n"
            "vllm-v1-agg-pod2   0/1     Running",
            False,
        ),
    ],
)
def test_are_vllm_pods_ready(
    k8s_system: KubernetesSystem, pod_output: str, expected_result: bool, k8s_dynamo_job: KubernetesJob
) -> None:
    """Test the are_vllm_pods_ready method with various pod states."""
    with patch("subprocess.run") as mock_run:
        mock_process = MagicMock()
        mock_process.stdout = pod_output
        mock_process.returncode = 0
        mock_run.return_value = mock_process

        k8s_dynamo_job.name = "vllm-v1-agg"

        assert k8s_system.are_vllm_pods_ready(k8s_dynamo_job) == expected_result


@pytest.mark.parametrize(
    "conditions,expected_result",
    [
        # Test case 1: Empty conditions list
        ([], True),
        # Test case 2: Ready condition is True
        ([{"type": "Ready", "status": "True"}], True),
        # Test case 3: Ready condition is False
        ([{"type": "Ready", "status": "False"}], True),
        # Test case 4: Failed condition is True
        ([{"type": "Failed", "status": "True"}], False),
        # Test case 5: Failed condition is False
        ([{"type": "Failed", "status": "False"}], True),
        # Test case 6: Multiple conditions with Ready True
        (
            [
                {"type": "Created", "status": "True"},
                {"type": "Ready", "status": "True"},
                {"type": "Running", "status": "True"},
            ],
            True,
        ),
        # Test case 7: Multiple conditions with Failed True
        (
            [
                {"type": "Created", "status": "True"},
                {"type": "Failed", "status": "True"},
                {"type": "Running", "status": "False"},
            ],
            False,
        ),
        # Test case 8: Other conditions only
        (
            [
                {"type": "Created", "status": "True"},
                {"type": "Running", "status": "True"},
            ],
            True,
        ),
    ],
)
def test_check_deployment_conditions(
    k8s_system: KubernetesSystem, conditions: List[Dict[str, str]], expected_result: bool
) -> None:
    assert k8s_system._check_deployment_conditions(conditions) == expected_result


def test_delete_batch_job(k8s_system: KubernetesSystem):
    job_name = "test-job"

    with patch.object(k8s_system.batch_v1, "delete_namespaced_job", return_value=Mock()) as mock_delete:
        k8s_system._delete_batch_job(job_name)

        mock_delete.assert_called_once_with(
            name=job_name,
            namespace=k8s_system.default_namespace,
            body=client.V1DeleteOptions(propagation_policy="Foreground", grace_period_seconds=5),
        )


@pytest.mark.parametrize("job_name", ["test-dgd", "test-dgd; echo unexpected"])
def test_delete_dynamo_graph_deployment(k8s_system: KubernetesSystem, job_name: str):

    with patch("subprocess.run") as mock_run:
        mock_process = Mock()
        mock_process.returncode = 0
        mock_run.return_value = mock_process

        k8s_system._delete_dynamo_graph_deployment(job_name)

        mock_run.assert_called_once_with(
            ["kubectl", "delete", "dgd", job_name, "-n", k8s_system.default_namespace],
            capture_output=True,
            text=True,
        )


@pytest.mark.parametrize("job_kind", ["mpijob", "job", "dynamographdeployment", "unknown"])
def test_delete_job(k8s_system: KubernetesSystem, job_kind: str):
    job_name = "test-job"

    if job_kind == "unknown":
        with pytest.raises(ValueError):
            k8s_system.delete_job(job_name, job_kind)
    elif job_kind == "mpijob":
        k8s_system._delete_mpi_job = Mock()
        k8s_system.delete_job(job_name, job_kind)
        assert k8s_system._delete_mpi_job.called
    elif job_kind == "job":
        k8s_system._delete_batch_job = Mock()
        k8s_system.delete_job(job_name, job_kind)
        assert k8s_system._delete_batch_job.called
    elif job_kind == "dynamographdeployment":
        k8s_system._delete_dynamo_graph_deployment = Mock()
        k8s_system.delete_job(job_name, job_kind)
        assert k8s_system._delete_dynamo_graph_deployment.called
    else:
        raise AssertionError(f"Unhandled job kind in test: {job_kind}")


def _net_attach_def_json(*pairs: tuple[str, str]) -> str:
    items = [{"metadata": {"namespace": ns, "name": n}} for ns, n in pairs]
    return json.dumps({"items": items})


class TestGetNetworkAttachmentDefinitions:
    @pytest.mark.parametrize(
        "pairs, expected",
        [
            ([], []),
            ([("default", "rail-0"), ("default", "rail-1")], ["default/rail-0", "default/rail-1"]),
            (
                [("default", "nic0-rail0-plane0"), ("kube-system", "nic1-rail1-plane0")],
                ["default/nic0-rail0-plane0", "kube-system/nic1-rail1-plane0"],
            ),
        ],
        ids=["empty", "same-namespace", "multiple-namespaces"],
    )
    def test_success(self, k8s_system: KubernetesSystem, pairs: list, expected: list) -> None:
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout=_net_attach_def_json(*pairs), returncode=0)
            assert k8s_system.get_network_attachment_definitions() == expected

    @pytest.mark.parametrize(
        "side_effect, stdout",
        [
            (subprocess.CalledProcessError(1, "kubectl", stderr="No CRD found"), None),
            (None, "not valid json"),
        ],
        ids=["kubectl-failure", "invalid-json"],
    )
    def test_returns_empty_on_error(
        self, k8s_system: KubernetesSystem, side_effect: Exception | None, stdout: str | None
    ) -> None:
        with patch("subprocess.run") as mock_run:
            if side_effect:
                mock_run.side_effect = side_effect
            else:
                mock_run.return_value = MagicMock(stdout=stdout, returncode=0)
            assert k8s_system.get_network_attachment_definitions() == []


class TestResolveCniNetworks:
    NETS: ClassVar[list[str]] = ["default/rail-0", "default/rail-1"]

    @pytest.mark.parametrize(
        "use_host_network, discovered, expected",
        [
            (True, NETS, None),  # forced host network — ignores discovered nets
            (None, NETS, NETS),  # auto — uses CNI when available
            (None, [], None),  # auto — falls back to host network when none found
            (False, NETS, NETS),  # require CNI — uses discovered nets
        ],
        ids=["forced-host", "auto-cni", "auto-fallback", "require-cni"],
    )
    def test_resolve(
        self, k8s_system: KubernetesSystem, use_host_network: bool | None, discovered: list, expected: list | None
    ) -> None:
        k8s_system.use_host_network = use_host_network
        with patch.object(KubernetesSystem, "get_network_attachment_definitions", return_value=discovered):
            assert k8s_system.resolve_cni_networks() == expected

    def test_require_cni_raises_when_none_found(self, k8s_system: KubernetesSystem) -> None:
        k8s_system.use_host_network = False
        with (
            patch.object(KubernetesSystem, "get_network_attachment_definitions", return_value=[]),
            pytest.raises(RuntimeError, match="NetworkAttachmentDefinitions"),
        ):
            k8s_system.resolve_cni_networks()


class TestKubeContext:
    @pytest.fixture
    def kube_config(self, tmp_path: Path) -> Path:
        path = tmp_path / "kubeconfig"
        config = {
            "apiVersion": "v1",
            "kind": "Config",
            "current-context": "ctx-a",
            "clusters": [
                {"name": "cluster-a", "cluster": {"server": "https://a.example:6443"}},
                {"name": "cluster-b", "cluster": {"server": "https://b.example:6443"}},
            ],
            "contexts": [
                {"name": "ctx-a", "context": {"cluster": "cluster-a", "user": "test-user"}},
                {"name": "ctx-b", "context": {"cluster": "cluster-b", "user": "test-user"}},
            ],
            "users": [{"name": "test-user", "user": {"token": "test-token"}}],
        }
        path.write_text(yaml.dump(config))
        return path

    @staticmethod
    def make_system(tmp_path: Path, kube_config: Path, kube_context: str | None) -> KubernetesSystem:
        return KubernetesSystem(
            name="test_kubernetes_system",
            install_path=tmp_path / "install",
            output_path=tmp_path / "output",
            default_namespace="test-namespace",
            kube_config_path=kube_config,
            kube_context=kube_context,
        )

    @pytest.fixture(autouse=True)
    def isolated_default_configuration(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(client.Configuration, "_default", None)

    @pytest.mark.parametrize(
        "kube_context, host", [(None, "https://a.example:6443"), ("ctx-b", "https://b.example:6443")]
    )
    def test_api_clients_use_context(
        self, tmp_path: Path, kube_config: Path, kube_context: str | None, host: str
    ) -> None:
        system = self.make_system(tmp_path, kube_config, kube_context)

        for api in (system.core_v1, system.batch_v1, system.custom_objects_api):
            assert api.api_client.configuration.host == host
        assert copy.deepcopy(system).core_v1.api_client.configuration.host == host

    def test_only_unpinned_loads_default_configuration(self, tmp_path: Path, kube_config: Path) -> None:
        self.make_system(tmp_path, kube_config, "ctx-b")
        assert client.Configuration.get_default_copy().host != "https://b.example:6443"

        self.make_system(tmp_path, kube_config, None)
        assert client.Configuration.get_default_copy().host == "https://a.example:6443"

        self.make_system(tmp_path, kube_config, "ctx-b")
        assert client.Configuration.get_default_copy().host == "https://a.example:6443"

    def test_kubectl_cmd(self, tmp_path: Path, kube_config: Path) -> None:
        assert self.make_system(tmp_path, kube_config, None).kubectl_cmd("get", "pods") == ["kubectl", "get", "pods"]
        assert self.make_system(tmp_path, kube_config, "ctx-b").kubectl_cmd("get", "pods") == [
            "kubectl",
            "--kubeconfig",
            str(kube_config.resolve()),
            "--context",
            "ctx-b",
            "get",
            "pods",
        ]

    def test_kubectl_calls_are_pinned(self, tmp_path: Path, kube_config: Path) -> None:
        system = self.make_system(tmp_path, kube_config, "ctx-b")
        pin = ["kubectl", "--kubeconfig", str(kube_config.resolve()), "--context", "ctx-b"]

        with patch("subprocess.run", return_value=Mock(returncode=0, stdout="{}", stderr="")) as mock_run:
            system.get_network_attachment_definitions()
            system.are_vllm_pods_ready(Mock())
            system._delete_dynamo_graph_deployment("test-dgd")

        assert len(mock_run.call_args_list) == 3
        for call in mock_run.call_args_list:
            assert call.args[0][:5] == pin

    def test_remaining_kubectl_calls_are_pinned(self, tmp_path: Path, kube_config: Path) -> None:
        from cloudai.workloads.ai_dynamo.ai_dynamo import AIDynamoTestDefinition

        system = self.make_system(tmp_path, kube_config, "ctx-b")
        pin = ["kubectl", "--kubeconfig", str(kube_config.resolve()), "--context", "ctx-b"]
        tdef = MagicMock(spec=AIDynamoTestDefinition)
        tdef.cmd_args = MagicMock()
        tdef.cmd_args.genai_perf.extra_args = None
        tdef.cmd_args.genai_perf.args = None
        tdef.cmd_args.genai_perf.report_name = "report.csv"
        tdef.cmd_args.dynamo.model = "model"
        tdef.cmd_args.dynamo.port = 8000
        tdef.cmd_args.dynamo.endpoint = "v1/chat/completions"
        job = Mock()
        job.test_run.test = tdef
        job.test_run.output_path = tmp_path

        with (
            patch.object(system, "_get_dynamo_pod_by_role", return_value="frontend-pod"),
            patch("subprocess.run", return_value=Mock(returncode=0, stdout="", stderr="")) as mock_run,
        ):
            system._run_genai_perf(job)

        # cp wrapper, exec chmod, exec genai-perf, cp results
        verbs = [call.args[0][5] for call in mock_run.call_args_list]
        assert verbs == ["cp", "exec", "exec", "cp"]
        for call in mock_run.call_args_list:
            assert call.args[0][:5] == pin

    def test_every_kubectl_invocation_goes_through_kubectl_cmd(self) -> None:
        source = inspect.getsource(kubernetes_system_module)
        assert source.count('["kubectl"') == 1

    def test_kube_context_is_frozen(self, tmp_path: Path, kube_config: Path) -> None:
        system = self.make_system(tmp_path, kube_config, "ctx-b")
        with pytest.raises(ValidationError):
            system.kube_context = "ctx-a"

    def test_empty_context_is_invalid(self, tmp_path: Path, kube_config: Path) -> None:
        with pytest.raises(ValidationError):
            self.make_system(tmp_path, kube_config, "")

    @pytest.mark.parametrize("as_directory", [True, False])
    def test_pinned_requires_a_file(self, tmp_path: Path, kube_config: Path, as_directory: bool) -> None:
        path = tmp_path if as_directory else Path("")
        with pytest.raises(FileNotFoundError):
            self.make_system(tmp_path, path, "ctx-b")

    def test_pinned_context_does_not_fall_back_to_default_kubeconfig(self, tmp_path: Path, kube_config: Path) -> None:
        home = tmp_path / "home"
        (home / ".kube").mkdir(parents=True)
        (home / ".kube" / "config").write_text(kube_config.read_text())
        missing = tmp_path / "missing-kubeconfig"

        with patch("pathlib.Path.home", return_value=home):
            assert self.make_system(tmp_path, missing, None).core_v1.api_client.configuration.host == (
                "https://a.example:6443"
            )
            with pytest.raises(FileNotFoundError, match="missing-kubeconfig"):
                self.make_system(tmp_path, missing, "ctx-b")


class TestTrackedDynamoGraph:
    """A DynamoGraphDeployment identified by name and UID."""

    READY: ClassVar[list[dict]] = [{"type": "Ready", "status": "True"}]
    PODS_READY = "NAME READY STATUS\nany-name 1/1 Running"

    @pytest.fixture
    def dgd_api(self, k8s_system: KubernetesSystem) -> Mock:
        api = Mock()
        k8s_system._custom_objects_api = api
        return api

    @pytest.fixture
    def tracked_job(self, k8s_dynamo_job: KubernetesJob) -> KubernetesJob:
        k8s_dynamo_job.uid = "uid-1"
        k8s_dynamo_job.test_run.output_path.mkdir(parents=True)
        return k8s_dynamo_job

    @staticmethod
    def graph(conditions: list[dict], **metadata: str) -> dict:
        return {
            "metadata": {"name": "k8s-dynamo-job", "uid": "uid-1", **metadata},
            "status": {"conditions": conditions},
        }

    def test_create_returns_uid(self, k8s_system: KubernetesSystem, dgd_api: Mock) -> None:
        dgd_api.create_namespaced_custom_object.return_value = self.graph([])
        spec = {"metadata": {"name": "k8s-dynamo-job"}}

        with patch("subprocess.run") as mock_run:
            assert k8s_system.create_tracked_dgd(spec) == "uid-1"

        mock_run.assert_not_called()
        dgd_api.create_namespaced_custom_object.assert_called_once_with(
            group="nvidia.com",
            version="v1beta1",
            namespace="test-namespace",
            plural="dynamographdeployments",
            body=spec,
        )

    @pytest.mark.parametrize("uid", [None, ""])
    def test_create_without_uid_fails(self, k8s_system: KubernetesSystem, dgd_api: Mock, uid: str | None) -> None:
        graph = self.graph([])
        graph["metadata"]["uid"] = uid
        dgd_api.create_namespaced_custom_object.return_value = graph

        with patch("subprocess.run") as mock_run, pytest.raises(ValueError, match="k8s-dynamo-job"):
            k8s_system.create_tracked_dgd({"metadata": {"name": "k8s-dynamo-job"}})

        mock_run.assert_not_called()
        dgd_api.delete_namespaced_custom_object.assert_not_called()

    def test_kill_deletes_by_uid(self, k8s_system: KubernetesSystem, dgd_api: Mock, tracked_job: KubernetesJob) -> None:
        k8s_system._benchmark_completed = True

        with patch("subprocess.run") as mock_run:
            k8s_system.kill(tracked_job)

        mock_run.assert_not_called()
        dgd_api.delete_namespaced_custom_object.assert_called_once_with(
            group="nvidia.com",
            version="v1beta1",
            namespace="test-namespace",
            plural="dynamographdeployments",
            name="k8s-dynamo-job",
            body=client.V1DeleteOptions(preconditions=client.V1Preconditions(uid="uid-1")),
        )
        assert not k8s_system._benchmark_completed

    def test_delete_errors(self, k8s_system: KubernetesSystem, dgd_api: Mock, tracked_job: KubernetesJob) -> None:
        dgd_api.delete_namespaced_custom_object.side_effect = client.ApiException(status=404)
        k8s_system.delete_tracked_dgd(tracked_job)

        dgd_api.reset_mock()
        dgd_api.delete_namespaced_custom_object.side_effect = client.ApiException(status=409)
        with pytest.raises(client.ApiException):
            k8s_system.delete_tracked_dgd(tracked_job)
        dgd_api.delete_namespaced_custom_object.assert_called_once()

    def test_unready_pods_need_one_status_read(
        self, k8s_system: KubernetesSystem, dgd_api: Mock, tracked_job: KubernetesJob
    ) -> None:
        dgd_api.get_namespaced_custom_object.return_value = self.graph(self.READY)

        with patch("subprocess.run", return_value=Mock(stdout="NAME READY STATUS\nany-name 0/1 Running")):
            assert k8s_system.is_job_running(tracked_job)

        dgd_api.get_namespaced_custom_object.assert_called_once()

    @pytest.mark.parametrize("uid", ["uid-1", None], ids=["tracked", "by-name"])
    def test_pod_logs(
        self, k8s_system: KubernetesSystem, dgd_api: Mock, k8s_dynamo_job: KubernetesJob, uid: str | None
    ) -> None:
        k8s_dynamo_job.uid = uid
        output_path = k8s_dynamo_job.test_run.output_path
        output_path.mkdir(parents=True)
        core_v1 = Mock()
        core_v1.read_namespaced_pod_log.return_value = "log"
        k8s_system._core_v1 = core_v1
        dgd_api.get_namespaced_custom_object.return_value = self.graph(self.READY)

        with (
            patch("subprocess.run", return_value=Mock(stdout="NAME READY STATUS\nk8s-dynamo-job-pod 1/1 Running")),
            patch.object(k8s_system, "_run_benchmark"),
            patch.object(k8s_system, "_get_dynamo_pod_by_role", side_effect=lambda role, _: role),
        ):
            k8s_system.is_job_running(k8s_dynamo_job)

        roles = ["decode", "prefill", "frontend", *(["worker"] if uid else [])]
        assert {p.name for p in output_path.iterdir()} == {f"{role}_pod.log" for role in roles}
        for read in core_v1.read_namespaced_pod_log.call_args_list:
            assert read.kwargs.get("container") == ("main" if uid else None)

    @pytest.mark.parametrize("uid", ["uid-1", None], ids=["tracked", "by-name"])
    def test_pod_lookup(self, k8s_system: KubernetesSystem, k8s_dynamo_job: KubernetesJob, uid: str | None) -> None:
        k8s_dynamo_job.uid = uid
        frontend = client.V1Pod(
            metadata=client.V1ObjectMeta(name="pod", labels={"nvidia.com/dynamo-component-type": "frontend"})
        )
        core_v1 = Mock()
        core_v1.list_namespaced_pod.return_value.items = [frontend]
        k8s_system._core_v1 = core_v1
        selector = "nvidia.com/dynamo-graph-deployment-name=k8s-dynamo-job"

        assert k8s_system._get_dynamo_pod_by_role("frontend", k8s_dynamo_job) == "pod"
        with patch("subprocess.run", return_value=Mock(stdout=self.PODS_READY)) as mock_run:
            assert k8s_system.are_vllm_pods_ready(k8s_dynamo_job) is (uid is not None)

        core_v1.list_namespaced_pod.assert_called_once_with(
            namespace="test-namespace", **({"label_selector": selector} if uid else {})
        )
        assert mock_run.call_args.args[0] == [
            *["kubectl", "get", "pods", "-n", "test-namespace"],
            *(["-l", selector] if uid else []),
        ]

    @pytest.mark.parametrize(
        "conditions, metadata, running, benchmarked",
        [
            (READY, {}, False, True),
            ([], {}, True, False),
            ([{"type": "Failed", "status": "True"}], {}, False, False),
            (READY, {"uid": "uid-2"}, False, False),
            (READY, {"deletionTimestamp": "2026-01-01T00:00:00Z"}, False, False),
        ],
        ids=["ready", "not-ready", "failed", "replaced", "being-deleted"],
    )
    def test_benchmark_runs_only_on_own_ready_graph(
        self,
        k8s_system: KubernetesSystem,
        dgd_api: Mock,
        tracked_job: KubernetesJob,
        conditions: list[dict],
        metadata: dict[str, str],
        running: bool,
        benchmarked: bool,
    ) -> None:
        core_v1 = Mock()
        core_v1.list_namespaced_pod.return_value.items = []
        k8s_system._core_v1 = core_v1
        dgd_api.get_namespaced_custom_object.return_value = self.graph(conditions, **metadata)

        with (
            patch("subprocess.run", return_value=Mock(stdout=self.PODS_READY)),
            patch.object(k8s_system, "_run_benchmark") as run_benchmark,
        ):
            assert k8s_system.is_job_running(tracked_job) is running

        assert run_benchmark.called is benchmarked

    def test_deleted_graph_is_not_running(
        self, k8s_system: KubernetesSystem, dgd_api: Mock, tracked_job: KubernetesJob
    ) -> None:
        dgd_api.get_namespaced_custom_object.side_effect = client.ApiException(status=404)
        assert k8s_system.is_job_completed(tracked_job)


class TestAIPerf:
    CSV = (
        "Metric,avg\nTime to First Token (ms),5\nInter Token Latency (ms),5\n"
        "Output Token Throughput (tokens/sec),5\nRequest Count,5.00\n"
    )
    JSON = '{"request_count": {"avg": 5}, "time_to_first_token": {"avg": 5}}'

    @pytest.fixture
    def aiperf_job(self, k8s_dynamo_job: KubernetesJob) -> KubernetesJob:
        k8s_dynamo_job.test_run.output_path.mkdir(parents=True)
        k8s_dynamo_job.test_run.test = AIDynamoTestDefinition(
            name="test_dynamo",
            description="Test AI Dynamo workload",
            test_template_name="AIDynamo",
            cmd_args=AIDynamoCmdArgs(
                docker_image_url="worker:1",
                dynamo=AIDynamoArgs(model="model", port=9000),
                aiperf=AIPerf.model_validate(
                    {
                        "args": {"concurrency": 2, "tokenizer": "a b"},
                        "extra-args": "--extra-inputs '{\"min_tokens\": 10}'",
                    }
                ),
                workloads="aiperf.sh",
            ),
        )
        return k8s_dynamo_job

    def run_benchmark(
        self, system: KubernetesSystem, job: KubernetesJob, exit_code: int, cp_code: int = 0, report: bool = True
    ) -> list[list[str]]:
        commands = []

        def fake_run(cmd: list[str], **_: object) -> Mock:
            commands.append(cmd)
            if cmd[1] == "exec":
                return Mock(returncode=exit_code)
            artifacts = Path(cmd[-1])
            artifacts.mkdir()
            if report:
                (artifacts / "profile_export_aiperf.csv").write_text(self.CSV)
            (artifacts / "profile_export_aiperf.json").write_text(self.JSON)
            return Mock(returncode=cp_code, stderr="")

        with (
            patch.object(system, "_get_dynamo_pod_by_role", return_value="frontend"),
            patch("subprocess.run", side_effect=fake_run),
        ):
            system._run_benchmark(job)
        return commands

    def test_runs_aiperf_and_lays_out_results(self, k8s_system: KubernetesSystem, aiperf_job: KubernetesJob) -> None:
        output_path = aiperf_job.test_run.output_path
        test = aiperf_job.test_run.test
        assert isinstance(test, AIDynamoTestDefinition)

        commands = self.run_benchmark(k8s_system, aiperf_job, exit_code=0)

        assert commands == [
            [
                *["kubectl", "exec", "-n", "test-namespace", "frontend", "--", "aiperf", "profile"],
                *["--url", "http://localhost:9000", "--model", "model", "--endpoint-type", "chat", "--streaming"],
                *["--concurrency", "2", "--tokenizer", "a b"],
                *["--artifact-dir", "/tmp/cloudai/aiperf", "--no-server-metrics"],
                *["--extra-inputs", '{"min_tokens": 10}'],
            ],
            ["kubectl", "cp", "test-namespace/frontend:/tmp/cloudai/aiperf", str(output_path / "aiperf_artifacts")],
        ]
        assert (output_path / "aiperf_report.csv").read_text() == self.CSV
        assert test.was_run_successful(aiperf_job.test_run).is_successful
        report = test.parse_benchmark(test.cmd_args.aiperf, output_path)
        assert report is not None and report.completed == 5

    @pytest.mark.parametrize(
        "exit_code, cp_code, report", [(127, 0, True), (0, 1, True), (0, 0, False)], ids=["aiperf", "copy", "no-report"]
    )
    def test_failed_aiperf_fails_the_test(
        self,
        k8s_system: KubernetesSystem,
        aiperf_job: KubernetesJob,
        exit_code: int,
        cp_code: int,
        report: bool,
    ) -> None:
        test = aiperf_job.test_run.test
        assert isinstance(test, AIDynamoTestDefinition)
        output_path = aiperf_job.test_run.output_path
        failed_path = output_path / "aiperf_artifacts-failed"

        self.run_benchmark(k8s_system, aiperf_job, exit_code, cp_code, report)

        assert not (output_path / "aiperf_artifacts").exists()
        assert (failed_path / "profile_export_aiperf.json").read_text() == self.JSON
        assert (failed_path / "profile_export_aiperf.csv").exists() is report
        assert not (output_path / "aiperf_report.csv").exists()
        assert not (output_path / test.success_marker).exists()
        result = test.was_run_successful(aiperf_job.test_run)
        assert not result.is_successful
        assert f"aiperf failed: exit code {exit_code}, see {output_path / 'aiperf.log'}" in result.error_message
        assert f"copying its results: exit code {cp_code}" in result.error_message

    @pytest.mark.parametrize("failure", ["aiperf", "shutil.copy", "pathlib.Path.touch"])
    def test_reports_ignore_a_failed_aiperf_run(
        self, k8s_system: KubernetesSystem, aiperf_job: KubernetesJob, failure: str
    ) -> None:
        tr = aiperf_job.test_run
        test = tr.test
        assert isinstance(test, AIDynamoTestDefinition)

        if failure == "aiperf":
            self.run_benchmark(k8s_system, aiperf_job, exit_code=127)
        else:
            with patch(failure, side_effect=OSError("disk full")):
                self.run_benchmark(k8s_system, aiperf_job, exit_code=0)

        assert test.parse_benchmark(test.cmd_args.aiperf, tr.output_path) is None
        assert test.inference_reports(k8s_system, tr) == []  # What the Pareto report reads.
        assert test.metric_observations(k8s_system, tr) == []
        strategy = AIDynamoReportGenerationStrategy(k8s_system, tr)
        assert strategy.parse_results() is None  # What the comparison report reads.
        assert strategy.get_metric("Time to First Token (ms)") is METRIC_ERROR
        assert (tr.output_path / "aiperf_artifacts-failed/profile_export_aiperf.json").read_text() == self.JSON

    @pytest.mark.parametrize(
        "error", [ValueError("embedded null byte"), UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")]
    )
    def test_value_error_is_a_failed_benchmark(
        self, k8s_system: KubernetesSystem, aiperf_job: KubernetesJob, error: ValueError
    ) -> None:
        with (
            patch.object(k8s_system, "_get_dynamo_pod_by_role", return_value="frontend"),
            patch("subprocess.run", side_effect=error),
        ):
            k8s_system._run_benchmark(aiperf_job)

        result = aiperf_job.test_run.test.was_run_successful(aiperf_job.test_run)
        assert not result.is_successful
        assert f"aiperf failed: {error}" in result.error_message

    def test_second_failure_replaces_the_failed_artifacts(
        self, k8s_system: KubernetesSystem, aiperf_job: KubernetesJob
    ) -> None:
        self.run_benchmark(k8s_system, aiperf_job, exit_code=127)
        self.run_benchmark(k8s_system, aiperf_job, exit_code=0, report=False)

        failed_path = aiperf_job.test_run.output_path / "aiperf_artifacts-failed"
        assert [path.name for path in failed_path.iterdir()] == ["profile_export_aiperf.json"]

    @pytest.mark.parametrize(
        "report, artifacts",
        [("aiperf_report.csv", "aiperf_artifacts"), ("aiperf_artifacts", "aiperf_artifacts"), ("a", "a-failed")],
        ids=["default", "same-name", "nested-names"],
    )
    def test_output_error_replaces_the_failed_artifacts(
        self, k8s_system: KubernetesSystem, aiperf_job: KubernetesJob, report: str, artifacts: str
    ) -> None:
        test, output_path = aiperf_job.test_run.test, aiperf_job.test_run.output_path
        assert isinstance(test, AIDynamoTestDefinition)
        test.cmd_args.aiperf.report_name, test.cmd_args.aiperf.artifact_dir_name = report, artifacts
        failed_path = output_path / f"{artifacts}-failed"
        failed_path.mkdir()
        (failed_path / "earlier-run").write_text("")

        with patch("pathlib.Path.touch", side_effect=OSError("disk full")):
            self.run_benchmark(k8s_system, aiperf_job, exit_code=0)

        assert test.parse_benchmark(test.cmd_args.aiperf, output_path) is None
        assert (failed_path / "profile_export_aiperf.json").read_text() == self.JSON
        assert not (failed_path / "earlier-run").exists()

    @pytest.mark.parametrize(
        "workloads, expected", [("genai_perf.sh", ["_run_genai_perf"]), ("aiperf.sh", ["_run_aiperf"])]
    )
    def test_workloads_select_the_benchmark(
        self, k8s_system: KubernetesSystem, aiperf_job: KubernetesJob, workloads: str, expected: list[str]
    ) -> None:
        aiperf_job.test_run.test.cmd_args.workloads = workloads
        calls = []

        with (
            patch.object(k8s_system, "_run_genai_perf", side_effect=lambda _: calls.append("_run_genai_perf")),
            patch.object(k8s_system, "_run_aiperf", side_effect=lambda _: calls.append("_run_aiperf")),
        ):
            k8s_system._run_benchmark(aiperf_job)

        assert calls == expected
