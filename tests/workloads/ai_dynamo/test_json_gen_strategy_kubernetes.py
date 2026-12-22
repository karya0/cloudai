# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
from pathlib import Path
from typing import Any, ClassVar, cast
from unittest.mock import patch

import pytest
import toml
import yaml
from pydantic import BaseModel, ValidationError, create_model

from cloudai.core import TestRun
from cloudai.systems.kubernetes import KubernetesSystem
from cloudai.workloads.ai_dynamo import (
    AIDynamoArgs,
    AIDynamoCmdArgs,
    AIDynamoKubernetesJsonGenStrategy,
    AIDynamoTestDefinition,
    AIPerf,
    GenAIPerf,
    WorkerBaseArgs,
    WorkerConfig,
)


@pytest.fixture(params=["agg", "disagg"])
def dynamo(request: Any) -> AIDynamoTestDefinition:
    dynamo = AIDynamoTestDefinition(
        name="test_dynamo",
        description="Test AI Dynamo workload",
        test_template_name="AIDynamo",
        cmd_args=AIDynamoCmdArgs(
            docker_image_url="nvcr.io/nvidia/ai-dynamo/vllm-runtime:0.6.1.post1",
            dynamo=AIDynamoArgs(
                decode_worker=WorkerConfig(
                    cmd="python3 -m dynamo.vllm",
                    worker_initialized_regex="VllmWorker.*has.been.initialized",
                    num_nodes=2,
                    args=WorkerBaseArgs(data_parallel_size=1, tensor_parallel_size=1),
                    extra_args="--extra-decode-arg v",
                )
            ),
            genai_perf=GenAIPerf(),
        ),
    )
    if request.param == "disagg":
        dynamo.cmd_args.dynamo.prefill_worker = WorkerConfig(
            cmd="python3 -m dynamo.vllm --is-prefill-worker",
            worker_initialized_regex="VllmWorker.*has.been.initialized",
            num_nodes=3,
            args=WorkerBaseArgs(tensor_parallel_size=1),
            extra_args="--extra-prefill-arg v",
        )

    return dynamo


@pytest.fixture
def json_gen(
    k8s_system: KubernetesSystem, base_tr: TestRun, dynamo: AIDynamoTestDefinition
) -> AIDynamoKubernetesJsonGenStrategy:
    base_tr.test = dynamo
    return AIDynamoKubernetesJsonGenStrategy(k8s_system, base_tr)


def test_gen_frontend(json_gen: AIDynamoKubernetesJsonGenStrategy) -> None:
    system = cast(KubernetesSystem, json_gen.system)
    tdef = cast(AIDynamoTestDefinition, json_gen.test_run.test)

    frontend = json_gen.gen_frontend_dict()
    assert frontend.get("dynamoNamespace") == system.default_namespace
    assert frontend.get("componentType") == "frontend"
    assert frontend.get("replicas") == 1
    assert frontend.get("extraPodSpec", {}).get("mainContainer", {}).get("image") == tdef.cmd_args.docker_image_url


def dynamo_args_dict(model: BaseModel) -> dict:
    return model.model_dump(exclude_none=True, exclude={"num_nodes", "extra_args"})


def test_gen_decode(json_gen: AIDynamoKubernetesJsonGenStrategy) -> None:
    system = cast(KubernetesSystem, json_gen.system)
    tdef = cast(AIDynamoTestDefinition, json_gen.test_run.test)

    decode = json_gen.gen_decode_dict()
    assert decode.get("dynamoNamespace") == system.default_namespace
    assert decode.get("componentType") == "worker"
    assert decode.get("replicas") == 1

    args = ["--model", tdef.cmd_args.dynamo.model]
    if tdef.cmd_args.dynamo.prefill_worker.is_enabled:
        assert decode.get("subComponentType") == "decode-worker"
        args.append("--is-decode-worker")

    for arg, value in dynamo_args_dict(tdef.cmd_args.dynamo.decode_worker.args).items():
        args.extend([json_gen._to_dynamo_arg(arg), str(value)])
    if tdef.cmd_args.dynamo.decode_worker.extra_args:
        args.append(f"{tdef.cmd_args.dynamo.decode_worker.extra_args}")

    main_container = decode.get("extraPodSpec", {}).get("mainContainer", {})
    assert main_container.get("image") == tdef.cmd_args.docker_image_url
    assert main_container.get("workingDir") == tdef.cmd_args.dynamo.workspace_path
    assert tdef.cmd_args.dynamo.decode_worker.cmd is not None
    assert main_container.get("command") == tdef.cmd_args.dynamo.decode_worker.cmd.split()
    assert main_container.get("args") == args

    resources = decode.get("resources", {})
    assert resources.get("limits", {}).get("gpu") == f"{system.gpus_per_node}"


@pytest.mark.parametrize("num_nodes", [1, 2, 4])
def test_gen_decode_num_nodes(num_nodes: int, json_gen: AIDynamoKubernetesJsonGenStrategy) -> None:
    tdef = cast(AIDynamoTestDefinition, json_gen.test_run.test)
    tdef.cmd_args.dynamo.decode_worker.num_nodes = num_nodes

    decode = json_gen.gen_decode_dict()

    if num_nodes > 1:
        multinode = decode.get("multinode", {})
        assert multinode.get("nodeCount") == num_nodes
    else:
        assert "multinode" not in decode


def test_gen_prefill(json_gen: AIDynamoKubernetesJsonGenStrategy) -> None:
    system = cast(KubernetesSystem, json_gen.system)
    tdef = cast(AIDynamoTestDefinition, json_gen.test_run.test)

    if not tdef.cmd_args.dynamo.prefill_worker.is_enabled:
        with pytest.raises(ValueError, match=r"Prefill worker is disabled in the test definition."):
            json_gen.gen_prefill_dict()
        return

    prefill = json_gen.gen_prefill_dict()
    assert prefill.get("dynamoNamespace") == system.default_namespace
    assert prefill.get("componentType") == "worker"
    assert prefill.get("replicas") == 1
    assert prefill.get("subComponentType") == "prefill"

    args = ["--model", tdef.cmd_args.dynamo.model, "--is-prefill-worker"]
    for arg, value in dynamo_args_dict(tdef.cmd_args.dynamo.prefill_worker.args).items():
        args.extend([json_gen._to_dynamo_arg(arg), str(value)])
    if tdef.cmd_args.dynamo.prefill_worker.extra_args:
        args.append(f"{tdef.cmd_args.dynamo.prefill_worker.extra_args}")

    main_container = prefill.get("extraPodSpec", {}).get("mainContainer", {})
    assert main_container.get("image") == tdef.cmd_args.docker_image_url
    assert main_container.get("workingDir") == tdef.cmd_args.dynamo.workspace_path
    assert tdef.cmd_args.dynamo.prefill_worker.cmd is not None
    assert main_container.get("command") == tdef.cmd_args.dynamo.prefill_worker.cmd.split()
    assert main_container.get("args") == args

    resources = prefill.get("resources", {})
    assert resources.get("limits", {}).get("gpu") == f"{system.gpus_per_node}"


@pytest.mark.parametrize("num_nodes", [1, 2, 4])
def test_gen_prefill_num_nodes(num_nodes: int, json_gen: AIDynamoKubernetesJsonGenStrategy) -> None:
    tdef = cast(AIDynamoTestDefinition, json_gen.test_run.test)
    if not tdef.cmd_args.dynamo.prefill_worker.is_enabled:
        pytest.skip("Prefill worker configuration is not defined in the test definition.")

    tdef.cmd_args.dynamo.prefill_worker.num_nodes = num_nodes

    prefill = json_gen.gen_prefill_dict()

    if num_nodes > 1:
        multinode = prefill.get("multinode", {})
        assert multinode.get("nodeCount") == num_nodes
    else:
        assert "multinode" not in prefill


@pytest.mark.parametrize(
    "arg_name,expected",
    [
        ("nodes", "--nodes"),
        ("num_nodes", "--num-nodes"),
        ("num-nodes", "--num-nodes"),
    ],
)
def test_to_dynamo_arg(json_gen: AIDynamoKubernetesJsonGenStrategy, arg_name: str, expected: str) -> None:
    assert json_gen._to_dynamo_arg(arg_name) == expected


def test_gen_json(json_gen: AIDynamoKubernetesJsonGenStrategy) -> None:
    k8s_system = cast(KubernetesSystem, json_gen.system)
    tdef = cast(AIDynamoTestDefinition, json_gen.test_run.test)
    json_gen.test_run.output_path.mkdir(parents=True, exist_ok=True)

    deployment = json_gen.gen_json()

    assert deployment.get("apiVersion") == "nvidia.com/v1alpha1"
    assert deployment.get("kind") == "DynamoGraphDeployment"
    assert deployment.get("metadata", {}).get("name") == k8s_system.default_namespace

    if tdef.cmd_args.dynamo.prefill_worker.is_enabled:
        assert "prefill" in deployment.get("spec", {}).get("services", {})
    else:
        assert "spec" in deployment
        assert "services" in deployment["spec"]
        assert "prefill" not in deployment["spec"]["services"]

    with open(json_gen.test_run.output_path / json_gen.DEPLOYMENT_FILE_NAME, "r") as f:
        content = yaml.safe_load(f)
        assert content == deployment


def test_gen_json_omits_disabled_prefill_worker(json_gen: AIDynamoKubernetesJsonGenStrategy) -> None:
    tdef = cast(AIDynamoTestDefinition, json_gen.test_run.test)
    tdef.cmd_args.dynamo.prefill_worker = WorkerConfig(num_nodes=0)
    json_gen.test_run.output_path.mkdir(parents=True, exist_ok=True)

    deployment = json_gen.gen_json()

    services = deployment["spec"]["services"]
    assert "prefill" not in services
    assert "subComponentType" not in services["decode"]
    assert "--is-decode-worker" not in services["decode"]["extraPodSpec"]["mainContainer"]["args"]


class TestDynamoCniNetworking:
    CNI_NETS: ClassVar[list[str]] = ["default/nic0-rail0-plane0", "default/nic0-rail0-plane1"]

    @pytest.fixture
    def disagg_tr(self, base_tr: TestRun) -> TestRun:
        base_tr.test = AIDynamoTestDefinition(
            name="test_dynamo",
            description="Test AI Dynamo workload",
            test_template_name="AIDynamo",
            cmd_args=AIDynamoCmdArgs(
                docker_image_url="docker/image:latest",
                dynamo=AIDynamoArgs(
                    decode_worker=WorkerConfig(cmd="cmd", worker_initialized_regex="regex", num_nodes=1),
                    prefill_worker=WorkerConfig(cmd="cmd", worker_initialized_regex="regex", num_nodes=1),
                ),
            ),
        )
        base_tr.output_path.mkdir(parents=True, exist_ok=True)
        return base_tr

    def gen_json(self, k8s_system: KubernetesSystem, tr: TestRun, cni_nets: list[str] | None) -> dict:
        with patch.object(KubernetesSystem, "resolve_cni_networks", return_value=cni_nets):
            return AIDynamoKubernetesJsonGenStrategy(k8s_system, tr).gen_json()

    def test_cni_mode_worker_with_nics_spec(self, k8s_system: KubernetesSystem, disagg_tr: TestRun) -> None:
        deployment = self.gen_json(k8s_system, disagg_tr, self.CNI_NETS)
        for svc_name in ("decode", "prefill"):
            svc = deployment["spec"]["services"][svc_name]
            assert "hostNetwork" not in svc["extraPodSpec"]

            annotations = svc["extraPodMetadata"]["annotations"]
            assert annotations["k8s.v1.cni.cncf.io/networks"] == ",".join(self.CNI_NETS)

            resources = svc["resources"]
            for net in self.CNI_NETS:
                nic = f"nvidia.com/{net.split('/', 1)[1]}"
                assert resources["requests"]["custom"][nic] == "1"
                assert resources["limits"]["custom"][nic] == "1"

    def test_host_network_mode_no_annotations(self, k8s_system: KubernetesSystem, disagg_tr: TestRun) -> None:
        deployment = self.gen_json(k8s_system, disagg_tr, None)
        for svc_name in ("frontend", "decode", "prefill"):
            svc = deployment["spec"]["services"][svc_name]
            assert "extraPodMetadata" not in svc
            assert svc["extraPodSpec"]["hostNetwork"] is True


class TestUnsupportedAIPerfOptions:
    @staticmethod
    def gen_json(
        k8s_system: KubernetesSystem,
        tr: TestRun,
        markers: dict[str, Any] | None = None,
        definition: type[AIDynamoTestDefinition] = AIDynamoTestDefinition,
        **cmd_args: Any,
    ) -> dict[Any, Any]:
        tr.output_path.mkdir(parents=True)
        tr.test = definition(
            name="test_dynamo",
            description="Test AI Dynamo workload",
            test_template_name="AIDynamo",
            cmd_args=AIDynamoCmdArgs.model_validate({"docker_image_url": "image", "dynamo": {}, **cmd_args}),
            **(markers or {}),
        )
        return AIDynamoKubernetesJsonGenStrategy(k8s_system, tr).gen_json()

    @pytest.mark.parametrize(
        "cmd_args, option",
        [
            ({"workloads": "genai_perf.sh,aiperf.sh"}, "more than one benchmark"),
            ({"aiperf_phases": [{"name": "p"}]}, "aiperf_phases"),
            ({"aiperf": {"setup_cmd": "true"}}, "aiperf.setup_cmd"),
            ({"aiperf": {"args": {"server-metrics": "auto"}}}, "server-metrics"),
            ({"aiperf": {"report_name": "results"}}, "aiperf.report_name other than 'aiperf_report.csv' with AIPerf"),
            ({"aiperf": {"artifact_dir_name": "results"}}, "aiperf.artifact_dir_name other than 'aiperf_artifacts'"),
            ({"markers": {"success_marker": "results"}}, "success_marker other than 'success-marker.txt'"),
            ({"markers": {"failure_marker": "results"}}, "failure_marker other than 'failure-marker.txt'"),
            (
                {"aiperf": create_model("Sub", __base__=AIPerf, report_name=(str, "results"))()},
                "aiperf.report_name other than 'aiperf_report.csv'",
            ),
            (
                {"aiperf": create_model("Sub", __base__=AIPerf, artifact_dir_name=(str, "results"))()},
                "aiperf.artifact_dir_name other than 'aiperf_artifacts'",
            ),
            (
                {"definition": create_model("Sub", __base__=AIDynamoTestDefinition, success_marker=(str, "results"))},
                "success_marker other than 'success-marker.txt'",
            ),
            (
                {"definition": create_model("Sub", __base__=AIDynamoTestDefinition, failure_marker=(str, "results"))},
                "failure_marker other than 'failure-marker.txt'",
            ),
            ({"aiperf_accuracy": {"cli": ""}}, "aiperf_accuracy"),
            ({"aiperf_accuracy": {"cli": ""}, "workloads": "genai_perf.sh"}, "aiperf_accuracy"),
        ],
    )
    def test_rejected(self, k8s_system: KubernetesSystem, base_tr: TestRun, cmd_args: dict, option: str) -> None:
        with pytest.raises(ValueError, match=f"Not supported on Kubernetes: .*{option}"):
            self.gen_json(k8s_system, base_tr, **{"workloads": "aiperf.sh", **cmd_args})

    @pytest.mark.parametrize(
        "args",
        [
            {},
            {"aiperf": create_model("Sub", __base__=AIPerf)()},
            {"definition": create_model("Sub", __base__=AIDynamoTestDefinition)},
        ],
        ids=["base", "aiperf-subclass", "definition-subclass"],
    )
    def test_default_output_names_are_accepted(
        self, k8s_system: KubernetesSystem, base_tr: TestRun, args: dict[str, Any]
    ) -> None:
        assert self.gen_json(k8s_system, base_tr, workloads="aiperf.sh", **args)["kind"] == "DynamoGraphDeployment"

    def test_aiperf_rules_do_not_affect_genai_perf(self, k8s_system: KubernetesSystem, base_tr: TestRun) -> None:
        markers = {"success_marker": "marker", "failure_marker": "failure"}
        aiperf = {"setup_cmd": "true", "report_name": "results", "artifact_dir_name": "results"}
        deployment = self.gen_json(k8s_system, base_tr, markers, aiperf_phases=[{"name": "p"}], aiperf=aiperf)
        assert deployment["kind"] == "DynamoGraphDeployment"


class TestDgdTemplate:
    GRAPH: ClassVar[dict[str, Any]] = {
        "apiVersion": "nvidia.com/v1beta1",
        "kind": "DynamoGraphDeployment",
        "metadata": {"name": "graph", "labels": {"team": "a"}},
        "spec": {
            "components": [
                {
                    "name": "Frontend",
                    "type": "frontend",
                    "podTemplate": {"spec": {"containers": [{"name": "main", "image": "frontend:1"}]}},
                },
                {
                    "name": "decode",
                    "type": "decode",
                    "replicas": 2,
                    "podTemplate": {
                        "spec": {
                            "containers": [
                                {"name": "sidecar", "image": "sidecar:1"},
                                {"name": "main", "image": "worker:1", "args": ["--model", "m", "--mode", "decode"]},
                            ]
                        }
                    },
                },
            ]
        },
    }

    @pytest.fixture
    def template_gen(self, k8s_system: KubernetesSystem, base_tr: TestRun) -> AIDynamoKubernetesJsonGenStrategy:
        base_tr.output_path.mkdir(parents=True)
        base_tr.test = AIDynamoTestDefinition(
            name="test_dynamo",
            description="Test AI Dynamo workload",
            test_template_name="AIDynamo",
            cmd_args=AIDynamoCmdArgs(
                docker_image_url="worker:2",
                dynamo=AIDynamoArgs(model="new-model"),
                dgd_template=base_tr.output_path / "template.yaml",
            ),
        )
        return AIDynamoKubernetesJsonGenStrategy(k8s_system, base_tr)

    @staticmethod
    def write(json_gen: AIDynamoKubernetesJsonGenStrategy, graph: object) -> None:
        (json_gen.test_run.output_path / "template.yaml").write_text(yaml.safe_dump(graph))

    def test_sets_only_worker_image_and_model(self, template_gen: AIDynamoKubernetesJsonGenStrategy) -> None:
        self.write(template_gen, self.GRAPH)
        expected = copy.deepcopy(self.GRAPH)
        main = expected["spec"]["components"][1]["podTemplate"]["spec"]["containers"][1]
        main.update(image="worker:2", args=["--model", "new-model", "--mode", "decode"])

        with patch.object(KubernetesSystem, "resolve_cni_networks") as resolve_cni_networks:
            assert template_gen.gen_json() == expected

        resolve_cni_networks.assert_not_called()
        stored = (template_gen.test_run.output_path / template_gen.DEPLOYMENT_FILE_NAME).read_text()
        assert yaml.safe_load(stored) == expected

    def test_model_mismatch(self, template_gen: AIDynamoKubernetesJsonGenStrategy) -> None:
        graph = copy.deepcopy(self.GRAPH)
        main = graph["spec"]["components"][1]["podTemplate"]["spec"]["containers"][1]
        for valid in (
            ["--mode", "decode"],
            ["--model=new-model"],
            ["--model=/weights", "--served-model-name", "new-model"],
            ["--model=$(MODEL)"],
        ):
            main["args"] = valid
            self.write(template_gen, graph)
            rendered = template_gen.gen_json()["spec"]["components"][1]["podTemplate"]["spec"]["containers"][1]
            assert rendered["args"] == valid

        main["args"] = ["--mode", "decode", "--model=m"]
        self.write(template_gen, graph)
        with pytest.raises(ValueError, match="--model=m differs"):
            template_gen.gen_json()

    def test_null_args(self, template_gen: AIDynamoKubernetesJsonGenStrategy) -> None:
        graph = copy.deepcopy(self.GRAPH)
        main = graph["spec"]["components"][1]["podTemplate"]["spec"]["containers"][1]
        main["args"] = None
        self.write(template_gen, graph)

        main["image"] = "worker:2"
        assert template_gen.gen_json() == graph

    def test_args_shared_through_yaml_alias(self, template_gen: AIDynamoKubernetesJsonGenStrategy) -> None:
        graph = copy.deepcopy(self.GRAPH)
        sidecar, main = graph["spec"]["components"][1]["podTemplate"]["spec"]["containers"]
        sidecar["args"] = main["args"]
        self.write(template_gen, graph)
        assert "args: *" in (template_gen.test_run.output_path / "template.yaml").read_text()

        main.update(image="worker:2", args=["--model", "new-model", "--mode", "decode"])
        assert sidecar["args"] == ["--model", "m", "--mode", "decode"]
        assert template_gen.gen_json() == graph

    def test_dgd_name(self, template_gen: AIDynamoKubernetesJsonGenStrategy) -> None:
        self.write(template_gen, self.GRAPH)
        cast(AIDynamoTestDefinition, template_gen.test_run.test).cmd_args.dgd_name = "other"

        assert template_gen.gen_json()["metadata"] == {"name": "other", "labels": {"team": "a"}}

    @pytest.mark.parametrize(
        "graph, error",
        [
            (["not", "a", "graph"], "must contain one"),
            ({**GRAPH, "apiVersion": "nvidia.com/v1alpha1"}, "must contain one"),
            ({**GRAPH, "kind": "Pod"}, "must contain one"),
            ({**GRAPH, "metadata": {"generateName": "graph-"}}, "no metadata.name"),
            ({**GRAPH, "spec": {"components": []}}, "no worker"),
            ({**GRAPH, "spec": {"components": [{"name": "decode", "type": "decode"}]}}, "no 'main' container"),
        ],
        ids=["not-a-mapping", "version", "kind", "name", "workers", "main-container"],
    )
    def test_invalid_template(self, template_gen: AIDynamoKubernetesJsonGenStrategy, graph: object, error: str) -> None:
        self.write(template_gen, graph)
        with pytest.raises(ValueError, match=error):
            template_gen.gen_json()

    @pytest.mark.parametrize("attribute, value", [("iterations", 2), ("step", 1)])
    def test_repeated_runs_are_rejected(
        self, template_gen: AIDynamoKubernetesJsonGenStrategy, attribute: str, value: int
    ) -> None:
        self.write(template_gen, self.GRAPH)
        setattr(template_gen.test_run, attribute, value)
        with pytest.raises(ValueError, match="neither iterations nor DSE"):
            template_gen.gen_json()

    @pytest.mark.parametrize("fields", [{"dgd_name": "graph"}, {"dgd_name": "Bad_Name", "dgd_template": "graph.yaml"}])
    def test_invalid_dgd_name(self, fields: dict[str, str]) -> None:
        with pytest.raises(ValidationError, match="dgd_name"):
            AIDynamoCmdArgs.model_validate({"docker_image_url": "worker:2", "dynamo": {}, **fields})

    def test_example(self, k8s_system: KubernetesSystem, base_tr: TestRun) -> None:
        base_tr.output_path.mkdir(parents=True)
        example = toml.loads(Path("conf/experimental/ai_dynamo/test/vllm_dgd.toml").read_text())
        base_tr.test = AIDynamoTestDefinition.model_validate(example)

        deployment = AIDynamoKubernetesJsonGenStrategy(k8s_system, base_tr).gen_json()

        # The TOML and the template name the same image and model, so rendering changes nothing.
        template = base_tr.test.cmd_args.dgd_template
        assert template is not None
        assert deployment == yaml.safe_load(template.read_text())
