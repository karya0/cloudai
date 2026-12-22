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

from pathlib import Path
from typing import Any, Dict, cast

import yaml

from cloudai.core import JsonGenStrategy
from cloudai.systems.kubernetes import KubernetesSystem

from .ai_dynamo import AIDynamoCmdArgs, AIDynamoTestDefinition, AIPerf, WorkerBaseArgs, WorkerConfig


class AIDynamoKubernetesJsonGenStrategy(JsonGenStrategy):
    """JSON generation strategy for AI Dynamo on Kubernetes systems."""

    DEPLOYMENT_FILE_NAME = "deployment.yaml"

    def gen_frontend_dict(self, cni_networks: list[str] | None = None) -> dict[str, Any]:
        system = cast(KubernetesSystem, self.system)
        tdef = cast(AIDynamoTestDefinition, self.test_run.test)
        cfg: dict[str, Any] = {
            "dynamoNamespace": system.default_namespace,
            "componentType": "frontend",
            "replicas": 1,
            "extraPodSpec": {
                "mainContainer": {
                    "image": tdef.cmd_args.docker_image_url,
                }
            },
        }
        if cni_networks is None:
            cfg["extraPodSpec"]["hostNetwork"] = True
        return cfg

    def gen_decode_dict(self, cni_networks: list[str] | None = None) -> dict[str, Any]:
        tdef = cast(AIDynamoTestDefinition, self.test_run.test)
        decode_worker = tdef.cmd_args.dynamo.decode_worker
        if not decode_worker.is_enabled:
            raise ValueError("Decode worker must be enabled for Kubernetes deployments.")
        assert decode_worker.cmd is not None

        decode_cfg = self._get_base_service_dict(cni_networks)
        decode_cfg["extraPodSpec"]["mainContainer"]["command"] = decode_worker.cmd.split()

        args = ["--model", tdef.cmd_args.dynamo.model]
        if tdef.cmd_args.dynamo.prefill_worker.is_enabled:
            decode_cfg["subComponentType"] = "decode-worker"
            args.append("--is-decode-worker")
        args.extend(self._args_from_worker_config(decode_worker))

        decode_cfg["extraPodSpec"]["mainContainer"]["args"] = args

        self._set_multinode_if_needed(decode_cfg, decode_worker)

        return decode_cfg

    def gen_prefill_dict(self, cni_networks: list[str] | None = None) -> dict[str, Any]:
        tdef = cast(AIDynamoTestDefinition, self.test_run.test)
        prefill_worker = tdef.cmd_args.dynamo.prefill_worker
        if not prefill_worker.is_enabled:
            raise ValueError("Prefill worker is disabled in the test definition.")
        assert prefill_worker.cmd is not None

        prefill_cfg = self._get_base_service_dict(cni_networks)
        prefill_cfg["subComponentType"] = "prefill"
        prefill_cfg["extraPodSpec"]["mainContainer"]["command"] = prefill_worker.cmd.split()

        prefill_cfg["extraPodSpec"]["mainContainer"]["args"] = [
            "--model",
            tdef.cmd_args.dynamo.model,
            "--is-prefill-worker",
            *self._args_from_worker_config(prefill_worker),
        ]

        self._set_multinode_if_needed(prefill_cfg, prefill_worker)

        return prefill_cfg

    def gen_json(self) -> Dict[Any, Any]:
        td = cast(AIDynamoTestDefinition, self.test_run.test)
        self._reject_unsupported_aiperf_options(td)
        if td.cmd_args.dgd_template is not None:
            deployment = self._render_dgd_template(td.cmd_args.dgd_template, td.cmd_args)
        else:
            deployment = self._gen_deployment(td)

        with (self.test_run.output_path / self.DEPLOYMENT_FILE_NAME).open("w") as f:
            yaml.safe_dump(deployment, f)

        return deployment

    @staticmethod
    def _reject_unsupported_aiperf_options(td: AIDynamoTestDefinition) -> None:
        args = td.cmd_args
        options: dict[str, Any] = {
            "aiperf_accuracy": args.aiperf_accuracy,
            "more than one benchmark in workloads": len(args.workloads_list) > 1,
        }
        if "aiperf.sh" in args.workloads_list:
            args.aiperf.command(args.aiperf_profile_args(args.aiperf, ""))  # Raises before the graph is created.
            options |= {
                "aiperf_phases": args.aiperf_phases,
                "aiperf.setup_cmd": args.aiperf.setup_cmd,
                'aiperf.args server-metrics = "auto"': args.aiperf.args.model_dump().get("server-metrics") == "auto",
            }
            for option in ("aiperf.report_name", "aiperf.artifact_dir_name", "success_marker", "failure_marker"):
                model, name = (args.aiperf if option.startswith("aiperf.") else td), option.removeprefix("aiperf.")
                default = (AIPerf if model is args.aiperf else AIDynamoTestDefinition).model_fields[name].default
                options[f"{option} other than {default!r} with AIPerf"] = getattr(model, name) != default
        if unsupported := [name for name, value in options.items() if value]:
            raise ValueError(f"Not supported on Kubernetes: {', '.join(unsupported)}")

    def _render_dgd_template(self, template: Path, args: AIDynamoCmdArgs) -> dict[str, Any]:  # noqa: C901
        """Load the template and set its name and, in every worker, the image and model; the rest is kept as is."""
        if self.test_run.iterations > 1 or self.test_run.step > 0:
            raise ValueError(
                "dgd_template supports neither iterations nor DSE: the previous graph may still hold the name."
            )

        deployment = yaml.safe_load(template.read_text())
        expected = {"apiVersion": "nvidia.com/v1beta1", "kind": "DynamoGraphDeployment"}
        if not isinstance(deployment, dict) or not expected.items() <= deployment.items():
            raise ValueError(f"{template} must contain one nvidia.com/v1beta1 DynamoGraphDeployment")

        metadata = deployment.setdefault("metadata", {})
        if args.dgd_name:
            metadata["name"] = args.dgd_name
        if not metadata.get("name"):
            raise ValueError(f"{template} has no metadata.name; set it or cmd_args.dgd_name")

        components = deployment.get("spec", {}).get("components", [])
        workers = [c for c in components if c.get("type") in {"worker", "prefill", "decode"}]
        if not workers:
            raise ValueError(f"{template} has no worker, prefill or decode component")
        for worker in workers:
            containers = worker.get("podTemplate", {}).get("spec", {}).get("containers", [])
            main = next((c for c in containers if c.get("name") == "main"), None)
            if main is None:
                raise ValueError(f"{template}: component {worker.get('name')!r} has no 'main' container")
            main["image"] = args.docker_image_url
            container_args = list(main.get("args") or [])  # A YAML alias can share the list with other containers.
            for i, arg in enumerate(container_args[:-1]):
                if arg == "--model":
                    container_args[i + 1] = args.dynamo.model
                    main["args"] = container_args
            # A separate served name or a $(VAR) reference can still match dynamo.model.
            if not any(str(arg).startswith("--served-model-name") for arg in container_args):
                for arg in map(str, container_args):
                    if arg.startswith("--model=") and "$(" not in arg and arg != f"--model={args.dynamo.model}":
                        raise ValueError(f"{template}: {arg} differs from dynamo.model = {args.dynamo.model}")

        return deployment

    def _gen_deployment(self, td: AIDynamoTestDefinition) -> dict[str, Any]:
        k8s_system = cast(KubernetesSystem, self.system)
        cni_networks = k8s_system.resolve_cni_networks()

        deployment = {
            "apiVersion": "nvidia.com/v1alpha1",
            "kind": "DynamoGraphDeployment",
            "metadata": {"name": k8s_system.default_namespace},
            "spec": {
                "services": {
                    "frontend": self.gen_frontend_dict(cni_networks),
                    "decode": self.gen_decode_dict(cni_networks),
                },
            },
        }
        if td.cmd_args.dynamo.prefill_worker.is_enabled:
            deployment["spec"]["services"]["prefill"] = self.gen_prefill_dict(cni_networks)

        return deployment

    def _get_base_service_dict(self, cni_networks: list[str] | None) -> dict[str, Any]:
        system = cast(KubernetesSystem, self.system)
        tdef = cast(AIDynamoTestDefinition, self.test_run.test)
        cfg: dict[str, Any] = {
            "dynamoNamespace": system.default_namespace,
            "componentType": "worker",
            "replicas": 1,
            "resources": {"limits": {"gpu": f"{system.gpus_per_node}"}},
            "extraPodSpec": {
                "mainContainer": {
                    "image": tdef.cmd_args.docker_image_url,
                    "workingDir": tdef.cmd_args.dynamo.workspace_path,
                }
            },
        }
        if cni_networks is not None:
            nic_resources = {f"nvidia.com/{net.split('/', 1)[1]}": "1" for net in cni_networks}
            cfg["extraPodMetadata"] = {"annotations": {"k8s.v1.cni.cncf.io/networks": ",".join(cni_networks)}}
            cfg["resources"]["requests"] = {"custom": nic_resources}
            cfg["resources"]["limits"]["custom"] = nic_resources
        else:
            cfg["extraPodSpec"]["hostNetwork"] = True
        return cfg

    def _to_dynamo_arg(self, arg_name: str) -> str:
        return "--" + arg_name.replace("_", "-")

    def _dynamo_args_dict(self, model: WorkerBaseArgs) -> dict:
        return model.model_dump(exclude={"num_nodes", "extra_args", "nodes"}, exclude_none=True)

    def _args_from_worker_config(self, worker: WorkerConfig) -> list[str]:
        args = []
        for arg, value in self._dynamo_args_dict(worker.args).items():
            args.extend([self._to_dynamo_arg(arg), str(value)])
        if worker.extra_args:
            args.append(f"{worker.extra_args}")
        return args

    def _set_multinode_if_needed(self, cfg: dict[str, Any], worker: WorkerConfig) -> None:
        if cast(int, worker.num_nodes) > 1:
            cfg["multinode"] = {"nodeCount": worker.num_nodes}
