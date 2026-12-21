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


import copy
import uuid
from typing import Any, Dict, cast

import yaml

from cloudai.core import JsonGenStrategy
from cloudai.systems.kubernetes.kubernetes_job import RUN_ID_LABEL

from .ai_dynamo_k8s import AIDynamoK8sCmdArgs, AIDynamoK8sTestDefinition


class AIDynamoK8sJsonGenStrategy(JsonGenStrategy):
    """Load a native DynamoGraphDeployment template and apply the test's overrides."""

    DEPLOYMENT_FILE_NAME = "deployment.yaml"
    MAIN_CONTAINER = "main"

    def gen_json(self) -> Dict[Any, Any]:
        deployment = self.render()

        with (self.test_run.output_path / self.DEPLOYMENT_FILE_NAME).open("w") as f:
            yaml.safe_dump(deployment, f)

        return deployment

    def render(self) -> dict[str, Any]:
        """Return what gen_json creates, without writing it (to check the GPU-hour cap before any create)."""
        tdef = cast(AIDynamoK8sTestDefinition, self.test_run.test)
        with tdef.cmd_args.dgd_template.open() as f:
            template = yaml.safe_load(f)
        return self.apply_overrides(template, tdef)

    def apply_overrides(self, template: dict[str, Any], tdef: AIDynamoK8sTestDefinition) -> dict[str, Any]:
        args = tdef.cmd_args
        if not isinstance(template, dict) or template.get("kind") != "DynamoGraphDeployment":
            raise ValueError("dgd_template must contain a DynamoGraphDeployment")
        api_version = template.get("apiVersion")
        if api_version not in ("nvidia.com/v1alpha1", "nvidia.com/v1beta1"):
            raise ValueError("dgd_template must use nvidia.com/v1alpha1 or nvidia.com/v1beta1")
        deployment = copy.deepcopy(template)
        deployment.setdefault("metadata", {})["name"] = args.dgd_name
        run_id = uuid.uuid4().hex
        deployment["metadata"]["labels"] = {**(deployment["metadata"].get("labels") or {}), RUN_ID_LABEL: run_id}

        components = deployment.get("spec", {}).get("components", [])
        names = {c.get("name") for c in components}
        if not components or None in names or len(names) != len(components):
            raise ValueError("DGD template must have at least one component and distinct component names")
        unknown = set(args.replicas) - names
        if unknown:
            raise ValueError(f"replicas set for components not in the template: {sorted(unknown)}")

        model_replaced = False
        for component in components:
            model_replaced = self._apply_component_overrides(component, args, run_id) or model_replaced

        if args.model is not None and not model_replaced:
            raise ValueError("No component in the DGD template has a '--model' argument to override")
        if args.router_mode is not None and not any(c.get("type") == "frontend" for c in components):
            raise ValueError("router_mode is set but the DGD template has no frontend component")
        return deployment

    def _apply_component_overrides(self, component: dict[str, Any], args: AIDynamoK8sCmdArgs, run_id: str) -> bool:
        pod_meta = component["podTemplate"].get("metadata") or {}
        component["podTemplate"]["metadata"] = pod_meta
        pod_meta["labels"] = {**(pod_meta.get("labels") or {}), RUN_ID_LABEL: run_id}
        if component.get("name") in args.replicas:
            component["replicas"] = args.replicas[component["name"]]

        frontend = component.get("type") == "frontend"
        if frontend and args.driver is None:
            self._require_aiperf_container(component, args.aiperf.container)
        router_mode = args.router_mode if frontend else None
        if not (args.image or args.model or args.extra_env or router_mode is not None):
            return False

        main = self._main_container(component)
        if args.image is not None:
            main["image"] = args.image
        model_replaced = args.model is not None and self._replace_model(main, args.model)
        if router_mode is not None:
            self._set_env(main, "DYN_ROUTER_MODE", router_mode)
        for name, value in args.extra_env.items():
            self._set_env(main, name, value)
        return model_replaced

    def _main_container(self, component: dict[str, Any]) -> dict[str, Any]:
        containers = component.get("podTemplate", {}).get("spec", {}).get("containers", [])
        for container in containers:
            if container.get("name") == self.MAIN_CONTAINER:
                return container
        raise ValueError(f"Component '{component.get('name')}' has no '{self.MAIN_CONTAINER}' container")

    @staticmethod
    def _require_aiperf_container(component: dict[str, Any], name: str) -> None:
        containers = component["podTemplate"].get("spec", {}).get("containers", [])
        if name not in {c.get("name") for c in containers}:
            raise ValueError(
                f"Frontend component '{component.get('name')}' has no '{name}' container for aiperf; "
                "add it to the DGD template (see the aiperf comment in the test TOML) or set cmd_args.aiperf.container"
            )

    @staticmethod
    def _replace_model(container: dict[str, Any], model: str) -> bool:
        container_args = container.get("args", [])
        replaced = False
        for i, arg in enumerate(container_args[:-1]):
            if arg == "--model":
                container_args[i + 1] = model
                replaced = True
        return replaced

    @staticmethod
    def _set_env(container: dict[str, Any], name: str, value: str) -> None:
        env = container.setdefault("env", [])
        for item in env:
            if item.get("name") == name:
                item.pop("valueFrom", None)
                item["value"] = value
                return
        env.append({"name": name, "value": value})
