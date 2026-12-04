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
import json
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from cloudai.core import TestRun
from cloudai.systems.kubernetes import KubernetesSystem
from cloudai.systems.kubernetes.kubernetes_job import RUN_ID_LABEL
from cloudai.workloads.ai_dynamo_k8s import (
    AIDynamoK8sCmdArgs,
    AIDynamoK8sJsonGenStrategy,
    AIDynamoK8sTestDefinition,
)

TEMPLATE = Path("tests/workloads/ai_dynamo_k8s/dgd_with_aiperf.yaml")


def make_tdef(**overrides: Any) -> AIDynamoK8sTestDefinition:
    cmd_args = {
        "dgd_template": TEMPLATE,
        "dgd_name": "my-graph",
        "image": "registry.example/dynamo/vllm-runtime@sha256:abc",
        "model": "Org/Model-7B",
        **overrides,
    }
    return AIDynamoK8sTestDefinition(
        name="dgd",
        description="d",
        test_template_name="AIDynamoK8s",
        cmd_args=AIDynamoK8sCmdArgs.model_validate(cmd_args),
    )


@pytest.fixture
def template() -> dict:
    with TEMPLATE.open() as f:
        return yaml.safe_load(f)


def json_gen_for(k8s_system: KubernetesSystem, base_tr: TestRun, tdef: AIDynamoK8sTestDefinition):
    base_tr.test = tdef
    base_tr.output_path.mkdir(parents=True, exist_ok=True)
    return AIDynamoK8sJsonGenStrategy(k8s_system, base_tr)


def components(deployment: dict) -> dict[str, dict]:
    return {c["name"]: c for c in deployment["spec"]["components"]}


def main_container(component: dict) -> dict:
    return next(c for c in component["podTemplate"]["spec"]["containers"] if c["name"] == "main")


def strip_run_id(deployment: dict) -> str:
    """Remove the per-run label everywhere it must be stamped and return its value."""
    run_id = deployment["metadata"]["labels"].pop(RUN_ID_LABEL)
    if not deployment["metadata"]["labels"]:
        del deployment["metadata"]["labels"]
    for comp in deployment["spec"]["components"]:
        assert comp["podTemplate"]["metadata"]["labels"].pop(RUN_ID_LABEL) == run_id
        if not comp["podTemplate"]["metadata"]["labels"]:
            del comp["podTemplate"]["metadata"]["labels"]
        if not comp["podTemplate"]["metadata"]:
            del comp["podTemplate"]["metadata"]
    return run_id


def test_run_id_label_on_dgd_and_every_pod_template(k8s_system: KubernetesSystem, base_tr: TestRun) -> None:
    gen = json_gen_for(k8s_system, base_tr, make_tdef())
    first, second = gen.gen_json(), gen.gen_json()
    run_id = first["metadata"]["labels"][RUN_ID_LABEL]
    assert len(run_id) == 32 and int(run_id, 16) >= 0
    assert first["spec"]["components"]
    for comp in first["spec"]["components"]:
        assert comp["podTemplate"]["metadata"]["labels"][RUN_ID_LABEL] == run_id
    assert second["metadata"]["labels"][RUN_ID_LABEL] != run_id


def test_golden_only_overrides_change(k8s_system: KubernetesSystem, base_tr: TestRun, template: dict) -> None:
    tdef = make_tdef(replicas={"decode": 3, "prefill": 1}, router_mode="round-robin", extra_env={"FOO": "bar"})
    deployment = json_gen_for(k8s_system, base_tr, tdef).gen_json()

    expected = copy.deepcopy(template)
    expected["metadata"]["name"] = "my-graph"
    comps = components(expected)
    for comp in comps.values():
        main = main_container(comp)
        main["image"] = tdef.cmd_args.image
        main.setdefault("env", []).append({"name": "FOO", "value": "bar"})
    main_container(comps["Frontend"])["env"][0]["value"] = "round-robin"
    for name in ("decode", "prefill"):
        main_container(comps[name])["args"][1] = "Org/Model-7B"
    comps["decode"]["replicas"] = 3
    comps["prefill"]["replicas"] = 1

    strip_run_id(deployment)
    assert deployment == expected
    assert deployment["apiVersion"] == "nvidia.com/v1beta1"
    assert template == yaml.safe_load(TEMPLATE.read_text()), "template must not be mutated"


def test_identity_when_overrides_match_template(k8s_system: KubernetesSystem, base_tr: TestRun, template: dict) -> None:
    tdef = make_tdef(
        dgd_name=template["metadata"]["name"],
        image="nvcr.io/nvidia/ai-dynamo/vllm-runtime:my-tag",
        model="Qwen/Qwen3-0.6B",
        router_mode="kv",
    )
    deployment = json_gen_for(k8s_system, base_tr, tdef).gen_json()
    strip_run_id(deployment)
    assert deployment == template


def test_frontend_gets_router_mode(k8s_system: KubernetesSystem, base_tr: TestRun) -> None:
    deployment = json_gen_for(k8s_system, base_tr, make_tdef(router_mode="random")).gen_json()

    comps = components(deployment)
    frontend_env = main_container(comps["Frontend"])["env"]
    assert [e for e in frontend_env if e["name"] == "DYN_ROUTER_MODE"] == [
        {"name": "DYN_ROUTER_MODE", "value": "random"}
    ]
    for name in ("decode", "prefill"):
        assert "env" not in main_container(comps[name])


def test_router_mode_unset_keeps_template(k8s_system: KubernetesSystem, base_tr: TestRun, template: dict) -> None:
    deployment = json_gen_for(k8s_system, base_tr, make_tdef()).gen_json()
    assert (
        main_container(components(deployment)["Frontend"])["env"]
        == main_container(components(template)["Frontend"])["env"]
    )


def test_unknown_replicas_component_raises(k8s_system: KubernetesSystem, base_tr: TestRun) -> None:
    with pytest.raises(ValueError, match="not in the template"):
        json_gen_for(k8s_system, base_tr, make_tdef(replicas={"nope": 1})).gen_json()


def test_gen_json_writes_deployment_yaml(k8s_system: KubernetesSystem, base_tr: TestRun) -> None:
    json_gen = json_gen_for(k8s_system, base_tr, make_tdef())
    deployment = json_gen.gen_json()
    written = yaml.safe_load((base_tr.output_path / json_gen.DEPLOYMENT_FILE_NAME).read_text())
    assert written == deployment
    assert "namespace" not in deployment["metadata"]


@pytest.mark.parametrize("name", ["Bad_Name", "-lead", "a" * 64])
def test_invalid_dgd_name_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="dgd_name"):
        make_tdef(dgd_name=name)


def write_export(tr: TestRun, data: dict | str) -> Path:
    artifacts = tr.output_path / "aiperf_artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    path = artifacts / "profile_export_aiperf.json"
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return path


def test_was_run_successful_needs_marker_and_clean_json(base_tr: TestRun) -> None:
    tdef = make_tdef()
    base_tr.test = tdef
    base_tr.output_path.mkdir(parents=True, exist_ok=True)
    write_export(base_tr, {"request_count": {"avg": 50}})
    assert not tdef.was_run_successful(base_tr).is_successful, "no marker"
    (base_tr.output_path / tdef.success_marker).touch()
    assert tdef.was_run_successful(base_tr).is_successful
    write_export(base_tr, {"request_count": {"avg": 1}, "error_request_count": {"avg": 49}})
    assert not tdef.was_run_successful(base_tr).is_successful
    write_export(base_tr, "{}")
    assert not tdef.was_run_successful(base_tr).is_successful
    write_export(base_tr, "not json")
    assert not tdef.was_run_successful(base_tr).is_successful


def test_was_run_successful_directory_at_json_path_is_not_absent(base_tr: TestRun) -> None:
    tdef = make_tdef()
    base_tr.test = tdef
    artifacts = base_tr.output_path / "aiperf_artifacts"
    (artifacts / "profile_export_aiperf.json").mkdir(parents=True)
    (artifacts / "profile_export_aiperf.csv").touch()
    (base_tr.output_path / tdef.success_marker).touch()
    assert not tdef.was_run_successful(base_tr).is_successful


@pytest.mark.parametrize("key", ["model=other", "--url=x", "artifact_dir=/x", "streaming"])
def test_aiperf_args_reject_wrapper_flags_with_inline_value(key: str) -> None:
    with pytest.raises(ValueError, match="set by the wrapper"):
        make_tdef(aiperf={"args": {key: True}})


def test_was_run_successful_csv_is_only_a_fallback(base_tr: TestRun) -> None:
    tdef = make_tdef()
    base_tr.test = tdef
    artifacts = base_tr.output_path / "aiperf_artifacts"
    artifacts.mkdir(parents=True)
    (base_tr.output_path / tdef.success_marker).touch()
    assert not tdef.was_run_successful(base_tr).is_successful
    (artifacts / "profile_export_aiperf.csv").touch()
    assert tdef.was_run_successful(base_tr).is_successful
    write_export(base_tr, {"request_count": {"avg": 0}})
    assert not tdef.was_run_successful(base_tr).is_successful, "an invalid JSON beats the CSV"


def test_aiperf_model_defaults_and_installables() -> None:
    tdef = make_tdef(aiperf={"report-name": "r.csv", "args": {"concurrency": 2}})
    aiperf = tdef.cmd_args.aiperf
    assert (aiperf.cmd, aiperf.container, aiperf.report_name) == ("aiperf profile", "aiperf", "r.csv")
    assert aiperf.timeout == 600
    assert aiperf.args == {"concurrency": 2}
    assert aiperf.script.src.parts[-2:] == ("ai_dynamo_k8s", "aiperf_k8s.sh")
    assert aiperf.script.src.is_file()
    assert aiperf.script in tdef.installables
    with pytest.raises(ValueError):
        make_tdef(genai_perf={})


def test_aiperf_timeout_is_configurable() -> None:
    assert make_tdef(aiperf={"timeout": 30}).cmd_args.aiperf.timeout == 30
    with pytest.raises(ValueError):
        make_tdef(aiperf={"timeout": 0})


def test_non_default_endpoint_is_rejected() -> None:
    assert make_tdef(endpoint="v1/chat/completions").cmd_args.endpoint == "v1/chat/completions"
    with pytest.raises(ValueError, match="hardcodes --endpoint-type chat"):
        make_tdef(endpoint="v1/completions")


@pytest.mark.parametrize("key", ["model", "url", "artifact-dir", "endpoint-type", "streaming", "no-server-metrics"])
def test_args_duplicating_wrapper_flags_are_rejected(key: str) -> None:
    with pytest.raises(ValueError, match="set by the wrapper"):
        make_tdef(aiperf={"args": {key: "x"}})
    with pytest.raises(ValueError, match="set by the wrapper"):
        make_tdef(aiperf={"args": {key.replace("-", "_"): "x"}})


def test_frontend_without_aiperf_container_fails_before_deploy(
    k8s_system: KubernetesSystem, base_tr: TestRun, template: dict
) -> None:
    gen = json_gen_for(k8s_system, base_tr, make_tdef())
    tdef = cast(AIDynamoK8sTestDefinition, gen.test_run.test)
    frontend = components(template)["Frontend"]
    frontend["podTemplate"]["spec"]["containers"] = [main_container(frontend)]
    with pytest.raises(ValueError, match="no 'aiperf' container"):
        gen.apply_overrides(template, tdef)


def test_upstream_example_template_has_no_aiperf_container_and_is_rejected(
    k8s_system: KubernetesSystem, base_tr: TestRun
) -> None:
    upstream = Path("conf/experimental/ai_dynamo_k8s/dgd/vllm_disagg_router.yaml")
    gen = json_gen_for(k8s_system, base_tr, make_tdef(dgd_template=upstream))
    with pytest.raises(ValueError, match="no 'aiperf' container"):
        gen.gen_json()


def test_null_labels_in_template_metadata_are_treated_as_empty(
    k8s_system: KubernetesSystem, base_tr: TestRun, template: dict
) -> None:
    template["metadata"]["labels"] = None
    for comp in template["spec"]["components"]:
        comp["podTemplate"].setdefault("metadata", {})["labels"] = None
    gen = json_gen_for(k8s_system, base_tr, make_tdef())
    out = gen.apply_overrides(template, cast(AIDynamoK8sTestDefinition, gen.test_run.test))
    run_id = out["metadata"]["labels"][RUN_ID_LABEL]
    for comp in out["spec"]["components"]:
        assert comp["podTemplate"]["metadata"]["labels"] == {RUN_ID_LABEL: run_id}


def test_null_pod_template_metadata_is_treated_as_empty(
    k8s_system: KubernetesSystem, base_tr: TestRun, template: dict
) -> None:
    for comp in template["spec"]["components"]:
        comp["podTemplate"]["metadata"] = None
    gen = json_gen_for(k8s_system, base_tr, make_tdef())
    out = gen.apply_overrides(template, cast(AIDynamoK8sTestDefinition, gen.test_run.test))
    for comp in out["spec"]["components"]:
        assert RUN_ID_LABEL in comp["podTemplate"]["metadata"]["labels"]
