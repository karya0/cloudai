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
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
import yaml

from cloudai.core import TestRun, TestScenarioParser
from cloudai.systems.kubernetes import KubernetesSystem
from cloudai.systems.kubernetes.kubernetes_job import RUN_ID_LABEL
from cloudai.workloads.ai_dynamo_k8s import (
    AIDynamoK8sCmdArgs,
    AIDynamoK8sJsonGenStrategy,
    AIDynamoK8sTestDefinition,
)
from cloudai.workloads.ai_dynamo_k8s import ai_dynamo_k8s as ai_dynamo_k8s_module
from cloudai.workloads.ai_dynamo_k8s.ai_dynamo_k8s import aiperf_run_problem

TEMPLATE = Path("tests/workloads/ai_dynamo_k8s/dgd_with_aiperf.yaml")
SCENARIOS = Path("conf/experimental/ai_dynamo_k8s/test_scenario")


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


@pytest.mark.parametrize(
    ("scenario_name", "template_name", "driver", "graph_name", "workers"),
    [
        ("dram_guard_one_loss", "standalone-guard", "dram_guard", "dram-guard-poc", {"worker": 1}),
        ("gaas_handoff", "gaas_handoff", "gaas", "gaas-handoff", {"VllmWorkerA": 1, "VllmWorkerB": 0}),
    ],
)
def test_native_driver_example_scenario_renders_graph(
    k8s_system: KubernetesSystem,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario_name: str,
    template_name: str,
    driver: str,
    graph_name: str,
    workers: dict[str, int],
) -> None:
    scenario_path = (SCENARIOS / f"{scenario_name}.toml").resolve()
    monkeypatch.chdir(tmp_path)
    template_path = Path("local") / f"{template_name}.yaml"
    template_path.parent.mkdir()
    template = {
        "apiVersion": "nvidia.com/v1beta1",
        "kind": "DynamoGraphDeployment",
        "metadata": {"name": "template-graph"},
        "spec": {
            "components": [
                {
                    "name": name,
                    "type": "frontend" if name == "Frontend" else "worker",
                    "replicas": replicas,
                    "podTemplate": {
                        "metadata": {"labels": {"app": name}},
                        "spec": {"containers": [{"name": "main", "image": "example.com/dynamo:test"}]},
                    },
                }
                for name, replicas in {"Frontend": 1, **workers}.items()
            ]
        },
    }
    template_path.write_text(yaml.safe_dump(template))

    scenario = TestScenarioParser(scenario_path, k8s_system, {}, {}).parse()
    tr = scenario.test_runs[0]
    assert isinstance(tr.test, AIDynamoK8sTestDefinition)
    assert tr.test.cmd_args.driver == driver
    tr.output_path = tmp_path / "output"
    deployment = json_gen_for(k8s_system, tr, tr.test).gen_json()

    strip_run_id(deployment)
    template["metadata"]["name"] = graph_name
    assert deployment == template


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


GOOD = {"request_count": {"unit": "requests", "avg": 50}}


def write_export(tr: TestRun, data: dict | str) -> Path:
    artifacts = tr.output_path / "aiperf_artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    path = artifacts / "profile_export_aiperf.json"
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return path


def write_run(out: Path, data: dict | str = GOOD, report: str = "aiperf_report.csv") -> None:
    """A complete aiperf run as the copy-back leaves it: the export and the top-level report."""
    artifacts = out / "aiperf_artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "profile_export_aiperf.json").write_text(data if isinstance(data, str) else json.dumps(data))
    (out / report).write_text("Metric,avg\nRequest Count,50\n")


def test_was_run_successful_needs_marker_and_clean_run(base_tr: TestRun) -> None:
    tdef = make_tdef()
    base_tr.test = tdef
    out = base_tr.output_path
    write_run(out)
    assert not tdef.was_run_successful(base_tr).is_successful, "no marker"
    (out / "elsewhere.txt").touch()
    (out / tdef.success_marker).symlink_to(out / "elsewhere.txt")
    assert not tdef.was_run_successful(base_tr).is_successful, "a symlinked marker"
    (out / tdef.success_marker).unlink()
    (out / tdef.success_marker).touch()
    assert tdef.was_run_successful(base_tr).is_successful
    write_export(base_tr, {"request_count": {"avg": 1}, "error_request_count": {"avg": 49}})
    assert not tdef.was_run_successful(base_tr).is_successful
    write_export(base_tr, "not json")
    assert not tdef.was_run_successful(base_tr).is_successful


@pytest.mark.parametrize("kind", ["file", "dangling symlink"])
def test_was_run_successful_fails_after_a_refusal(base_tr: TestRun, kind: str) -> None:
    tdef = make_tdef()
    base_tr.test = tdef
    out = base_tr.output_path
    write_run(out)
    (out / tdef.success_marker).touch()
    if kind == "file":
        (out / "aiperf-refused.txt").touch()
    else:
        (out / "aiperf-refused.txt").symlink_to(out / "missing")
    result = tdef.was_run_successful(base_tr)
    assert not result.is_successful and "refused" in result.error_message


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


def test_was_run_successful_has_no_csv_fallback(base_tr: TestRun) -> None:
    tdef = make_tdef()
    base_tr.test = tdef
    out = base_tr.output_path
    (out / "aiperf_artifacts").mkdir(parents=True)
    (out / "aiperf_artifacts" / "profile_export_aiperf.csv").write_text("Metric,avg\n")
    (out / "aiperf_report.csv").write_text("Metric,avg\n")
    (out / tdef.success_marker).touch()
    result = tdef.was_run_successful(base_tr)
    assert not result.is_successful and "profile_export_aiperf.json" in result.error_message


@pytest.mark.parametrize(
    "data,problem",
    [
        (GOOD, None),
        ({**GOOD, "error_request_count": {"avg": 0}}, None),
        ({**GOOD, "error_summary": []}, None),
        ("not json", "not valid JSON"),
        ("[1]", "not a JSON object"),
        ({}, "no successful requests"),
        ({"request_count": 5}, "no successful requests"),
        ({"request_count": {"avg": True}}, "no successful requests"),
        ({"request_count": {"avg": "5"}}, "no successful requests"),
        ({"request_count": {"avg": float("inf")}}, "malformed request_count"),
        ({"request_count": {"avg": 0}}, "no successful requests"),
        ({**GOOD, "error_request_count": None}, "malformed"),
        ({**GOOD, "error_request_count": 0}, "malformed"),
        ({**GOOD, "error_request_count": {}}, "malformed"),
        ({**GOOD, "error_request_count": {"avg": -1}}, "malformed"),
        ({**GOOD, "error_request_count": {"avg": float("nan")}}, "malformed"),
        ({**GOOD, "error_request_count": {"avg": False}}, "malformed"),
        ({**GOOD, "error_request_count": {"avg": 1}}, "failed requests"),
        ({**GOOD, "error_summary": None}, "failed requests"),
        ({**GOOD, "error_summary": [{"count": 1}]}, "failed requests"),
        ({**GOOD, "error_summary": "boom"}, "failed requests"),
        ({"request_count": {"avg": 10**310}}, "malformed request_count"),
        ({**GOOD, "error_request_count": {"avg": 10**310}}, "malformed"),
    ],
)
def test_aiperf_run_problem_export_content(tmp_path: Path, data: dict | str, problem: str | None) -> None:
    write_run(tmp_path, data)
    found = aiperf_run_problem(tmp_path, "aiperf_report.csv")
    assert found is None if problem is None else (found is not None and problem in found)


def test_aiperf_run_problem_deeply_nested_export_is_a_problem(tmp_path: Path) -> None:
    write_run(tmp_path, GOOD)
    (tmp_path / "aiperf_artifacts" / "profile_export_aiperf.json").write_text("[" * 10000 + "]" * 10000)
    found = aiperf_run_problem(tmp_path, "aiperf_report.csv")
    assert found is not None


def test_aiperf_run_problem_recursion_error_is_a_problem(tmp_path: Path) -> None:
    write_run(tmp_path, GOOD)
    with patch("json.loads", side_effect=RecursionError):
        found = aiperf_run_problem(tmp_path, "aiperf_report.csv")
    assert found is not None and "not valid JSON" in found


def test_aiperf_run_problem_is_total(tmp_path: Path) -> None:
    write_run(tmp_path, GOOD)
    with patch("cloudai.workloads.ai_dynamo_k8s.ai_dynamo_k8s._avg", side_effect=KeyError("x")):
        assert aiperf_run_problem(tmp_path, "aiperf_report.csv") == "export validation error: KeyError"


def _artifacts_symlink(out: Path) -> None:
    (out / "aiperf_artifacts").rename(out / "real")
    (out / "aiperf_artifacts").symlink_to(out / "real")


def _export_symlink(out: Path) -> None:
    export = out / "aiperf_artifacts" / "profile_export_aiperf.json"
    export.rename(out / "real.json")
    export.symlink_to(out / "real.json")


def _export_dir(out: Path) -> None:
    export = out / "aiperf_artifacts" / "profile_export_aiperf.json"
    export.unlink()
    export.mkdir()


def _report_symlink(out: Path) -> None:
    (out / "aiperf_report.csv").rename(out / "real.csv")
    (out / "aiperf_report.csv").symlink_to(out / "real.csv")


@pytest.mark.parametrize(
    "mutate,problem",
    [
        (lambda out: (out / "aiperf_report.csv").unlink(), "aiperf_report.csv is not a non-empty regular file"),
        (lambda out: (out / "aiperf_report.csv").write_text(""), "aiperf_report.csv is not a non-empty regular"),
        (_report_symlink, "aiperf_report.csv is not a non-empty regular file"),
        (_artifacts_symlink, "aiperf_artifacts is not a directory"),
        (_export_symlink, "profile_export_aiperf.json is not a regular file"),
        (_export_dir, "profile_export_aiperf.json is not a regular file"),
    ],
)
def test_aiperf_run_problem_file_types(tmp_path: Path, mutate: Callable[[Path], Any], problem: str) -> None:
    write_run(tmp_path)
    assert aiperf_run_problem(tmp_path, "aiperf_report.csv") is None
    mutate(tmp_path)
    found = aiperf_run_problem(tmp_path, "aiperf_report.csv")
    assert found is not None and problem in found


def test_aiperf_run_problem_without_artifacts(tmp_path: Path) -> None:
    (tmp_path / "aiperf_report.csv").write_text("x")
    assert "aiperf_artifacts is not a directory" in (aiperf_run_problem(tmp_path, "aiperf_report.csv") or "")


@pytest.mark.parametrize(
    "name",
    [
        "../outside.csv",
        "/abs/report.csv",
        "a/b.csv",
        ".hidden.csv",
        "-x.csv",
        "a..b.csv",
        "a.csv\n",
        "aiperf.log\n",
        "",
        "aiperf_artifacts",
        "AIPERF.LOG",
        "aiperf-refused.txt",
        "decode_pod.log",
        "Prefill_Pod.log",
        "frontend_pod.log",
    ],
)
def test_report_name_must_be_a_plain_unreserved_name(name: str) -> None:
    with pytest.raises(ValueError, match="report-name"):
        make_tdef(aiperf={"report-name": name})


def make_tdef_with_marker(marker: str, report: str = "aiperf_report.csv") -> AIDynamoK8sTestDefinition:
    return AIDynamoK8sTestDefinition(
        name="dgd",
        description="d",
        test_template_name="AIDynamoK8s",
        cmd_args=make_tdef(aiperf={"report-name": report}).cmd_args,
        success_marker=marker,
    )


@pytest.mark.parametrize(
    "marker", ["../m.txt", "a/m.txt", ".m", "m.txt\n", "aiperf_report.csv", "AIPERF_REPORT.CSV", "aiperf.log"]
)
def test_success_marker_is_plain_and_distinct_from_report(marker: str) -> None:
    with pytest.raises(ValueError, match="success_marker"):
        make_tdef_with_marker(marker)
    assert make_tdef_with_marker("done.txt").success_marker == "done.txt"


@pytest.mark.parametrize("dangling", [False, True])
def test_wrapper_refuses_existing_artifact_dir(tmp_path: Path, dangling: bool) -> None:
    script = Path(ai_dynamo_k8s_module.__file__).with_name("aiperf_k8s.sh")
    artifacts = tmp_path / "aiperf_artifacts"
    if dangling:
        artifacts.symlink_to(tmp_path / "missing")
    else:
        artifacts.mkdir()
        (artifacts / "earlier.csv").write_text("earlier")
    before = sorted(p.name for p in tmp_path.iterdir())
    args = ["bash", str(script), "--result-dir", str(tmp_path), "--model", "m", "--cmd", "true", "--"]
    result = subprocess.run(args, capture_output=True, text=True, timeout=30)
    assert result.returncode == 1
    assert "ERROR" in result.stderr and "already exists" in result.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert dangling or (artifacts / "earlier.csv").read_text() == "earlier"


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
