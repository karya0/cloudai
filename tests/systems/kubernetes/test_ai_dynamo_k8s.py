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


import argparse
import inspect
import json
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from subprocess import CalledProcessError, TimeoutExpired
from typing import Any, cast
from unittest.mock import MagicMock, Mock, patch

import pytest
import urllib3
from kubernetes import client
from pydantic import BaseModel, ConfigDict

from cloudai.cli.cli import handle_dry_run_and_run
from cloudai.core import JobStatusResult, TestRun, TestScenario, TestScenarioParser
from cloudai.handlers import _reap_owned_jobs, execute_experiment
from cloudai.systems.kubernetes import KubernetesRunner, KubernetesSystem, dgd_runs
from cloudai.systems.kubernetes.kubernetes_job import RUN_ID_LABEL, KubernetesJob
from cloudai.systems.kubernetes.kubernetes_system import (
    CLEANUP_REQUEST_TIMEOUT,
    DGD_NAME_LABEL,
    DRIVER_CLEANUP_TIMEOUT,
    DgdCleanupError,
    api_clients,
    delete_dgd_by_uid,
    read_dgd,
)
from cloudai.workloads.ai_dynamo_k8s import AIDynamoK8sCmdArgs, AIDynamoK8sTestDefinition
from cloudai.workloads.ai_dynamo_k8s import ai_dynamo_k8s as ai_dynamo_k8s_module
from cloudai.workloads.ai_dynamo_k8s.ai_dynamo_k8s import AIDynamoK8sAIPerf
from cloudai.workloads.ai_dynamo_k8s.drivers import dram_guard
from cloudai.workloads.ai_dynamo_k8s.drivers.base import DriverContext

TEMPLATE = Path("tests/workloads/ai_dynamo_k8s/dgd_with_aiperf.yaml")
UID = "0f1e2d3c-0000-1111-2222-333344445555"
CREATED_AT = "2026-12-01T10:00:00Z"
RUN_ID = "0123456789abcdef0123456789abcdef"
SELECTOR = f"{DGD_NAME_LABEL}=my-graph,{RUN_ID_LABEL}={RUN_ID}"


def approve(out: Path, run_name: str) -> Path:
    """A bound approval for scenario run_name in out, replacing any earlier one."""
    (out / "gpu-approval.json").unlink(missing_ok=True)
    return dgd_runs.write_approval(
        output_dir=out,
        run_name=run_name,
        gpu_count=8,
        hard_stop_gpu_hours=8.0,
        approved_by="test",
        decision_reference="test",
    )


@pytest.fixture(autouse=True)
def gpu_approval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An approval that fits every owned run here (k8s_system.output_path is tmp_path / 'output')."""
    approval = approve(tmp_path / "output", "s")
    monkeypatch.setattr("cloudai.systems.kubernetes.kubernetes_system.COPY_RETRY_DELAYS", (0, 0, 0))
    return approval


@pytest.fixture
def owned_tr(base_tr: TestRun) -> TestRun:
    base_tr.time_limit = "30m"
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
        run_id=RUN_ID,
    )


@pytest.fixture
def legacy_job(base_tr: TestRun) -> KubernetesJob:
    return KubernetesJob(test_run=base_tr, id="ns", name="ns", kind="dynamographdeployment")


def created_response(name: str | None = "my-graph", **metadata: Any) -> dict:
    return {
        "apiVersion": "nvidia.com/v1beta1",
        "kind": "DynamoGraphDeployment",
        "metadata": {
            "name": name,
            "namespace": "test-namespace",
            "uid": UID,
            "creationTimestamp": CREATED_AT,
            "labels": {RUN_ID_LABEL: RUN_ID},
            **metadata,
        },
        "spec": {"components": []},
    }


def answer_create(**request: Any) -> dict:
    """As the API server does, answer a create with the labels of the request."""
    return created_response(labels=request["body"]["metadata"]["labels"])


def dgd_spec(name: str = "my-graph", api_version: str = "nvidia.com/v1beta1") -> dict:
    return {
        "apiVersion": api_version,
        "kind": "DynamoGraphDeployment",
        "metadata": {"name": name, "labels": {RUN_ID_LABEL: RUN_ID}},
        "spec": {},
    }


GOOD_EXPORT = {"request_count": {"unit": "requests", "avg": 50}}


def tree(root: Path) -> dict[str, str]:
    """Every entry under root, symlinks not followed: a link's target, 'dir', or a file's text."""
    snapshot: dict[str, str] = {}
    for dirpath, dirs, files in os.walk(root):
        for name in dirs + files:
            path = Path(dirpath) / name
            key = str(path.relative_to(root))
            if path.is_symlink():
                snapshot[key] = f"-> {os.readlink(path)}"
            else:
                snapshot[key] = "dir" if path.is_dir() else path.read_text()
    return snapshot


def marker_of(job: KubernetesJob) -> Path:
    return job.test_run.output_path / cast(AIDynamoK8sTestDefinition, job.test_run.test).success_marker


def fake_kubectl(
    job: KubernetesJob,
    export: dict | None,
    run_rc: int = 0,
    run_err: str = "",
    cp_rc: int = 0,
    run_exc: Exception | None = None,
    manifest: str | None = None,
) -> Callable[..., Mock]:
    """
    subprocess.run stand-in: the copy-back of the results dir writes `export` as the aiperf JSON.

    The in-pod listing (find | wc -c) reports the copied files' sizes unless `manifest` overrides it.
    """
    report = "Metric,avg\nRequest Count,50\n"

    def run(cmd: list[str], **kwargs: Any) -> Mock:
        if cmd[1] == "cp" and cmd[-1] == str(job.test_run.output_path):
            if cp_rc == 0 and export is not None:
                artifacts = job.test_run.output_path / "aiperf_artifacts"
                artifacts.mkdir(exist_ok=True)
                (artifacts / "profile_export_aiperf.json").write_text(json.dumps(export))
                (job.test_run.output_path / "aiperf_report.csv").write_text(report)
            return Mock(stdout="", stderr="cp failed" if cp_rc else "", returncode=cp_rc)
        if "exec" in cmd and any("wc -c" in part for part in cmd):
            listing = manifest
            if listing is None:
                size = len(json.dumps(export or {}))
                listing = f"{size:>6} ./aiperf_artifacts/profile_export_aiperf.json\n"
                listing += f"{len(report):>6} ./aiperf_report.csv\n"
                listing += f"{size + len(report):>6} total\n"
            return Mock(stdout=listing, stderr="", returncode=0)
        if "/bin/bash" in cmd and run_exc is not None:
            raise run_exc
        if "/bin/bash" in cmd:
            return Mock(stdout="out", stderr=run_err, returncode=run_rc)
        return Mock(stdout="", stderr="", returncode=0)

    return run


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
            patch.object(
                api, "create_namespaced_custom_object", side_effect=client.ApiException(status=status)
            ) as mock_create,
            patch.object(api, "get_namespaced_custom_object", side_effect=client.ApiException(status=404)),
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
        ):
            expected = RuntimeError if status == 409 else client.ApiException
            with pytest.raises(expected):
                k8s_system.create_owned_dgd(dgd_spec())

        mock_create.assert_called_once()  # create-only: a refused create is never retried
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
            k8s_system.create_owned_dgd(dgd_spec(), timeout=0, on_created=Mock())

        assert mock_delete.call_args.kwargs["body"].preconditions.uid == UID

    @pytest.mark.parametrize("run_id", [RUN_ID, "someone-else"])
    @pytest.mark.parametrize(
        "response",
        [
            None,
            {"kind": "DynamoGraphDeployment"},
            created_response(uid=None),
            created_response(uid=""),
            created_response(uid="other-uid", name=None),
            created_response(uid="other-uid", namespace=None),
            created_response(uid="other-uid", namespace="other-namespace"),
            created_response(uid="other-uid", labels=None),
            created_response(uid="other-uid", name="other-graph", labels={RUN_ID_LABEL: "other-run"}),
            created_response(uid="other-uid", name="other-graph"),
            created_response(uid="other-uid", labels={RUN_ID_LABEL: "other-run"}),
            "<html>",
            {"metadata": ["bad"]},
            created_response(uid="other-uid", labels=["bad"]),
        ],
        ids=[
            "none",
            "no-metadata",
            "no-uid",
            "empty-uid",
            "no-name",
            "no-namespace",
            "other-namespace",
            "no-labels",
            "another-graph",
            "other-name-only",
            "other-run-only",
            "not-an-object",
            "metadata-not-an-object",
            "labels-not-an-object",
        ],
    )
    def test_malformed_create_response_deletes_only_our_graph_by_uid(
        self, k8s_system: KubernetesSystem, response: Any, run_id: str
    ) -> None:
        api = k8s_system.custom_objects_api
        existing = created_response()
        existing["metadata"]["labels"] = {RUN_ID_LABEL: run_id}
        persisted: list[dict] = []
        with (
            patch.object(api, "create_namespaced_custom_object", return_value=response),
            patch.object(api, "get_namespaced_custom_object", return_value=existing),
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            pytest.raises(RuntimeError, match="does not identify this run's graph"),
        ):
            k8s_system.create_owned_dgd(dgd_spec(), on_created=persisted.append)
        ours = run_id == RUN_ID
        assert persisted == ([existing] if ours else [])
        assert [c.kwargs["body"].preconditions.uid for c in mock_delete.call_args_list] == ([UID] if ours else [])

    @pytest.mark.parametrize(
        "exc",
        [
            client.ApiException(status=502),
            client.ApiException(status=504),
            TimeoutError("lost"),
            OSError("reset"),
        ],
    )
    def test_lost_create_response_with_our_run_id_deletes_by_uid(
        self, k8s_system: KubernetesSystem, exc: Exception
    ) -> None:
        api = k8s_system.custom_objects_api
        existing = created_response()
        existing["metadata"]["labels"] = {RUN_ID_LABEL: RUN_ID}
        persisted: list[dict] = []
        with (
            patch.object(api, "create_namespaced_custom_object", side_effect=exc),
            patch.object(api, "get_namespaced_custom_object", return_value=existing),
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            pytest.raises(type(exc)),
        ):
            k8s_system.create_owned_dgd(dgd_spec(), on_created=persisted.append)
        assert persisted == [existing]
        assert mock_delete.call_args.kwargs["body"].preconditions.uid == UID

    def test_lost_create_response_with_other_run_id_deletes_nothing(self, k8s_system: KubernetesSystem) -> None:
        api = k8s_system.custom_objects_api
        existing = created_response()
        existing["metadata"]["labels"] = {RUN_ID_LABEL: "someone-else"}
        with (
            patch.object(api, "create_namespaced_custom_object", side_effect=TimeoutError("lost")),
            patch.object(api, "get_namespaced_custom_object", return_value=existing),
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            pytest.raises(TimeoutError),
        ):
            k8s_system.create_owned_dgd(dgd_spec(), on_created=Mock())
        mock_delete.assert_not_called()
        assert k8s_system._unknown_create is None  # known: the graph is not ours

    @pytest.mark.parametrize(
        "existing",
        [
            created_response(name=None),
            created_response(name="other-graph"),
            created_response(namespace=None),
            created_response(namespace="other-namespace"),
            created_response(uid=None),
            created_response(labels=None),
            created_response(labels=["bad"]),
            {"metadata": ["bad"]},
            "<html>",
        ],
        ids=[
            "no-name",
            "other-name",
            "no-namespace",
            "other-namespace",
            "no-uid",
            "no-labels",
            "labels-not-an-object",
            "metadata-not-an-object",
            "not-an-object",
        ],
    )
    def test_unidentified_read_back_is_unknown(self, k8s_system: KubernetesSystem, existing: Any) -> None:
        api = k8s_system.custom_objects_api
        on_created = Mock()
        with (
            patch.object(api, "create_namespaced_custom_object", side_effect=TimeoutError("lost")),
            patch.object(api, "get_namespaced_custom_object", return_value=existing),
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            pytest.raises(TimeoutError, match="lost"),
        ):
            k8s_system.create_owned_dgd(dgd_spec(), on_created=on_created)
        on_created.assert_not_called()
        mock_delete.assert_not_called()
        assert "state is unknown" in (k8s_system._unknown_create or "")

    def test_lost_create_response_with_absent_dgd_deletes_nothing(self, k8s_system: KubernetesSystem) -> None:
        api = k8s_system.custom_objects_api
        with (
            patch.object(api, "create_namespaced_custom_object", side_effect=TimeoutError("lost")),
            patch.object(api, "get_namespaced_custom_object", side_effect=client.ApiException(status=404)),
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            patch("cloudai.systems.kubernetes.kubernetes_system.time.sleep"),
            pytest.raises(TimeoutError),
        ):
            k8s_system.create_owned_dgd(dgd_spec())
        mock_delete.assert_not_called()

    @pytest.mark.parametrize(
        "missing",
        [
            client.ApiException(status=404),
            client.ApiException(status=502),
            urllib3.exceptions.MaxRetryError(cast(Any, None), "/"),
            ConnectionResetError("reset"),
        ],
        ids=["404", "502", "network", "raw-reset"],
    )
    def test_lost_create_response_appearing_on_third_get_is_adopted_and_deleted(
        self, k8s_system: KubernetesSystem, missing: Exception
    ) -> None:
        api = k8s_system.custom_objects_api
        existing = created_response()
        existing["metadata"]["labels"] = {RUN_ID_LABEL: RUN_ID}
        persisted: list[dict] = []
        with (
            patch.object(api, "create_namespaced_custom_object", side_effect=TimeoutError("lost")),
            patch.object(api, "get_namespaced_custom_object", side_effect=[missing, missing, existing]) as mock_get,
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            patch("cloudai.systems.kubernetes.kubernetes_system.time.sleep") as mock_sleep,
            pytest.raises(TimeoutError),
        ):
            k8s_system.create_owned_dgd(dgd_spec(), on_created=persisted.append)
        assert mock_get.call_count == 3
        assert mock_sleep.call_count == 2
        assert persisted == [existing]
        mock_delete.assert_called_once()
        assert mock_delete.call_args.kwargs["body"].preconditions.uid == UID

    def test_lost_create_response_never_seen_logs_an_error_and_deletes_nothing(
        self, k8s_system: KubernetesSystem, caplog: pytest.LogCaptureFixture
    ) -> None:
        api = k8s_system.custom_objects_api
        with (
            patch.object(api, "create_namespaced_custom_object", side_effect=TimeoutError("lost")),
            patch.object(api, "get_namespaced_custom_object", side_effect=client.ApiException(status=404)) as mock_get,
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            patch("cloudai.systems.kubernetes.kubernetes_system.time.sleep"),
            pytest.raises(TimeoutError),
        ):
            k8s_system.create_owned_dgd(dgd_spec())
        assert mock_get.call_count > 1
        mock_delete.assert_not_called()
        errors = [r for r in caplog.records if r.levelname == "ERROR"]
        assert errors
        text = errors[-1].getMessage()
        assert "my-graph" in text and "test-namespace" in text and RUN_ID in text
        assert f"get dgd -n test-namespace -l {RUN_ID_LABEL}={RUN_ID}" in text

    def test_lost_create_on_created_failure_skips_delete_and_reraises_original(
        self, k8s_system: KubernetesSystem
    ) -> None:
        api = k8s_system.custom_objects_api
        existing = created_response()
        existing["metadata"]["labels"] = {RUN_ID_LABEL: RUN_ID}
        with (
            patch.object(api, "create_namespaced_custom_object", side_effect=TimeoutError("lost")),
            patch.object(api, "get_namespaced_custom_object", return_value=existing),
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            pytest.raises(TimeoutError, match="lost"),
        ):
            k8s_system.create_owned_dgd(dgd_spec(), on_created=Mock(side_effect=OSError("disk")))
        mock_delete.assert_not_called()

    def test_lost_create_get_timeouts_count_as_not_seen_and_end_at_deadline(self, k8s_system: KubernetesSystem) -> None:
        api = k8s_system.custom_objects_api
        clock = iter(range(0, 1000, 25))
        with (
            patch.object(api, "create_namespaced_custom_object", side_effect=TimeoutError("lost")),
            patch.object(api, "get_namespaced_custom_object", side_effect=TimeoutError("stalled")) as mock_get,
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            patch("cloudai.systems.kubernetes.kubernetes_system.time.sleep"),
            patch("cloudai.systems.kubernetes.kubernetes_system.time.monotonic", side_effect=lambda: next(clock)),
            pytest.raises(TimeoutError, match="lost"),
        ):
            k8s_system.create_owned_dgd(dgd_spec())
        assert mock_get.call_count == 1
        assert all(c.kwargs["_request_timeout"] == (5, 5) for c in mock_get.call_args_list)
        mock_delete.assert_not_called()

    def test_lost_create_poll_clamps_last_get_timeout_to_remaining_budget(self, k8s_system: KubernetesSystem) -> None:
        api = k8s_system.custom_objects_api
        # deadline = 0 + 60; each GET then costs 1s of clock after its remaining check
        clock = iter([0, 0, 50, 56, 56, 61, 100])
        with (
            patch.object(api, "create_namespaced_custom_object", side_effect=TimeoutError("lost")),
            patch.object(api, "get_namespaced_custom_object", side_effect=TimeoutError("stalled")) as mock_get,
            patch.object(api, "delete_namespaced_custom_object"),
            patch("cloudai.systems.kubernetes.kubernetes_system.time.sleep") as mock_sleep,
            patch("cloudai.systems.kubernetes.kubernetes_system.time.monotonic", side_effect=lambda: next(clock)),
            pytest.raises(TimeoutError, match="lost"),
        ):
            k8s_system.create_owned_dgd(dgd_spec())
        assert [c.kwargs["_request_timeout"] for c in mock_get.call_args_list] == [(5, 5), (2, 2)]
        assert [c.args[0] for c in mock_sleep.call_args_list] == [3, 3]

    def test_lost_create_response_get_failure_logs_and_reraises_original(
        self, k8s_system: KubernetesSystem, caplog: pytest.LogCaptureFixture
    ) -> None:
        api = k8s_system.custom_objects_api
        with (
            patch.object(api, "create_namespaced_custom_object", side_effect=TimeoutError("lost")),
            patch.object(api, "get_namespaced_custom_object", side_effect=client.ApiException(status=403)),
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            pytest.raises(TimeoutError),
        ):
            k8s_system.create_owned_dgd(dgd_spec())
        mock_delete.assert_not_called()
        assert RUN_ID in caplog.text
        assert "my-graph" in caplog.text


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
        ["kubectl", "delete", "dgd", "test-namespace", "-n", "test-namespace"],
        capture_output=True,
        text=True,
        errors="replace",
    )
    assert c.call_args.kwargs["version"] == "v1alpha1"


class TestDeleteOwnedDgd:
    def test_uses_uid_precondition(self, k8s_system: KubernetesSystem, owned_job: KubernetesJob) -> None:
        created = created_response()
        created["metadata"]["labels"] = {RUN_ID_LABEL: RUN_ID}
        api = k8s_system.custom_objects_api
        with (
            patch("subprocess.run") as mock_run,
            patch.object(api, "get_namespaced_custom_object", side_effect=[created, client.ApiException(status=404)]),
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            patch.object(
                k8s_system.core_v1, "list_namespaced_pod", return_value=client.V1PodList(items=[])
            ) as mock_pods,
        ):
            k8s_system.delete_owned_dgd(owned_job)

        mock_run.assert_not_called()
        kwargs = mock_delete.call_args.kwargs
        assert kwargs["name"] == "my-graph"
        assert kwargs["version"] == "v1beta1"
        assert kwargs["namespace"] == "test-namespace"
        assert kwargs["body"] == client.V1DeleteOptions(preconditions=client.V1Preconditions(uid=UID))
        assert kwargs["_request_timeout"] == CLEANUP_REQUEST_TIMEOUT
        assert mock_pods.call_args.kwargs["label_selector"] == SELECTOR
        assert owned_job.cleanup_verified

    def test_delete_conflict_raises(self, k8s_system: KubernetesSystem, owned_job: KubernetesJob) -> None:
        created = created_response()
        created["metadata"]["labels"] = {RUN_ID_LABEL: RUN_ID}
        api = k8s_system.custom_objects_api
        with (
            patch.object(api, "get_namespaced_custom_object", return_value=created),
            patch.object(
                api, "delete_namespaced_custom_object", side_effect=client.ApiException(status=409)
            ) as mock_delete,
            pytest.raises(DgdCleanupError) as error,
        ):
            k8s_system.delete_owned_dgd(owned_job)
        assert isinstance(error.value.__cause__, client.ApiException)
        assert error.value.__cause__.status == 409
        mock_delete.assert_called_once()
        assert not owned_job.cleanup_verified

    def test_mismatched_run_id_refuses_delete(self, k8s_system: KubernetesSystem, owned_job: KubernetesJob) -> None:
        created = created_response()
        created["metadata"]["labels"] = {RUN_ID_LABEL: "another-run"}
        api = k8s_system.custom_objects_api
        with (
            patch.object(api, "get_namespaced_custom_object", return_value=created),
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            pytest.raises(RuntimeError, match="no longer matches"),
        ):
            k8s_system.delete_owned_dgd(owned_job)
        mock_delete.assert_not_called()

    def test_without_uid_deletes_nothing(self, k8s_system: KubernetesSystem, owned_job: KubernetesJob) -> None:
        owned_job.uid = None
        with (
            patch("subprocess.run") as mock_run,
            patch.object(k8s_system.custom_objects_api, "delete_namespaced_custom_object") as mock_delete,
            pytest.raises(RuntimeError, match="no recorded UID"),
        ):
            k8s_system.delete_owned_dgd(owned_job)
        mock_run.assert_not_called()
        mock_delete.assert_not_called()

    def test_kill_uses_uid_delete(self, k8s_system: KubernetesSystem, owned_job: KubernetesJob) -> None:
        with (
            patch.object(KubernetesSystem, "collect_driver_logs"),
            patch.object(KubernetesSystem, "delete_owned_dgd") as mock_owned,
            patch.object(KubernetesSystem, "delete_job") as mock_by_name,
        ):
            k8s_system.kill(owned_job)
        mock_owned.assert_called_once_with(owned_job)
        mock_by_name.assert_not_called()

    def test_kill_legacy_deletes_by_name(self, k8s_system: KubernetesSystem, legacy_job: KubernetesJob) -> None:
        with (
            patch.object(KubernetesSystem, "store_logs_for_job"),
            patch.object(KubernetesSystem, "delete_owned_dgd") as mock_owned,
            patch.object(KubernetesSystem, "delete_job") as mock_by_name,
        ):
            k8s_system.kill(legacy_job)
        mock_owned.assert_not_called()
        mock_by_name.assert_called_once_with("ns", "dynamographdeployment")

    def test_kill_legacy_log_error_matches_upstream(
        self, k8s_system: KubernetesSystem, legacy_job: KubernetesJob
    ) -> None:
        with (
            patch.object(KubernetesSystem, "store_logs_for_job", side_effect=OSError("disk")),
            patch.object(KubernetesSystem, "delete_job") as mock_by_name,
            pytest.raises(OSError),
        ):
            k8s_system.kill(legacy_job)
        mock_by_name.assert_not_called()


class TestGraphScopedPods:
    def test_role_lookup_scoped(self, k8s_system: KubernetesSystem) -> None:
        pod = Mock()
        pod.metadata.labels = {"nvidia.com/dynamo-component-type": "frontend"}
        pod.metadata.name = "my-graph-frontend-abc"
        with patch.object(k8s_system.core_v1, "list_namespaced_pod", return_value=Mock(items=[pod])) as mock_list:
            assert k8s_system._get_dynamo_pod_by_role("frontend", selector=SELECTOR) == "my-graph-frontend-abc"
        mock_list.assert_called_once_with(namespace="test-namespace", label_selector=SELECTOR)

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
            SELECTOR,
        ]

    def test_readiness_legacy_unscoped(self, k8s_system: KubernetesSystem, legacy_job: KubernetesJob) -> None:
        with patch(
            "subprocess.run", return_value=Mock(stdout="NAME READY STATUS\nns-a 1/1 Running", returncode=0)
        ) as r:
            assert k8s_system.are_vllm_pods_ready(legacy_job)
        assert r.call_args.args[0] == ["kubectl", "get", "pods", "-n", "test-namespace"]

    def test_status_uses_job_api_version(self, k8s_system: KubernetesSystem, owned_job: KubernetesJob) -> None:
        with (
            patch.object(KubernetesSystem, "are_vllm_pods_ready", return_value=False),
            patch.object(k8s_system.custom_objects_api, "get_namespaced_custom_object", return_value={}) as mock_get,
        ):
            assert k8s_system._is_dynamo_graph_deployment_running(owned_job)
        assert mock_get.call_args.kwargs["version"] == "v1beta1"
        assert mock_get.call_args.kwargs["name"] == "my-graph"

    def test_aiperf_targets_the_aiperf_container(self, k8s_system: KubernetesSystem, owned_job: KubernetesJob) -> None:
        tdef = cast(AIDynamoK8sTestDefinition, owned_job.test_run.test)
        tdef.cmd_args.aiperf.args = {
            "concurrency": 2,
            "tokenizer-revision": "abc",
            "verbose": True,
            "off": False,
            "random-seed": 0,
        }
        with (
            patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", return_value="fe") as mock_role,
            patch("subprocess.run", return_value=Mock(stdout="", stderr="", returncode=0)) as mock_run,
        ):
            k8s_system._run_aiperf(owned_job)
        mock_role.assert_called_once_with(role="frontend", selector=SELECTOR)
        # The empty in-pod listing never verifies the copy, so cp_out is retried after these four calls.
        mkdir, cp_in, run, cp_out = (c.args[0] for c in mock_run.call_args_list[:4])
        assert mkdir == [
            "kubectl",
            "exec",
            "-n",
            "test-namespace",
            "fe",
            "-c",
            "aiperf",
            "--",
            "/bin/sh",
            "-c",
            "mkdir -p /tmp/cloudai && mkdir /tmp/cloudai/aiperf",
        ]
        assert cp_in == [
            "kubectl",
            "cp",
            "-c",
            "aiperf",
            str(tdef.cmd_args.aiperf.script.installed_path),
            "test-namespace/fe:/tmp/cloudai/aiperf.sh",
        ]
        assert run[: run.index("--") + 1] == ["kubectl", "exec", "-n", "test-namespace", "fe", "-c", "aiperf", "--"]
        wrapper = run[run.index("--") + 1 :]
        assert wrapper[:4] == ["/bin/bash", "/tmp/cloudai/aiperf.sh", "--result-dir", "/tmp/cloudai/aiperf"]
        assert wrapper[wrapper.index("--cmd") + 1] == "aiperf"
        assert wrapper[wrapper.index("--report-name") + 1] == "aiperf_report.csv"
        assert wrapper[wrapper.index("--") + 1 :] == [
            "--concurrency",
            "2",
            "--tokenizer-revision",
            "abc",
            "--verbose",
            "--random-seed",
            "0",
        ]
        assert cp_out == [
            "kubectl",
            "cp",
            "-c",
            "aiperf",
            "test-namespace/fe:/tmp/cloudai/aiperf",
            str(owned_job.test_run.output_path),
        ]

    @pytest.mark.parametrize("export", [GOOD_EXPORT, None])
    def test_aiperf_success_needs_a_clean_export(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, export: dict | None
    ) -> None:
        with (
            patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", return_value="fe"),
            patch("subprocess.run", side_effect=fake_kubectl(owned_job, export=export)),
        ):
            k8s_system._run_aiperf(owned_job)
        assert marker_of(owned_job).is_file() == (export is not None)
        assert (owned_job.test_run.output_path / "aiperf.log").exists()

    @pytest.mark.parametrize(
        "export,reason",
        [
            ({"request_count": {"avg": 1}, "error_request_count": {"avg": 49}}, "failed requests"),
            ({"request_count": {"avg": 0}}, "no successful requests"),
            ({"request_throughput": {"avg": 1}}, "no successful requests"),
            ({"request_count": {"avg": 5}, "error_summary": [{"count": 1}]}, "failed requests"),
            ({"request_count": {"avg": float("nan")}}, "malformed request_count"),
            (
                {"request_count": {"avg": float("inf")}, "error_request_count": {"avg": float("nan")}},
                "malformed request_count",
            ),
            ({"request_count": {"avg": 5}, "error_request_count": {"avg": "49"}}, "malformed error_request_count"),
            ({"request_count": {"avg": 5}, "error_request_count": None}, "malformed error_request_count"),
            ({"request_count": {"avg": 5}, "error_request_count": {"avg": -1}}, "malformed error_request_count"),
        ],
    )
    def test_aiperf_partial_or_empty_run_withholds_marker(
        self,
        k8s_system: KubernetesSystem,
        owned_job: KubernetesJob,
        caplog: pytest.LogCaptureFixture,
        export: dict,
        reason: str,
    ) -> None:
        with (
            patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", return_value="fe"),
            patch("subprocess.run", side_effect=fake_kubectl(owned_job, export=export)),
            caplog.at_level("ERROR"),
        ):
            k8s_system._run_aiperf(owned_job)
        assert not os.path.lexists(marker_of(owned_job))
        assert reason in caplog.text

    @pytest.mark.parametrize("name", ["aiperf_artifacts", "aiperf_report.csv", "success-marker.txt", "aiperf.log"])
    @pytest.mark.parametrize("kind", ["populated dir", "file", "symlink to dir", "dangling symlink"])
    def test_aiperf_refuses_over_earlier_results(
        self,
        k8s_system: KubernetesSystem,
        owned_job: KubernetesJob,
        caplog: pytest.LogCaptureFixture,
        name: str,
        kind: str,
    ) -> None:
        out = owned_job.test_run.output_path
        target = out / name
        if kind == "populated dir":
            target.mkdir()
            (target / "profile_export_aiperf.json").write_text(json.dumps(GOOD_EXPORT))
        elif kind == "file":
            target.write_text("earlier")
        elif kind == "symlink to dir":
            (out / "elsewhere").mkdir()
            (out / "elsewhere" / "kept.txt").write_text("kept")
            target.symlink_to(out / "elsewhere")
        else:
            target.symlink_to(out / "missing")
        before = tree(out)
        with (
            patch.object(KubernetesSystem, "_get_dynamo_pod_by_role") as mock_role,
            patch("subprocess.run") as mock_run,
            caplog.at_level("ERROR"),
        ):
            k8s_system._run_aiperf(owned_job)
        assert mock_run.call_count == 0 and mock_role.call_count == 0
        assert "refusing to run aiperf" in caplog.text
        after = tree(out)
        assert after.pop("aiperf-refused.txt") == ""
        assert after == before

    @pytest.mark.parametrize("absolute", [False, True])
    def test_aiperf_cleanup_never_deletes_outside_output(
        self,
        k8s_system: KubernetesSystem,
        owned_job: KubernetesJob,
        caplog: pytest.LogCaptureFixture,
        absolute: bool,
    ) -> None:
        tdef = cast(AIDynamoK8sTestDefinition, owned_job.test_run.test)
        outside = (owned_job.test_run.output_path / "../outside.csv").resolve()
        outside.write_text("keep")
        name = str(outside) if absolute else "../outside.csv"
        with pytest.raises(ValueError, match="report-name"):
            AIDynamoK8sAIPerf.model_validate({"report-name": name})
        tdef.cmd_args.aiperf.report_name = name  # assignment skips validation: the run must still refuse
        with (
            patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", return_value="fe"),
            patch("subprocess.run", side_effect=fake_kubectl(owned_job, export=GOOD_EXPORT)) as mock_run,
            caplog.at_level("ERROR"),
        ):
            k8s_system._run_aiperf(owned_job)
        assert outside.read_text() == "keep"
        assert mock_run.call_count == 0
        assert "refusing to run aiperf" in caplog.text
        assert not os.path.lexists(marker_of(owned_job))

    def test_aiperf_code_paths_never_delete(self) -> None:
        assert not hasattr(KubernetesSystem, "_clean_aiperf_outputs")
        sources = [
            inspect.getsource(getattr(KubernetesSystem, m))
            for m in ("_run_aiperf", "_exec_aiperf", "_copy_aiperf_results")
        ]
        sources.append(inspect.getsource(ai_dynamo_k8s_module))
        sources.append(Path(ai_dynamo_k8s_module.__file__).with_name("aiperf_k8s.sh").read_text())
        for source in sources:
            for word in ("rmtree", "unlink", "rmdir", "rm -r", "os.remove"):
                assert word not in source

    def test_aiperf_refusal_record_does_not_follow_symlink(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, caplog: pytest.LogCaptureFixture, tmp_path: Path
    ) -> None:
        out = owned_job.test_run.output_path
        (out / "aiperf.log").write_text("earlier")
        outside = tmp_path / "outside-target.txt"
        outside.write_text("keep")
        (out / "aiperf-refused.txt").symlink_to(outside)
        with (
            patch.object(KubernetesSystem, "_get_dynamo_pod_by_role") as mock_role,
            patch("subprocess.run") as mock_run,
            caplog.at_level("ERROR"),
        ):
            k8s_system._run_aiperf(owned_job)
        assert outside.read_text() == "keep"
        assert mock_run.call_count == 0 and mock_role.call_count == 0
        assert "refusing to run aiperf" in caplog.text and "Cannot record the aiperf refusal" in caplog.text

    def test_aiperf_prepare_oserror_logs_and_has_no_marker(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, caplog: pytest.LogCaptureFixture
    ) -> None:
        with (
            patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", return_value="fe"),
            patch("subprocess.run", side_effect=FileNotFoundError("kubectl")),
            caplog.at_level("ERROR"),
        ):
            k8s_system._run_aiperf(owned_job)
        assert "Cannot prepare the aiperf container" in caplog.text
        assert not os.path.lexists(marker_of(owned_job))

    def test_aiperf_copy_back_oserror_logs_and_has_no_marker(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, caplog: pytest.LogCaptureFixture
    ) -> None:
        with (
            patch("subprocess.run", side_effect=FileNotFoundError("kubectl")),
            caplog.at_level("ERROR"),
        ):
            k8s_system._copy_aiperf_results(owned_job, "fe", "/tmp/cloudai/aiperf")
        assert "Error copying results" in caplog.text
        assert not os.path.lexists(marker_of(owned_job))

    def test_aiperf_copy_back_timeout_has_no_marker(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob
    ) -> None:
        with patch("subprocess.run", side_effect=TimeoutExpired("copy results", 120)) as mock_run:
            k8s_system._copy_aiperf_results(owned_job, "fe", "/tmp/cloudai/aiperf")
        assert mock_run.call_args.kwargs["timeout"] == 120
        assert not os.path.lexists(marker_of(owned_job))

    def test_aiperf_copy_back_decode_error_logs_and_has_no_marker(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, caplog: pytest.LogCaptureFixture
    ) -> None:
        err = UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")
        with patch("subprocess.run", side_effect=err), caplog.at_level("ERROR"):
            k8s_system._copy_aiperf_results(owned_job, "fe", "/tmp/cloudai/aiperf")
        assert "Error copying results" in caplog.text
        assert not os.path.lexists(marker_of(owned_job))

    def test_aiperf_failed_copy_back_logs_and_has_no_marker(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, caplog: pytest.LogCaptureFixture
    ) -> None:
        with (
            patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", return_value="fe"),
            patch("subprocess.run", side_effect=fake_kubectl(owned_job, export=GOOD_EXPORT, cp_rc=1)),
            caplog.at_level("ERROR"),
        ):
            k8s_system._run_aiperf(owned_job)
        assert "Error copying results" in caplog.text
        assert not os.path.lexists(marker_of(owned_job))

    def test_aiperf_copy_back_retries_until_verified(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, caplog: pytest.LogCaptureFixture
    ) -> None:
        inner = fake_kubectl(owned_job, export=GOOD_EXPORT)
        cp_calls: list[int] = []

        def run(cmd: list[str], **kwargs: Any) -> Mock:
            if cmd[1] == "cp" and cmd[-1] == str(owned_job.test_run.output_path):
                cp_calls.append(1)
                if len(cp_calls) == 1:
                    return Mock(stdout="", stderr="connection reset by peer", returncode=1)
            return inner(cmd, **kwargs)

        with (
            patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", return_value="fe"),
            patch("subprocess.run", side_effect=run),
            caplog.at_level("ERROR"),
        ):
            k8s_system._run_aiperf(owned_job)
        assert len(cp_calls) == 2 and "connection reset by peer" in caplog.text
        assert os.path.lexists(marker_of(owned_job))

    @pytest.mark.parametrize("manifest", ["", "     0 total\n", "999999 ./aiperf_report.csv\n"])
    def test_aiperf_unverified_copy_has_no_marker(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, caplog: pytest.LogCaptureFixture, manifest: str
    ) -> None:
        with (
            patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", return_value="fe"),
            patch("subprocess.run", side_effect=fake_kubectl(owned_job, export=GOOD_EXPORT, manifest=manifest)),
            caplog.at_level("ERROR"),
        ):
            k8s_system._run_aiperf(owned_job)
        assert "not copied back verifiably" in caplog.text
        assert not os.path.lexists(marker_of(owned_job))

    def test_aiperf_nonzero_exit_is_logged_and_copies_back_but_no_marker(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, caplog: pytest.LogCaptureFixture
    ) -> None:
        with (
            patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", return_value="fe"),
            patch(
                "subprocess.run", side_effect=fake_kubectl(owned_job, export=GOOD_EXPORT, run_rc=3, run_err="boom")
            ) as mock_run,
            caplog.at_level("ERROR"),
        ):
            k8s_system._run_aiperf(owned_job)
        assert "code 3" in caplog.text and "boom" in caplog.text
        assert mock_run.call_args_list[-1].args[0][1] == "cp"
        assert (owned_job.test_run.output_path / "aiperf_artifacts").exists()
        assert not os.path.lexists(marker_of(owned_job))

    def test_aiperf_exec_exception_is_logged_and_has_no_marker(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, caplog: pytest.LogCaptureFixture
    ) -> None:
        with (
            patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", return_value="fe"),
            patch(
                "subprocess.run",
                side_effect=fake_kubectl(owned_job, export=GOOD_EXPORT, run_exc=RuntimeError("exec broke")),
            ),
            caplog.at_level("ERROR"),
        ):
            k8s_system._run_aiperf(owned_job)
        assert "Error executing aiperf command" in caplog.text and "exec broke" in caplog.text
        assert not os.path.lexists(marker_of(owned_job))

    def test_aiperf_timeout_is_configurable_killed_and_logged(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, caplog: pytest.LogCaptureFixture
    ) -> None:
        tdef = cast(AIDynamoK8sTestDefinition, owned_job.test_run.test)
        assert tdef.cmd_args.aiperf.timeout == 600
        tdef.cmd_args.aiperf.timeout = 42
        with (
            patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", return_value="fe"),
            patch(
                "subprocess.run",
                side_effect=fake_kubectl(owned_job, export=GOOD_EXPORT, run_exc=TimeoutExpired("k", 42)),
            ) as mock_run,
            caplog.at_level("ERROR"),
        ):
            k8s_system._run_aiperf(owned_job)
        calls = [c for c in mock_run.call_args_list]
        assert calls[2].kwargs["timeout"] == 42
        assert calls[3].args[0][-3:] == ["pkill", "-f", "aiperf"]
        assert calls[4].args[0][1] == "cp"
        assert "timed out after 42s" in caplog.text
        assert not os.path.lexists(marker_of(owned_job))

    @pytest.mark.parametrize("rc", [0, 1, 127])
    def test_aiperf_timeout_logs_stderr_and_every_pkill_rc(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, caplog: pytest.LogCaptureFixture, rc: int
    ) -> None:
        inner = fake_kubectl(owned_job, export=GOOD_EXPORT, run_exc=TimeoutExpired("k", 5, stderr=b"slow tokenizer"))

        def run(cmd: list[str], **kwargs: Any) -> Mock:
            if "pkill" in cmd:
                return Mock(stdout="", stderr="pkill: not found" if rc == 127 else "", returncode=rc)
            return inner(cmd, **kwargs)

        with (
            patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", return_value="fe"),
            patch("subprocess.run", side_effect=run),
            caplog.at_level("ERROR"),
        ):
            k8s_system._run_aiperf(owned_job)
        assert "slow tokenizer" in caplog.text
        assert f"pkill -f aiperf in pod 'fe' exited with code {rc}" in caplog.text
        assert ("may still be running" in caplog.text) == (rc != 0)
        assert not os.path.lexists(marker_of(owned_job))

    @pytest.mark.parametrize(
        "stderr", ["no such container", "mkdir: can't create directory '/tmp/cloudai/aiperf': File exists"]
    )
    def test_aiperf_prepare_failure_is_logged_not_raised(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, caplog: pytest.LogCaptureFixture, stderr: str
    ) -> None:
        err = CalledProcessError(1, "kubectl", stderr=stderr)
        with (
            patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", return_value="fe"),
            patch("subprocess.run", side_effect=err) as mock_run,
            caplog.at_level("ERROR"),
        ):
            k8s_system._run_aiperf(owned_job)
        assert mock_run.call_count == 1
        assert stderr in caplog.text
        assert not os.path.lexists(marker_of(owned_job))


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
        kwargs = mock_load.call_args.kwargs
        assert kwargs["config_file"] == str(k8s_system.kube_config_path.resolve())
        assert kwargs["context"] == "test-context"
        assert kwargs["client_configuration"] is system.core_v1.api_client.configuration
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
    k8s_system.kube_context = "test-context"
    return KubernetesRunner(mode="run", system=k8s_system, test_scenario=scenario, output_path=tmp_path / "scenario")


class TestRunner:
    def test_submit_records_uid_and_created_dgd(
        self, runner: KubernetesRunner, k8s_system: KubernetesSystem, owned_tr: TestRun
    ) -> None:
        def fake_create(spec: dict, on_created: Callable[[dict], None]) -> dict:
            on_created(created_response())
            return created_response()

        with patch.object(KubernetesSystem, "create_owned_dgd", side_effect=fake_create) as mock_create:
            job = runner._submit_test(owned_tr)
        assert mock_create.call_args.args[0]["metadata"]["name"] == "my-graph"
        assert job.uid == UID
        assert job.name == "my-graph"
        assert job.api_version == "nvidia.com/v1beta1"
        assert job.run_id == mock_create.call_args.args[0]["metadata"]["labels"][RUN_ID_LABEL]
        assert json.loads((owned_tr.output_path / "created-dgd.json").read_text()) == created_response()

    def test_completion_deletes_by_uid(self, runner: KubernetesRunner, owned_job: KubernetesJob) -> None:
        with (
            patch.object(KubernetesSystem, "delete_owned_dgd") as mock_owned,
            patch.object(KubernetesSystem, "_delete_dynamo_graph_deployment") as mock_by_name,
        ):
            runner.on_job_completion(owned_job)
        mock_owned.assert_called_once_with(owned_job)
        mock_by_name.assert_not_called()

    def test_dry_run_completion_touches_nothing(self, runner: KubernetesRunner, owned_job: KubernetesJob) -> None:
        runner.mode = "dry-run"
        with (
            patch("subprocess.run") as mock_run,
            patch.object(KubernetesSystem, "delete_owned_dgd") as mock_owned,
            patch.object(KubernetesSystem, "_delete_dynamo_graph_deployment") as mock_by_name,
        ):
            runner.on_job_completion(owned_job)
        mock_run.assert_not_called()
        mock_owned.assert_not_called()
        mock_by_name.assert_not_called()

    def test_time_limit_expiry_shuts_down_and_fails(self, runner: KubernetesRunner, owned_tr: TestRun) -> None:
        owned_tr.time_limit = "1s"
        with patch.object(KubernetesSystem, "create_owned_dgd", return_value=created_response()):
            job = runner._submit_test(owned_tr)
        runner.jobs.append(job)
        runner._deadlines[owned_tr] = time.monotonic() - 1

        with (
            patch.object(KubernetesSystem, "collect_driver_logs"),
            patch.object(KubernetesSystem, "delete_owned_dgd") as mock_owned,
            pytest.raises(TimeoutError, match="exceeded time_limit"),
        ):
            runner.monitor_jobs()
        mock_owned.assert_called_once_with(job)
        assert runner.shutting_down


def http_answer(status: int, body: dict | None = None) -> urllib3.HTTPResponse:
    headers = {"Retry-After": "1800"} if status in (429, 503) else {}
    return urllib3.HTTPResponse(json.dumps(body or {}).encode(), headers, status)


class TestRetryAfter:
    """The real clients of api_clients on a fake transport, which sits below urllib3's own retries."""

    @pytest.fixture
    def transport(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[Mock]:
        for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
            monkeypatch.delenv(name, raising=False)
        with patch.object(urllib3.HTTPSConnectionPool, "_make_request") as send:
            yield send

    @pytest.fixture
    def sleeps(self) -> Iterator[list[float]]:
        """Every delay asked for, by urllib3 or by our own retries; none is slept."""
        delays: list[float] = []
        with patch("time.sleep", side_effect=delays.append):
            yield delays

    @staticmethod
    def call(system: KubernetesSystem, method: str) -> Any:
        _, _, api = api_clients(system.kube_config_path, "test-context")
        if method == "GET":
            return read_dgd(api, "test-namespace", "my-graph", "v1beta1", CLEANUP_REQUEST_TIMEOUT)
        return delete_dgd_by_uid(api, "test-namespace", "my-graph", "v1beta1", UID, CLEANUP_REQUEST_TIMEOUT)

    @pytest.mark.parametrize("status", [429, 503])
    @pytest.mark.parametrize("method", ["GET", "DELETE"])
    def test_busy_answer_is_raised_at_once(
        self, k8s_system: KubernetesSystem, transport: Mock, sleeps: list[float], method: str, status: int
    ) -> None:
        transport.side_effect = [http_answer(status), http_answer(200)]
        with pytest.raises(client.ApiException) as raised:
            self.call(k8s_system, method)
        assert raised.value.status == status
        assert transport.call_count == 1
        assert sleeps == []

    @pytest.mark.parametrize("resets", [1, 3])
    @pytest.mark.parametrize("method", ["GET", "DELETE"])
    def test_reset_connection_is_still_resent(
        self, k8s_system: KubernetesSystem, transport: Mock, sleeps: list[float], method: str, resets: int
    ) -> None:
        transport.side_effect = [*[ConnectionResetError()] * resets, http_answer(200, created_response())]
        self.call(k8s_system, method)
        assert [c.args[1] for c in transport.call_args_list] == [method] * (resets + 1)
        assert sleeps == []

    @pytest.mark.parametrize("busy", ["GET", "DELETE"])
    @pytest.mark.parametrize("path", ["cleanup", "reap"])
    def test_removal_waits_only_our_own_delays(
        self,
        k8s_system: KubernetesSystem,
        owned_job: KubernetesJob,
        transport: Mock,
        sleeps: list[float],
        path: str,
        busy: str,
    ) -> None:
        k8s_system.kube_context = "test-context"
        k8s_system.model_post_init(None)
        requests = [
            ("GET", http_answer(200, created_response())),
            ("DELETE", http_answer(200)),
            ("GET", http_answer(404)),
            ("GET", http_answer(200, {"items": []})),  # pods
        ]
        first = 0 if busy == "GET" else 1
        requests[first:first] = [(busy, http_answer(503)) for _ in range(3)]
        transport.side_effect = [answer for _, answer in requests]

        if path == "cleanup":
            k8s_system.delete_owned_dgd(owned_job)
            assert owned_job.cleanup_verified
        else:
            record = dgd_runs.new_record(
                created=created_response(),
                system=k8s_system,
                api_version=owned_job.api_version,
                t0=dgd_runs.utcnow(),
                time_limit_seconds=60,
                gpu_count=1,
                output_path=owned_job.test_run.output_path,
            )
            dgd_runs.save_record(record)
            assert dgd_runs.reap_uid(UID, force=True) == []
            assert dgd_runs.latest_records()[UID]["status"] == "done"

        assert sleeps == [1, 2, 4]
        assert [c.args[1] for c in transport.call_args_list] == [method for method, _ in requests]
        deletes = [json.loads(c.kwargs["body"]) for c in transport.call_args_list if c.args[1] == "DELETE"]
        assert all(body["preconditions"] == {"uid": UID} for body in deletes)


class ExampleDriverArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    count: int


@pytest.fixture
def driver_scenario(k8s_system: KubernetesSystem, tmp_path: Path) -> TestScenario:
    k8s_system.kube_context = "test-context"
    approve(k8s_system.output_path, "scenario")
    scenario_file = tmp_path / "scenario.toml"
    scenario_file.write_text(
        f'''name = "scenario"
[[Tests]]
id = "smoke"
name = "smoke"
description = "Dynamo driver"
test_template_name = "AIDynamoK8s"
time_limit = "2m"
[Tests.cmd_args]
dgd_template = "{TEMPLATE}"
dgd_name = "my-graph"
driver = "dram_guard"
[Tests.cmd_args.driver_args]
count = 3
'''
    )
    with patch.object(ai_dynamo_k8s_module, "get_driver", return_value=Mock(DriverArgs=ExampleDriverArgs)):
        return TestScenarioParser(scenario_file, k8s_system, {}, {}).parse()


@pytest.mark.parametrize("failure", ["", "driver failure", "exceeded time_limit"])
def test_inline_driver_runner(
    k8s_system: KubernetesSystem, tmp_path: Path, driver_scenario: TestScenario, failure: str
) -> None:
    expired = failure == "exceeded time_limit"
    driver = Mock(DriverArgs=ExampleDriverArgs)
    if failure and not expired:
        driver.run.side_effect = RuntimeError(failure)
    runner = KubernetesRunner(
        mode="run", system=k8s_system, test_scenario=driver_scenario, output_path=tmp_path / "run"
    )
    tr = driver_scenario.test_runs[0]
    api = k8s_system.custom_objects_api
    report = runner.scenario_root / "experiment.json"

    def fake_create(spec: dict, on_created: Callable[[dict], None], deadline: float) -> dict:
        assert deadline > time.monotonic()
        created = created_response()
        created["metadata"]["labels"] = spec["metadata"]["labels"]
        on_created(created)
        missing = client.ApiException(status=404)
        get_dgd.side_effect = [missing, missing] if expired else [created, created, missing]
        return created

    with (
        patch.object(KubernetesSystem, "create_owned_dgd", side_effect=fake_create),
        patch.object(api, "get_namespaced_custom_object") as get_dgd,
        patch.object(api, "delete_namespaced_custom_object") as delete_dgd,
        patch.object(k8s_system.core_v1, "list_namespaced_pod", return_value=client.V1PodList(items=[])),
        patch.object(KubernetesSystem, "_run_aiperf") as aiperf,
        patch("cloudai.workloads.ai_dynamo_k8s.drivers.get_driver", return_value=driver),
    ):
        runner.submit_test(tr)
        assert json.loads(report.read_text())["tests"][0]["runs"][0]["status"] == "running"
        if expired:
            runner._deadlines[tr] = time.monotonic() - 1
        if failure:
            with pytest.raises(TimeoutError if expired else RuntimeError, match=failure):
                runner.monitor_jobs()
        else:
            assert runner.monitor_jobs() == 1
            assert runner.monitor_jobs() == 0

    aiperf.assert_not_called()
    if expired:
        driver.run.assert_not_called()
    else:
        driver.run.assert_called_once()
        ctx, args = driver.run.call_args.args
        assert isinstance(ctx, DriverContext)
        assert args.count == 3
        assert (ctx.name, ctx.uid, ctx.namespace, ctx.kube_context) == (
            "my-graph",
            UID,
            "test-namespace",
            "test-context",
        )
        assert ctx.output_dir == tr.output_path / "driver"
    assert (tr.output_path / "success-marker.txt").exists() is (not failure)
    assert get_dgd.call_count == (2 if expired else 3)
    if expired:
        delete_dgd.assert_not_called()
    else:
        delete_dgd.assert_called_once()
        assert delete_dgd.call_args.kwargs["body"].preconditions.uid == UID
    saved_test = json.loads(report.read_text())["tests"][0]
    assert saved_test["status"] == ("failed" if failure else "completed")
    (saved_run,) = saved_test["runs"]
    assert saved_run["status"] == saved_test["status"]
    assert saved_run["jobid"] == "my-graph"
    assert saved_run["path"] == str(tr.output_path)
    assert saved_run["duration"] >= 0
    error_path = tr.output_path / "driver" / "driver-error.txt"
    if failure:
        assert failure in error_path.read_text()
    else:
        assert not error_path.exists()


def test_dram_guard_stopped_pair_withholds_the_success_marker(
    k8s_system: KubernetesSystem, tmp_path: Path, driver_scenario: TestScenario, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real dram_guard run() with pair 1 of 2 stopped: no success marker, a FAILED verdict, artifacts kept."""
    frontend, worker = {"uid": "frontend", "ip": "192.0.2.1"}, {"uid": "worker", "ip": "192.0.2.2"}
    producer = dram_guard._Producer("tcp://192.0.2.2:23280", "inc", "owner", 1, 2, "dynamo", "tcp://x", "t", "d")
    proven = ("Guard served", "consumer reused")
    claims = [{"claim": n, "status": "PROVEN" if n in proven else "MISSING"} for n in dram_guard._CLAIMS]
    # Pod, exec and scoring internals are mocked; _run's pair loop, saves and final verdict are real.
    for name, value in {
        "_wait_containers": Mock(return_value=frontend),
        "wait_for_pod": Mock(side_effect=[worker, frontend]),
        "_stamp": lambda pod, _: pod,
        "_producer": Mock(return_value=producer),
        "_same": Mock(),
        "_exec": Mock(),
        "_log_to": Mock(),
        "_hashes": Mock(return_value=[3]),
        "_seed": Mock(),
        "_guard_producer": Mock(),
        # As in r5: pair 1's invalidate fails before its probes, so 1 of 2 pairs completed.
        "_clear_and_invalidate": Mock(side_effect=[None, RuntimeError("kv.invalidate did not complete cleanly")]),
        "_claims": Mock(return_value=claims),
        "_probe": Mock(return_value={"ttft_ms": 1.0, "elapsed_ms": 2.0}),
        "_pair_valid": Mock(),
    }.items():
        monkeypatch.setattr(dram_guard, name, value)
    driver = Mock(DriverArgs=ExampleDriverArgs)
    driver.run.side_effect = lambda ctx, _: dram_guard.run(ctx, dram_guard.DriverArgs(warmup_requests=0, pairs=2))
    runner = KubernetesRunner(
        mode="run", system=k8s_system, test_scenario=driver_scenario, output_path=tmp_path / "run"
    )
    tr = driver_scenario.test_runs[0]
    api = k8s_system.custom_objects_api

    def fake_create(spec: dict, on_created: Callable[[dict], None], deadline: float) -> dict:
        created = created_response()
        created["metadata"]["labels"] = spec["metadata"]["labels"]
        on_created(created)
        get_dgd.side_effect = [created, created, client.ApiException(status=404)]
        return created

    with (
        patch.object(KubernetesSystem, "create_owned_dgd", side_effect=fake_create),
        patch.object(api, "get_namespaced_custom_object") as get_dgd,
        patch.object(api, "delete_namespaced_custom_object") as delete_dgd,
        patch.object(k8s_system.core_v1, "list_namespaced_pod", return_value=client.V1PodList(items=[])),
        patch("cloudai.workloads.ai_dynamo_k8s.drivers.get_driver", return_value=driver),
    ):
        runner.submit_test(tr)
        with pytest.raises(RuntimeError, match="1 of 2 pairs completed; 2 probes failed or invalid; stopped at pair 1"):
            runner.monitor_jobs()

    delete_dgd.assert_called_once()
    assert not (tr.output_path / "success-marker.txt").exists()
    assert not tr.test.was_run_successful(tr).is_successful
    out = tr.output_path / "driver"
    assert "stopped at pair 1: RuntimeError: kv.invalidate" in (out / "driver-error.txt").read_text()
    result = json.loads((out / "dram-guard-result.json").read_text())
    assert (result["pairs_requested"], result["n_failed"]) == (2, 2)
    # The run's own claims survive; run()'s all-MISSING fallback did not overwrite them.
    assert [c["status"] for c in json.loads((out / "four-claims.json").read_text())][1:3] == ["PROVEN", "PROVEN"]
    assert json.loads((runner.scenario_root / "experiment.json").read_text())["tests"][0]["status"] == "failed"


def test_driver_reports_failed_observation_after_create(
    k8s_system: KubernetesSystem, tmp_path: Path, driver_scenario: TestScenario
) -> None:
    runner = KubernetesRunner(
        mode="run", system=k8s_system, test_scenario=driver_scenario, output_path=tmp_path / "run"
    )
    tr = driver_scenario.test_runs[0]
    api = k8s_system.custom_objects_api
    error = TimeoutError("DynamoGraphDeployment 'my-graph' was not observable")
    with (
        patch.object(api, "create_namespaced_custom_object", side_effect=answer_create),
        patch.object(KubernetesSystem, "_wait_for_dgd_observable", side_effect=error),
        patch.object(api, "delete_namespaced_custom_object") as delete_dgd,
        pytest.raises(TimeoutError) as raised,
    ):
        runner.submit_test(tr)

    assert raised.value is error
    assert not runner.jobs
    delete_dgd.assert_called_once()
    assert delete_dgd.call_args.kwargs["body"].preconditions.uid == UID
    assert json.loads((tr.output_path / "created-dgd.json").read_text())["metadata"]["uid"] == UID
    assert (tr.output_path / "driver" / "driver-error.txt").read_text() == f"TimeoutError: {error}\n"
    assert not (tr.output_path / "success-marker.txt").exists()
    report = json.loads((runner.scenario_root / "experiment.json").read_text())
    (saved_test,) = report["tests"]
    (saved_run,) = saved_test["runs"]
    assert saved_test["status"] == saved_run["status"] == "failed"
    assert saved_run["jobid"] == "my-graph"
    assert saved_run["path"] == str(tr.output_path)


def test_driver_scenario_rejects_other_tests(
    k8s_system: KubernetesSystem, tmp_path: Path, driver_scenario: TestScenario, owned_tr: TestRun
) -> None:
    driver_scenario.test_runs.append(owned_tr)
    with pytest.raises(ValueError, match="must contain exactly one test"):
        KubernetesRunner(mode="run", system=k8s_system, test_scenario=driver_scenario, output_path=tmp_path)


def connect_timeout() -> urllib3.exceptions.ConnectTimeoutError:
    return urllib3.exceptions.ConnectTimeoutError(None, "Connection timed out. (connect timeout=0.33)")


class TestCleanupRetry:
    @pytest.fixture
    def owned_created(self) -> dict:
        created = created_response()
        created["metadata"]["labels"] = {RUN_ID_LABEL: RUN_ID}
        return created

    @pytest.mark.parametrize("flaky", ["identity", "delete", "verify", "pods"])
    def test_transient_errors_are_retried(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, owned_created: dict, flaky: str
    ) -> None:
        gone = client.ApiException(status=404)
        flakes = [connect_timeout(), connect_timeout()]
        gets = {
            "identity": [*flakes, owned_created, gone],
            "verify": [owned_created, *flakes, gone],
        }.get(flaky, [owned_created, gone])
        api = k8s_system.custom_objects_api
        with (
            patch("time.sleep") as mock_sleep,
            patch.object(api, "get_namespaced_custom_object", side_effect=gets) as mock_get,
            patch.object(
                api, "delete_namespaced_custom_object", side_effect=[*flakes, None] if flaky == "delete" else None
            ) as mock_delete,
            patch.object(
                k8s_system.core_v1,
                "list_namespaced_pod",
                side_effect=[*flakes, client.V1PodList(items=[])] if flaky == "pods" else None,
                return_value=client.V1PodList(items=[]),
            ) as mock_pods,
        ):
            k8s_system.delete_owned_dgd(owned_job)

        # Two transient failures, then success: three calls to the flaky request (plus one read on the other side).
        flaky_mock, calls = {
            "identity": (mock_get, 3 + 1),
            "verify": (mock_get, 1 + 3),
            "delete": (mock_delete, 3),
            "pods": (mock_pods, 3),
        }[flaky]
        assert flaky_mock.call_count == calls
        assert [c.args[0] for c in mock_sleep.call_args_list] == [1, 2]
        assert all(c.kwargs["_request_timeout"] == CLEANUP_REQUEST_TIMEOUT for c in mock_get.call_args_list)
        assert owned_job.cleanup_verified

    @pytest.mark.parametrize(
        "error",
        [
            connect_timeout(),
            urllib3.exceptions.MaxRetryError(Mock(), "/apis/nvidia.com", reason=connect_timeout()),
            urllib3.exceptions.ProtocolError("Connection aborted."),
            client.ApiException(status=503),
            client.ApiException(status=429),
        ],
    )
    def test_permanent_transient_failure_is_bounded(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, error: Exception
    ) -> None:
        api = k8s_system.custom_objects_api
        with (
            patch("time.sleep") as mock_sleep,
            patch.object(api, "get_namespaced_custom_object", side_effect=error) as mock_get,
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            pytest.raises(DgdCleanupError, match="Cleanup of DynamoGraphDeployment 'my-graph'") as raised,
        ):
            k8s_system.delete_owned_dgd(owned_job)

        assert mock_get.call_count == 4
        assert [c.args[0] for c in mock_sleep.call_args_list] == [1, 2, 4]
        assert raised.value.__cause__ is error
        assert "may still hold GPUs" in str(raised.value)
        mock_delete.assert_not_called()
        assert not owned_job.cleanup_verified

    def test_failed_cleanup_logs_the_cleanup_file_and_command_at_error(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, caplog: pytest.LogCaptureFixture
    ) -> None:
        out = owned_job.test_run.output_path
        record = {"uid": UID, "kube_context": "ctx-a", "namespace": "test-namespace"}
        (out / dgd_runs.RUN_RECORD_FILE_NAME).write_text(json.dumps(record))
        with (
            patch.object(
                k8s_system.custom_objects_api, "get_namespaced_custom_object", side_effect=client.ApiException(403)
            ),
            caplog.at_level("INFO"),
            pytest.raises(DgdCleanupError),
        ):
            k8s_system.delete_owned_dgd(owned_job)
        errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
        assert len(errors) == 1
        assert str(out / dgd_runs.CLEANUP_FILE_NAME) in errors[0] and dgd_runs.cleanup_command(record) in errors[0]

    def test_in_process_removal_wait_is_the_doubled_budget_once(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob
    ) -> None:
        with patch("cloudai.systems.kubernetes.kubernetes_system.wait_for_dgd_removal") as wait:
            k8s_system._wait_for_driver_cleanup(owned_job)
        wait.assert_called_once()
        assert wait.call_args.kwargs["timeout"] == 2 * DRIVER_CLEANUP_TIMEOUT

    def test_non_transient_api_error_is_not_retried(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob
    ) -> None:
        with (
            patch("time.sleep") as mock_sleep,
            patch.object(
                k8s_system.custom_objects_api, "get_namespaced_custom_object", side_effect=client.ApiException(403)
            ) as mock_get,
            pytest.raises(DgdCleanupError, match="ApiException"),
        ):
            k8s_system.delete_owned_dgd(owned_job)
        mock_get.assert_called_once()
        mock_sleep.assert_not_called()

    def test_404_on_verify_means_gone_without_retry(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, owned_created: dict
    ) -> None:
        api = k8s_system.custom_objects_api
        with (
            patch("time.sleep") as mock_sleep,
            patch.object(
                api, "get_namespaced_custom_object", side_effect=[owned_created, client.ApiException(status=404)]
            ) as mock_get,
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            patch.object(
                k8s_system.core_v1, "list_namespaced_pod", return_value=client.V1PodList(items=[])
            ) as mock_pods,
        ):
            k8s_system.delete_owned_dgd(owned_job)
        assert mock_get.call_count == 2
        mock_delete.assert_called_once()
        mock_pods.assert_called_once()
        mock_sleep.assert_not_called()
        assert owned_job.cleanup_verified

    def test_404_on_identity_read_skips_delete_without_retry(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob
    ) -> None:
        api = k8s_system.custom_objects_api
        with (
            patch("time.sleep") as mock_sleep,
            patch.object(api, "get_namespaced_custom_object", side_effect=client.ApiException(status=404)) as mock_get,
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            patch.object(k8s_system.core_v1, "list_namespaced_pod", return_value=client.V1PodList(items=[])),
        ):
            k8s_system.delete_owned_dgd(owned_job)
        assert mock_get.call_count == 2
        mock_delete.assert_not_called()
        mock_sleep.assert_not_called()
        assert owned_job.cleanup_verified

    def test_reap_returns_cleanup_error_for_the_caller(
        self, owned_job: KubernetesJob, caplog: pytest.LogCaptureFixture
    ) -> None:
        runner = MagicMock(mode="run", jobs=[owned_job])
        error = DgdCleanupError("Cleanup of DynamoGraphDeployment failed")
        runner.system.delete_owned_dgd.side_effect = error
        with caplog.at_level("INFO"):
            assert _reap_owned_jobs(runner) == [error]
        assert not [r for r in caplog.records if r.levelname == "ERROR"]

    @pytest.mark.parametrize("verified", ["at_once", "by_reap", "never"])
    def test_cli_exit_follows_cleanup_verified_after_reap(
        self,
        runner: KubernetesRunner,
        owned_job: KubernetesJob,
        owned_created: dict,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        verified: str,
    ) -> None:
        """Replay of 18:37Z: the frontend pod outlives the first verify window, then the reap pass verifies."""
        system = cast(KubernetesSystem, runner.system)
        frontend = client.V1Pod(metadata=client.V1ObjectMeta(name="frontend-0"))
        pods = Mock(return_value=client.V1PodList(items=[] if verified == "at_once" else [frontend]))
        reads = [owned_created]

        def read(**_: Any) -> dict:
            if reads:
                return reads.pop()
            raise client.ApiException(status=404)

        def run() -> bool:
            runner.jobs.append(owned_job)
            try:
                runner.on_job_completion(owned_job)
            finally:
                if verified == "by_reap":
                    pods.return_value = client.V1PodList(items=[])  # the frontend pod is gone by the reap
            return True

        monkeypatch.setattr("cloudai.systems.kubernetes.kubernetes_system.DRIVER_CLEANUP_TIMEOUT", 0.05)
        monkeypatch.setattr("cloudai.handlers.load_experiment", Mock(return_value=(system, [], runner.test_scenario)))
        monkeypatch.setattr(
            "cloudai.handlers.create_experiment_runner", Mock(return_value=Mock(runner=runner, run=run))
        )
        monkeypatch.setattr("cloudai.handlers._ensure_installation", Mock())
        monkeypatch.setattr("cloudai.handlers.generate_reports", Mock())
        monkeypatch.setattr("cloudai.cli.cli.register_signal_handlers", Mock())
        args = argparse.Namespace(
            test_scenario=None,
            system_config=None,
            tests_dir=None,
            hook_dir=None,
            output_dir=None,
            mode="run",
            single_sbatch=False,
            enable_cache_without_check=False,
        )
        with (
            patch.object(system.custom_objects_api, "get_namespaced_custom_object", side_effect=read),
            patch.object(system.custom_objects_api, "delete_namespaced_custom_object") as mock_delete,
            patch.object(system.core_v1, "list_namespaced_pod", pods),
            patch.object(KubernetesRunner, "get_job_status", return_value=JobStatusResult(True)),
            caplog.at_level("INFO"),
        ):
            exit_code = handle_dry_run_and_run(args)

        mock_delete.assert_called_once()
        errors = [r for r in caplog.records if r.levelname == "ERROR"]
        warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        if verified == "never":
            assert exit_code == 1
            assert len(errors) == 1
            assert "may still hold GPUs" in errors[0].getMessage()
            assert errors[0].exc_info is None
            assert not owned_job.cleanup_verified
            return
        assert exit_code == 0
        assert not errors
        assert owned_job.cleanup_verified
        if verified == "by_reap":
            assert warnings == [
                "First removal check failed (TimeoutError: Could not verify removal of DynamoGraphDeployment "
                "'my-graph' and its pods); the reap pass verified removal"
            ]
            assert runner.experiment_output.experiment.status == "completed"
        else:
            assert not warnings

    @pytest.mark.parametrize("case", ["reap_fails", "timeout_reap_verifies", "timeout_never_verified"])
    def test_cli_reap_and_time_limit_outcomes(
        self,
        runner: KubernetesRunner,
        owned_job: KubernetesJob,
        owned_created: dict,
        owned_tr: TestRun,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        case: str,
    ) -> None:
        """The run's own outcome survives a cleanup error, and removal unverified after the reap exits 1."""
        system = cast(KubernetesSystem, runner.system)
        frontend = client.V1Pod(metadata=client.V1ObjectMeta(name="frontend-0"))
        pods = Mock(return_value=client.V1PodList(items=[frontend]))
        reads = [owned_created]

        def read(**_: Any) -> dict:
            if reads:
                return reads.pop()
            raise client.ApiException(status=404)

        def run() -> bool:
            runner.jobs.append(owned_job)
            if case == "reap_fails":
                return True  # the run returns without cleaning up; only the reap tries
            runner._deadlines = {owned_tr: 0.0}
            try:
                runner._enforce_time_limits()
            finally:
                if case == "timeout_reap_verifies":
                    pods.return_value = client.V1PodList(items=[])
            return True

        monkeypatch.setattr("cloudai.systems.kubernetes.kubernetes_system.DRIVER_CLEANUP_TIMEOUT", 0.05)
        monkeypatch.setattr("cloudai.handlers.load_experiment", Mock(return_value=(system, [], runner.test_scenario)))
        monkeypatch.setattr(
            "cloudai.handlers.create_experiment_runner", Mock(return_value=Mock(runner=runner, run=run))
        )
        monkeypatch.setattr("cloudai.handlers._ensure_installation", Mock())
        monkeypatch.setattr("cloudai.handlers.generate_reports", Mock())
        monkeypatch.setattr("cloudai.cli.cli.register_signal_handlers", Mock())
        monkeypatch.setattr(KubernetesSystem, "collect_driver_logs", Mock())
        args = argparse.Namespace(
            test_scenario=None,
            system_config=None,
            tests_dir=None,
            hook_dir=None,
            output_dir=None,
            mode="run",
            single_sbatch=False,
            enable_cache_without_check=False,
        )
        with (
            patch.object(system.custom_objects_api, "get_namespaced_custom_object", side_effect=read),
            patch.object(system.custom_objects_api, "delete_namespaced_custom_object"),
            patch.object(system.core_v1, "list_namespaced_pod", pods),
            patch.object(KubernetesRunner, "get_job_status", return_value=JobStatusResult(True)),
            caplog.at_level("INFO"),
        ):
            if case == "reap_fails":
                exit_code = handle_dry_run_and_run(args)
            else:
                # As at 88ff7e4d, a time-limit overrun leaves the handler as the TimeoutError.
                with pytest.raises(TimeoutError, match="exceeded time_limit"):
                    handle_dry_run_and_run(args)
                exit_code = 1

        gpu_errors = [r for r in caplog.records if r.levelname == "ERROR" and "may still hold GPUs" in r.getMessage()]
        assert exit_code == 1
        if case == "timeout_reap_verifies":
            assert not gpu_errors
            assert owned_job.cleanup_verified
        else:
            assert len(gpu_errors) == 1
            assert not owned_job.cleanup_verified
        # The time-limit path keeps the shutdown status ("cancelled") that 88ff7e4d recorded.
        assert runner.experiment_output.experiment.status == ("completed" if case == "reap_fails" else "cancelled")


class TestReapOwnedJobs:
    def test_owned_job_is_uid_deleted_without_shutdown(self, owned_job: KubernetesJob) -> None:
        runner = MagicMock(mode="run", jobs=[owned_job], shutting_down=False)
        _reap_owned_jobs(runner)
        runner.system.delete_owned_dgd.assert_called_once_with(owned_job)
        runner.shutdown.assert_not_called()
        assert runner.shutting_down is False

    def test_legacy_job_is_untouched(self, legacy_job: KubernetesJob) -> None:
        runner = MagicMock(mode="run", jobs=[legacy_job], shutting_down=False)
        _reap_owned_jobs(runner)
        runner.system.delete_owned_dgd.assert_not_called()
        runner.system.kill.assert_not_called()
        runner.shutdown.assert_not_called()

    @pytest.mark.parametrize("mode,jobs", [("dry-run", [Mock(uid="u")]), ("run", [])])
    def test_skips(self, mode: str, jobs: list) -> None:
        runner = MagicMock(mode=mode, jobs=jobs)
        _reap_owned_jobs(runner)
        runner.system.delete_owned_dgd.assert_not_called()

    def test_execute_experiment_reaps_on_exception(self, monkeypatch: pytest.MonkeyPatch) -> None:
        runner = MagicMock()
        reaper = Mock(return_value=[])
        monkeypatch.setattr("cloudai.handlers._ensure_installation", Mock(side_effect=RuntimeError("boom")))
        monkeypatch.setattr("cloudai.handlers.generate_reports", Mock())
        monkeypatch.setattr("cloudai.handlers._reap_owned_jobs", reaper)
        with pytest.raises(RuntimeError, match="boom"):
            execute_experiment(runner, [])
        reaper.assert_called_once_with(runner.runner)

    def test_delete_error_does_not_mask(self, owned_job: KubernetesJob) -> None:
        runner = MagicMock(mode="run", jobs=[owned_job])
        runner.system.delete_owned_dgd.side_effect = RuntimeError("boom")
        _reap_owned_jobs(runner)


class TestPostCreateFailure:
    @pytest.mark.parametrize(
        ("delete_error", "attempts"),
        [(504, 2), (403, 1), (404, 1), (409, 1)],
    )
    @pytest.mark.parametrize("path", ["observation", "read-back", "no-record"])
    def test_only_a_transient_delete_error_is_retried(
        self,
        runner: KubernetesRunner,
        owned_tr: TestRun,
        monkeypatch: pytest.MonkeyPatch,
        path: str,
        delete_error: int,
        attempts: int,
    ) -> None:
        monkeypatch.setattr("cloudai.systems.kubernetes.kubernetes_system.CLEANUP_RETRY_DELAYS", (0, 0, 0))
        if path == "no-record":
            monkeypatch.setattr(dgd_runs, "save_record", Mock(side_effect=RuntimeError("no record")))
        live: dict = {}

        def create(**request: Any) -> dict:
            live.update(answer_create(**request))
            if path == "read-back":
                raise RuntimeError("lost")
            return live

        def get(**_: Any) -> dict:
            if path == "observation":
                raise client.ApiException(status=403)
            return live

        api = cast(KubernetesSystem, runner.system).custom_objects_api
        with (
            patch.object(api, "create_namespaced_custom_object", side_effect=create),
            patch.object(api, "get_namespaced_custom_object", side_effect=get),
            patch.object(
                api, "delete_namespaced_custom_object", side_effect=[client.ApiException(status=delete_error), None]
            ) as mock_delete,
            pytest.raises((client.ApiException, RuntimeError), match=r"403|lost|no record"),
        ):
            runner._submit_test(owned_tr)
        assert [c.kwargs["body"].preconditions.uid for c in mock_delete.call_args_list] == [UID] * attempts

    @pytest.mark.parametrize("exc", [client.ApiException(status=403), KeyboardInterrupt()])
    def test_poll_error_deletes_by_uid_and_propagates(self, k8s_system: KubernetesSystem, exc: BaseException) -> None:
        api = k8s_system.custom_objects_api
        with (
            patch.object(api, "create_namespaced_custom_object", return_value=created_response()),
            patch.object(api, "get_namespaced_custom_object", side_effect=exc) as mock_get,
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            pytest.raises(type(exc)),
        ):
            k8s_system.create_owned_dgd(dgd_spec(), on_created=Mock())
        mock_get.assert_called_once()
        assert mock_delete.call_args.kwargs["body"].preconditions.uid == UID

    def test_on_created_runs_before_poll_and_failure_reaps(self, k8s_system: KubernetesSystem) -> None:
        api = k8s_system.custom_objects_api
        seen = []
        with (
            patch.object(api, "create_namespaced_custom_object", return_value=created_response()),
            patch.object(api, "get_namespaced_custom_object", side_effect=client.ApiException(status=403)) as mock_get,
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            pytest.raises(client.ApiException),
        ):
            k8s_system.create_owned_dgd(
                dgd_spec(), on_created=lambda c: seen.append((c["metadata"]["uid"], mock_get.call_count))
            )
        assert seen == [(UID, 0)]
        mock_delete.assert_called_once()

    def test_on_created_failure_does_not_delete(self, k8s_system: KubernetesSystem) -> None:
        api = k8s_system.custom_objects_api
        with (
            patch.object(api, "create_namespaced_custom_object", return_value=created_response()),
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            pytest.raises(OSError),
        ):
            k8s_system.create_owned_dgd(dgd_spec(), on_created=Mock(side_effect=OSError("disk")))
        mock_delete.assert_not_called()

    def test_runner_persists_created_dgd(self, runner: KubernetesRunner, owned_tr: TestRun) -> None:
        api = cast(KubernetesSystem, runner.system).custom_objects_api
        with (
            patch.object(api, "create_namespaced_custom_object", side_effect=answer_create),
            patch.object(api, "get_namespaced_custom_object", side_effect=client.ApiException(status=403)),
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            pytest.raises(client.ApiException),
        ):
            runner._submit_test(owned_tr)
        assert json.loads((owned_tr.output_path / "created-dgd.json").read_text())["metadata"]["uid"] == UID
        mock_delete.assert_called_once()

    @pytest.mark.parametrize("earlier", [None, "an earlier command\n"])
    @pytest.mark.parametrize(
        "read_back",
        [
            {"side_effect": client.ApiException(status=404)},
            {"side_effect": client.ApiException(status=403)},
            {"side_effect": client.ApiException(status=504)},
            {"return_value": {}},
            {"return_value": created_response(labels=None)},
            {"return_value": "<html>"},
        ],
        ids=["nothing-found", "read-back-fails", "transient-to-the-end", "no-uid", "no-run-id", "not-an-object"],
    )
    def test_unknown_create_outcome_is_left_in_the_cleanup_file(
        self,
        runner: KubernetesRunner,
        owned_tr: TestRun,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        read_back: dict[str, Any],
        earlier: str | None,
    ) -> None:
        monkeypatch.setattr("cloudai.systems.kubernetes.kubernetes_system.LOST_CREATE_POLL_WINDOW", 0.05)
        cleanup = runner.get_job_output_path(owned_tr) / dgd_runs.CLEANUP_FILE_NAME
        if earlier:
            cleanup.write_text(earlier)
        api = cast(KubernetesSystem, runner.system).custom_objects_api
        with (
            patch.object(api, "create_namespaced_custom_object", side_effect=TimeoutError("lost")) as mock_create,
            patch.object(api, "get_namespaced_custom_object", **read_back),
            patch.object(api, "delete_namespaced_custom_object") as mock_delete,
            pytest.raises(TimeoutError, match="lost"),
        ):
            runner._submit_test(owned_tr)

        mock_delete.assert_not_called()
        selector = f"{RUN_ID_LABEL}={mock_create.call_args.kwargs['body']['metadata']['labels'][RUN_ID_LABEL]}"
        (text,) = [r.getMessage() for r in caplog.records if "state is unknown" in r.getMessage()]
        assert "'my-graph' in namespace 'test-namespace'" in text and "never by name" in text
        assert f"--context test-context get dgd -n test-namespace -l {selector}" in text
        assert "delete" not in text
        assert cleanup.read_text() == (earlier or f"{text}\n")
        assert "Cannot write" not in caplog.text


class TestRunIdSelection:
    def test_pod_without_run_id_is_never_selected(self, k8s_system: KubernetesSystem, owned_job: KubernetesJob) -> None:
        """The API server filters by the run-id selector; the lookup must pass it on every owned call."""
        old = Mock()
        old.metadata.labels = {"nvidia.com/dynamo-component-type": "frontend"}
        old.metadata.name = "old"

        def fake_list(namespace: str, label_selector: str | None = None) -> Mock:
            matching = [old] if label_selector is None else []
            return Mock(items=matching)

        with (
            patch.object(k8s_system.core_v1, "list_namespaced_pod", side_effect=fake_list),
            pytest.raises(RuntimeError, match="No pod found"),
        ):
            k8s_system._get_dynamo_pod_by_role("frontend", selector=k8s_system._owned_pod_selector(owned_job))

    def test_owned_selector_carries_name_and_run_id(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob
    ) -> None:
        assert k8s_system._owned_pod_selector(owned_job) == SELECTOR

    def test_owned_job_without_run_id_refuses(self, k8s_system: KubernetesSystem, owned_job: KubernetesJob) -> None:
        owned_job.run_id = None
        with pytest.raises(RuntimeError, match="run-id"):
            k8s_system._owned_pod_selector(owned_job)

    def test_legacy_selector_is_none(self, k8s_system: KubernetesSystem, legacy_job: KubernetesJob) -> None:
        assert k8s_system._owned_pod_selector(legacy_job) is None

    def test_log_collection_uses_selector(self, k8s_system: KubernetesSystem, owned_job: KubernetesJob) -> None:
        deployment = {"status": {"conditions": [{"type": "Ready", "status": "True"}]}}
        with (
            patch.object(KubernetesSystem, "are_vllm_pods_ready", return_value=True),
            patch.object(KubernetesSystem, "_run_aiperf"),
            patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", side_effect=RuntimeError("x")) as mock_role,
            patch.object(k8s_system.custom_objects_api, "get_namespaced_custom_object", return_value=deployment),
        ):
            k8s_system._is_dynamo_graph_deployment_running(owned_job)
        assert mock_role.call_args_list
        assert all(c.kwargs["selector"] == SELECTOR for c in mock_role.call_args_list)

    def test_owned_log_read_uses_main_container(self, k8s_system: KubernetesSystem, owned_job: KubernetesJob) -> None:
        deployment = {"status": {"conditions": [{"type": "Ready", "status": "True"}]}}
        with (
            patch.object(KubernetesSystem, "are_vllm_pods_ready", return_value=True),
            patch.object(KubernetesSystem, "_run_aiperf"),
            patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", return_value="pod"),
            patch.object(k8s_system.custom_objects_api, "get_namespaced_custom_object", return_value=deployment),
            patch.object(k8s_system.core_v1, "read_namespaced_pod_log", return_value="log") as mock_log,
        ):
            k8s_system._is_dynamo_graph_deployment_running(owned_job)
        assert mock_log.call_count == 3
        assert all(
            c.kwargs == {"name": "pod", "namespace": "test-namespace", "container": "main"}
            for c in mock_log.call_args_list
        )
        assert (owned_job.test_run.output_path / "frontend_pod.log").read_text() == "log"

    def test_legacy_job_keeps_genai_perf_and_default_container(
        self, k8s_system: KubernetesSystem, legacy_job: KubernetesJob
    ) -> None:
        legacy_job.test_run.output_path.mkdir(parents=True, exist_ok=True)
        with (
            patch.object(KubernetesSystem, "are_vllm_pods_ready", return_value=True),
            patch.object(KubernetesSystem, "_run_genai_perf") as mock_genai,
            patch.object(KubernetesSystem, "_run_aiperf") as mock_aiperf,
            patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", return_value="pod"),
            patch.object(k8s_system.core_v1, "read_namespaced_pod_log", return_value="log") as mock_log,
        ):
            k8s_system._is_dynamo_graph_deployment_running(legacy_job)
        mock_genai.assert_called_once_with(legacy_job)
        mock_aiperf.assert_not_called()
        assert mock_log.call_args_list
        assert all("container" not in c.kwargs for c in mock_log.call_args_list)


class TestOwnedReadiness:
    def test_frontend_ready_but_dgd_not_ready(self, k8s_system: KubernetesSystem, owned_job: KubernetesJob) -> None:
        deployment = {"status": {"conditions": [{"type": "Ready", "status": "False"}]}}
        with (
            patch.object(KubernetesSystem, "are_vllm_pods_ready", return_value=True),
            patch.object(KubernetesSystem, "_run_aiperf") as mock_perf,
            patch.object(k8s_system.custom_objects_api, "get_namespaced_custom_object", return_value=deployment),
        ):
            assert k8s_system._is_dynamo_graph_deployment_running(owned_job)
        mock_perf.assert_not_called()

    def test_dgd_ready_and_pods_ready_runs_perf(self, k8s_system: KubernetesSystem, owned_job: KubernetesJob) -> None:
        deployment = {"status": {"conditions": [{"type": "Ready", "status": "True"}]}}
        with (
            patch.object(KubernetesSystem, "are_vllm_pods_ready", return_value=True),
            patch.object(KubernetesSystem, "_run_aiperf") as mock_perf,
            patch.object(KubernetesSystem, "_get_dynamo_pod_by_role", side_effect=RuntimeError("x")),
            patch.object(k8s_system.custom_objects_api, "get_namespaced_custom_object", return_value=deployment),
        ):
            assert not k8s_system._is_dynamo_graph_deployment_running(owned_job)
        mock_perf.assert_called_once_with(owned_job)


class TestKillAlwaysDeletes:
    def test_log_error_still_deletes_by_uid(self, k8s_system: KubernetesSystem, owned_job: KubernetesJob) -> None:
        with (
            patch.object(KubernetesSystem, "collect_driver_logs", side_effect=OSError("disk")),
            patch.object(KubernetesSystem, "delete_owned_dgd") as mock_owned,
            pytest.raises(OSError),
        ):
            k8s_system.kill(owned_job)
        mock_owned.assert_called_once_with(owned_job)


class TestSubmitGuards:
    def test_requires_kube_context(self, runner: KubernetesRunner, owned_tr: TestRun) -> None:
        cast(KubernetesSystem, runner.system).kube_context = None
        with (
            patch.object(KubernetesSystem, "create_owned_dgd") as mock_create,
            pytest.raises(RuntimeError, match="kube_context"),
        ):
            runner._submit_test(owned_tr)
        mock_create.assert_not_called()

    def test_refuses_multiple_iterations(self, runner: KubernetesRunner, owned_tr: TestRun) -> None:
        owned_tr.iterations = 2
        with (
            patch.object(KubernetesSystem, "create_owned_dgd") as mock_create,
            pytest.raises(RuntimeError, match="iterations"),
        ):
            runner._submit_test(owned_tr)
        mock_create.assert_not_called()


class TestStoreLogsForOwnedGraph:
    def test_native_kill_preserves_stdout_when_budget_expires_before_first_read(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob
    ) -> None:
        output = owned_job.test_run.output_path
        output.mkdir(parents=True, exist_ok=True)
        stdout = output / "stdout.txt"
        stdout.write_text("existing-log\n")
        pod = client.V1Pod(metadata=client.V1ObjectMeta(name="frontend-0"))

        with (
            patch("cloudai.systems.kubernetes.kubernetes_system.time") as clock,
            patch.object(k8s_system.core_v1, "list_namespaced_pod", return_value=client.V1PodList(items=[pod])),
            patch.object(k8s_system.core_v1, "read_namespaced_pod_log") as logs,
            patch.object(KubernetesSystem, "delete_owned_dgd"),
        ):
            clock.monotonic.side_effect = [0.0, 0.0, 10.0]
            k8s_system.kill(owned_job)

        logs.assert_not_called()
        assert stdout.read_text() == "existing-log\n"

    @pytest.mark.parametrize("sidecar_read_time", [2.0, 10.0])
    def test_native_kill_stores_logs_within_budget(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, sidecar_read_time: float
    ) -> None:
        pod = client.V1Pod(
            metadata=client.V1ObjectMeta(name="frontend-0"),
            spec=client.V1PodSpec(containers=[client.V1Container(name="main"), client.V1Container(name="aiperf")]),
        )
        with (
            patch("cloudai.systems.kubernetes.kubernetes_system.time") as clock,
            patch.object(k8s_system.core_v1, "list_namespaced_pod", return_value=client.V1PodList(items=[pod])) as pods,
            patch.object(k8s_system.core_v1, "read_namespaced_pod_log", side_effect=["main-log", "aiperf-log"]) as logs,
            patch.object(KubernetesSystem, "delete_owned_dgd") as delete,
        ):
            clock.monotonic.side_effect = [0.0, 0.0, 1.0, sidecar_read_time]
            k8s_system.kill(owned_job)

        output = owned_job.test_run.output_path
        assert (output / "stdout.txt").read_text() == "main-log\n"
        assert (output / "frontend-0.txt").read_text() == "main-log"
        sidecar = output / "frontend-0_aiperf.log"
        pods.assert_called_once_with(
            namespace=k8s_system.default_namespace, label_selector=SELECTOR, _request_timeout=(5.0, 5.0)
        )
        reads = [(args.kwargs["container"], args.kwargs["_request_timeout"]) for args in logs.call_args_list]
        if sidecar_read_time == 2.0:
            assert sidecar.read_text() == "aiperf-log"
            assert reads == [("main", (4.5, 4.5)), ("aiperf", (4.0, 4.0))]
        else:
            assert not sidecar.exists()
            assert reads == [("main", (4.5, 4.5))]
        delete.assert_called_once_with(owned_job)

    def test_reads_main_container_and_stores_aiperf_log(
        self, k8s_system: KubernetesSystem, owned_job: KubernetesJob, tmp_path: Path
    ) -> None:
        pod = MagicMock()
        pod.metadata.name = "frontend-0"
        core = MagicMock()
        core.list_namespaced_pod.return_value.items = [pod]
        core.read_namespaced_pod_log.side_effect = lambda name, namespace, container: f"log-{container}"

        with patch.object(KubernetesSystem, "core_v1", core):
            k8s_system.store_logs_for_job(
                "my-graph", tmp_path / "out", selector=SELECTOR, container="main", extra_containers=["aiperf"]
            )

        core.list_namespaced_pod.assert_called_once_with(
            namespace=k8s_system.default_namespace, label_selector=SELECTOR
        )
        assert (tmp_path / "out" / "frontend-0.txt").read_text() == "log-main"
        assert (tmp_path / "out" / "frontend-0_aiperf.log").read_text() == "log-aiperf"

    def test_missing_aiperf_container_is_best_effort(self, k8s_system: KubernetesSystem, tmp_path: Path) -> None:
        pod = MagicMock()
        pod.metadata.name = "decode-0"
        core = MagicMock()
        core.list_namespaced_pod.return_value.items = [pod]

        def read(name: str, namespace: str, container: str) -> str:
            if container == "aiperf":
                raise client.ApiException(status=400)
            return "main-log"

        core.read_namespaced_pod_log.side_effect = read
        with patch.object(KubernetesSystem, "core_v1", core):
            k8s_system.store_logs_for_job(
                "g", tmp_path, selector=SELECTOR, container="main", extra_containers=["aiperf"]
            )
        assert (tmp_path / "decode-0.txt").read_text() == "main-log"
        assert not (tmp_path / "decode-0_aiperf.log").exists()
