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

import datetime
import json
import os
import shlex
import subprocess
import sys
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
from click.testing import CliRunner
from kubernetes import client

from cloudai.cli.cli import main
from cloudai.core import TestRun, TestScenario
from cloudai.systems.kubernetes import KubernetesRunner, KubernetesSystem, dgd_runs
from cloudai.systems.kubernetes.kubernetes_job import RUN_ID_LABEL
from cloudai.workloads.ai_dynamo_k8s import AIDynamoK8sCmdArgs, AIDynamoK8sTestDefinition

UID = "0f1e2d3c-0000-1111-2222-333344445555"
OTHER_UID = "99999999-0000-1111-2222-333344445555"
RUN_ID = "0123456789abcdef0123456789abcdef"
T0 = datetime.datetime(2026, 12, 21, 8, 0, tzinfo=datetime.timezone.utc)
AIPERF_SH = Path("src/cloudai/workloads/ai_dynamo_k8s/aiperf_k8s.sh")


def write_approval(directory: Path, run_name: str = "s", **fields: Any) -> Path:
    """An approval bound to scenario run_name and directory (fields override; a None value drops the field)."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "gpu-approval.json"
    bound = {
        "run_name": run_name,
        "output_dir": str(directory.resolve()),
        "dgd_safeguards_version": dgd_runs.DGD_SAFEGUARDS_VERSION,
        **fields,
    }
    path.write_text(json.dumps({k: v for k, v in bound.items() if v is not None}))
    return path


def record(output: Path, deadline: datetime.datetime, status: str = "open", **extra: Any) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    return {
        "name": "my-graph",
        "uid": UID,
        "namespace": "ns-a",
        "kube_context": "ctx-a",
        "kube_config_path": "/kubeconfig",
        "api_version": "nvidia.com/v1beta1",
        "run_id": RUN_ID,
        "t0": T0.isoformat(),
        "deadline": deadline.isoformat(),
        "time_limit_seconds": 1800,
        "gpu_count": 2,
        "output_path": str(output),
        "status": status,
        "note": "",
        **extra,
    }


def not_found() -> client.ApiException:
    return client.ApiException(status=404)


def live(uid: str = UID) -> dict[str, Any]:
    return {"metadata": {"name": "my-graph", "uid": uid}}


def fake_clients(gets: list[Any], pods: list[Any] | None = None, delete: Any = None) -> tuple[Mock, Mock]:
    custom, core = Mock(), Mock()
    custom.get_namespaced_custom_object.side_effect = gets
    custom.delete_namespaced_custom_object.side_effect = delete
    core.list_namespaced_pod.return_value = Mock(items=pods or [])
    return custom, core


class TestGpuBudget:
    def test_exact_fit_from_real_approval_passes(self, tmp_path: Path) -> None:
        write_approval(tmp_path, gpu_count=1, hard_stop_gpu_hours=0.3333333333333333)
        assert dgd_runs.check_gpu_budget(tmp_path, "s", 1200) == (tmp_path.resolve() / "gpu-approval.json", 1)

    def test_parent_dir_is_never_searched(self, tmp_path: Path) -> None:
        write_approval(tmp_path, gpu_count=2, hard_stop_gpu_hours=1.0)
        (tmp_path / "live").mkdir()
        with pytest.raises(dgd_runs.GpuBudgetError, match=r"No gpu-approval\.json in the run's output dir"):
            dgd_runs.check_gpu_budget(tmp_path / "live", "s", 1800)

    def test_approval_for_another_run_refuses(self, tmp_path: Path) -> None:
        write_approval(tmp_path, "other-scenario", gpu_count=2, hard_stop_gpu_hours=1.0)
        with pytest.raises(dgd_runs.GpuBudgetError, match="names run 'other-scenario', not this run 's'"):
            dgd_runs.check_gpu_budget(tmp_path, "s", 60)

    def test_approval_for_another_output_dir_refuses(self, tmp_path: Path) -> None:
        write_approval(tmp_path, gpu_count=2, hard_stop_gpu_hours=1.0, output_dir="/elsewhere/results")
        with pytest.raises(dgd_runs.GpuBudgetError, match="names output dir '/elsewhere/results'"):
            dgd_runs.check_gpu_budget(tmp_path, "s", 60)

    @pytest.mark.parametrize(
        "marker,match",
        [(None, "has no dgd_safeguards_version"), (0, "has no dgd_safeguards_version")],
    )
    def test_missing_marker_refuses(self, tmp_path: Path, marker: Any, match: str) -> None:
        write_approval(tmp_path, gpu_count=1, hard_stop_gpu_hours=1.0, dgd_safeguards_version=marker)
        with pytest.raises(dgd_runs.GpuBudgetError, match=match):
            dgd_runs.check_gpu_budget(tmp_path, "s", 60)

    def test_v1_approval_is_refused(self, tmp_path: Path) -> None:
        write_approval(tmp_path, gpu_count=1, hard_stop_gpu_hours=1.0, dgd_safeguards_version=1)
        with pytest.raises(dgd_runs.GpuBudgetError, match="older than this cloudai"):
            dgd_runs.check_gpu_budget(tmp_path, "s", 60)

    @pytest.mark.parametrize("delta,word", [(-1, "older"), (1, "newer")])
    def test_other_marker_refuses(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delta: int, word: str) -> None:
        write_approval(tmp_path, gpu_count=1, hard_stop_gpu_hours=1.0)
        monkeypatch.setattr(dgd_runs, "DGD_SAFEGUARDS_VERSION", dgd_runs.DGD_SAFEGUARDS_VERSION - delta)
        with pytest.raises(dgd_runs.GpuBudgetError, match=f"{word} than this cloudai"):
            dgd_runs.check_gpu_budget(tmp_path, "s", 60)

    def test_over_cap_refuses(self, tmp_path: Path) -> None:
        write_approval(tmp_path, gpu_count=2, hard_stop_gpu_hours=1.0)
        with pytest.raises(dgd_runs.GpuBudgetError, match="exceeds"):
            dgd_runs.check_gpu_budget(tmp_path, "s", 1801)

    @pytest.mark.parametrize(
        "fields,match",
        [
            ({"hard_stop_gpu_hours": 1.0}, "gpu_count"),
            ({"gpu_count": 1}, "hard_stop_gpu_hours"),
            ({"gpu_count": True, "hard_stop_gpu_hours": 1.0}, "gpu_count"),
            ({"gpu_count": 1, "hard_stop_gpu_hours": "1"}, "hard_stop_gpu_hours"),
        ],
    )
    def test_missing_or_bad_field_refuses(self, tmp_path: Path, fields: dict, match: str) -> None:
        write_approval(tmp_path, **fields)
        with pytest.raises(dgd_runs.GpuBudgetError, match=match):
            dgd_runs.check_gpu_budget(tmp_path, "s", 60)

    def test_missing_file_refuses(self, tmp_path: Path) -> None:
        with pytest.raises(dgd_runs.GpuBudgetError, match=r"No gpu-approval\.json"):
            dgd_runs.check_gpu_budget(tmp_path, "s", 60)

    def test_missing_time_limit_refuses(self, tmp_path: Path) -> None:
        write_approval(tmp_path, gpu_count=1, hard_stop_gpu_hours=1.0)
        with pytest.raises(dgd_runs.GpuBudgetError, match="time_limit"):
            dgd_runs.check_gpu_budget(tmp_path, "s", None)


class TestRunRecord:
    def test_record_contents_and_deadline(self, k8s_system: KubernetesSystem, tmp_path: Path) -> None:
        k8s_system.kube_context = "test-context"
        k8s_system.model_post_init(None)
        created = {"metadata": {"name": "my-graph", "uid": UID, "labels": {RUN_ID_LABEL: RUN_ID}}}
        rec = dgd_runs.new_record(
            created=created,
            system=k8s_system,
            api_version="nvidia.com/v1beta1",
            t0=T0,
            time_limit_seconds=1800,
            gpu_count=2,
            output_path=tmp_path,
        )
        assert {k: rec[k] for k in ("name", "uid", "namespace", "kube_context", "run_id", "gpu_count", "status")} == {
            "name": "my-graph",
            "uid": UID,
            "namespace": "test-namespace",
            "kube_context": "test-context",
            "run_id": RUN_ID,
            "gpu_count": 2,
            "status": "open",
        }
        assert rec["t0"] == "2026-12-21T08:00:00+00:00"
        assert rec["deadline"] == "2026-12-21T08:30:00+00:00"
        assert rec["kube_config_path"] == str(k8s_system.effective_kube_config_path)

    def test_mark_done_appends_to_the_index_and_never_rewrites_the_output_record(
        self, tmp_path: Path, isolated_dgd_runs_index: Path
    ) -> None:
        rec = record(tmp_path / "out", T0)
        dgd_runs.save_record(rec)
        before = (tmp_path / "out" / "dgd-run.json").read_bytes()
        dgd_runs.mark_done(rec, "absent (404)")
        lines = [json.loads(line) for line in isolated_dgd_runs_index.read_text().splitlines()]
        assert [line["status"] for line in lines] == ["open", "done"]
        assert dgd_runs.latest_records()[UID]["status"] == "done"
        assert (tmp_path / "out" / "dgd-run.json").read_bytes() == before
        assert not list((tmp_path / "out").glob("*.tmp"))

    def test_output_record_is_write_once(self, tmp_path: Path, isolated_dgd_runs_index: Path) -> None:
        dgd_runs.save_record(record(tmp_path / "out", T0))
        with pytest.raises(FileExistsError):
            dgd_runs.save_record(record(tmp_path / "out", T0, note="second"))
        assert not list((tmp_path / "out").glob("*.tmp"))

    def test_append_is_one_complete_line_in_one_write(self, tmp_path: Path) -> None:
        index = tmp_path / "i.jsonl"
        with patch("os.write", side_effect=lambda fd, data: len(data)) as write:
            dgd_runs._append_index(record(tmp_path / "out", T0), index)
        assert write.call_count == 1
        data = write.call_args.args[1]
        assert data.endswith(b"\n") and data.count(b"\n") == 1 and json.loads(data)["uid"] == UID

    def test_short_write_is_an_error(self, tmp_path: Path) -> None:
        with patch("os.write", return_value=3), pytest.raises(OSError, match="short write"):
            dgd_runs._append_index(record(tmp_path / "out", T0), tmp_path / "i.jsonl")


def spec_with(*components: dict) -> dict:
    return {"spec": {"components": list(components)}}


def comp(replicas: int | None, gpus: str | None, nodes: int | None = None) -> dict:
    c: dict = {"name": "c", "podTemplate": {"spec": {"containers": [{"name": "main"}]}}}
    if replicas is not None:
        c["replicas"] = replicas
    if gpus is not None:
        c["podTemplate"]["spec"]["containers"][0]["resources"] = {"limits": {"nvidia.com/gpu": gpus}}
    if nodes is not None:
        c["multinode"] = {"nodeCount": nodes}
    return c


class TestDgdGpuCount:
    def test_sum_over_components(self) -> None:
        assert dgd_runs.dgd_gpu_count(spec_with(comp(2, "1"), comp(3, "2"), comp(1, None))) == 8
        assert dgd_runs.dgd_gpu_count(spec_with(comp(2, "2", nodes=2))) == 8

    def test_unreadable_quantity_refuses(self) -> None:
        with pytest.raises(dgd_runs.GpuBudgetError, match="GPU quantity"):
            dgd_runs.dgd_gpu_count(spec_with(comp(1, "a lot")))

    def test_more_than_approved_refuses(self, tmp_path: Path) -> None:
        write_approval(tmp_path, gpu_count=1, hard_stop_gpu_hours=10.0)
        with pytest.raises(dgd_runs.GpuBudgetError, match="requests 2 GPUs"):
            dgd_runs.check_gpu_budget(tmp_path, "s", 60, spec_with(comp(2, "1")))

    def test_hours_use_the_dgd_count(self, tmp_path: Path) -> None:
        write_approval(tmp_path, gpu_count=8, hard_stop_gpu_hours=1.0)
        assert dgd_runs.check_gpu_budget(tmp_path, "s", 3600, spec_with(comp(1, "1")))[1] == 1
        with pytest.raises(dgd_runs.GpuBudgetError, match="exceeds"):
            dgd_runs.check_gpu_budget(tmp_path, "s", 3600, spec_with(comp(2, "1")))

    def test_no_gpu_request_refuses(self, tmp_path: Path) -> None:
        write_approval(tmp_path, gpu_count=1, hard_stop_gpu_hours=1.0)
        with pytest.raises(dgd_runs.GpuBudgetError, match="no GPUs"):
            dgd_runs.check_gpu_budget(tmp_path, "s", 60, spec_with(comp(1, None)))


def dra_comp(name: str, replicas: int | None, *claims: str) -> dict:
    c = comp(replicas, None)
    c["name"] = name
    c["podTemplate"]["spec"]["resourceClaims"] = [
        {"name": n.split("-")[1], "resourceClaimTemplateName": n} for n in claims
    ]
    return c


def rct(device_class: str, count: Any = 1, mode: str = "ExactCount") -> dict:
    request = {"allocationMode": mode, "deviceClassName": device_class, "count": count}
    return {"spec": {"spec": {"devices": {"requests": [{"name": "r", "exactly": request}]}}}}


# Trimmed from experiments/cloudai-nscale-validation-b200-20261219-r2/{rdma/rev1,tcp-draft/rev3}/dgd.yaml: the claims
# name ResourceClaimTemplates that live in the namespace (kvcr-gpu-1, kvcr-rdma-1), not in the DGD.
TEMPLATES = {"kvcr-gpu-1": rct("gpu.nvidia.com"), "kvcr-rdma-1": rct("rdma.nscale.com")}
RDMA_REV1 = spec_with(
    {"name": "Frontend", "replicas": 1, "podTemplate": {"spec": {"containers": [{"name": "main"}]}}},
    dra_comp("decode", 1, "kvcr-gpu-1", "kvcr-rdma-1"),
    dra_comp("prefill", 1, "kvcr-gpu-1", "kvcr-rdma-1"),
)
TCP_REV3 = spec_with(
    {"name": "Frontend", "replicas": 1, "podTemplate": {"spec": {"containers": [{"name": "main"}]}}},
    dra_comp("decode", 1, "kvcr-gpu-1"),
    dra_comp("prefill", 1, "kvcr-gpu-1"),
)


class TestDraGpuCount:
    def test_real_dgds_count_gpu_claims_only(self) -> None:
        assert dgd_runs.claim_template_names(RDMA_REV1) == {"kvcr-gpu-1", "kvcr-rdma-1"}
        assert dgd_runs.dgd_gpu_count(RDMA_REV1, TEMPLATES) == 2
        assert dgd_runs.dgd_gpu_count(TCP_REV3, TEMPLATES) == 2

    def test_count_and_replicas_multiply(self) -> None:
        spec = spec_with(dra_comp("d", 3, "kvcr-gpu-1"))
        assert dgd_runs.dgd_gpu_count(spec, {"kvcr-gpu-1": rct("gpu.nvidia.com", 2)}) == 6

    def test_unresolvable_claim_fails_closed_naming_it(self) -> None:
        with pytest.raises(dgd_runs.GpuBudgetError, match="'gpu'"):
            dgd_runs.dgd_gpu_count(TCP_REV3)
        with pytest.raises(dgd_runs.GpuBudgetError, match="'gpu'"):
            dgd_runs.dgd_gpu_count(TCP_REV3, {})
        with pytest.raises(dgd_runs.GpuBudgetError, match=r"'gpu'.*not countable"):
            dgd_runs.dgd_gpu_count(TCP_REV3, {"kvcr-gpu-1": rct("gpu.nvidia.com", None, mode="All")})

    def test_zero_replicas_count_as_one(self) -> None:
        assert dgd_runs.dgd_gpu_count(spec_with(comp(0, "2"), comp(1, "1"))) == 3

    def test_unreadable_template_refuses(self) -> None:
        custom = Mock()
        custom.get_namespaced_custom_object.side_effect = client.ApiException(status=403)
        with pytest.raises(dgd_runs.GpuBudgetError, match="kvcr-gpu-1"):
            dgd_runs.read_claim_templates(custom, "ns", {"kvcr-gpu-1"})


class TestReaper:
    def reap(self, rec: dict, clients: tuple[Mock, Mock], index: Path) -> tuple[list[str], dict]:
        dgd_runs.save_record(rec, index)
        seen: list[dict] = []

        def clients_for(r: dict) -> tuple[Mock, Mock]:
            seen.append(r)
            return clients

        unresolved = dgd_runs.reap(index, now=T0 + datetime.timedelta(hours=1), clients_for=clients_for)
        return unresolved, dgd_runs.latest_records(index)[UID]

    def test_past_deadline_is_deleted_by_uid_and_verified(self, tmp_path: Path) -> None:
        custom, core = fake_clients([live(), not_found()])
        index = tmp_path / "index.jsonl"
        unresolved, rec = self.reap(record(tmp_path / "out", T0), (custom, core), index)
        assert unresolved == [] and rec["status"] == "done"
        assert "deleted by UID precondition" in rec["note"] and "absence verified" in rec["note"]
        kwargs = custom.delete_namespaced_custom_object.call_args.kwargs
        assert kwargs["body"].preconditions.uid == UID
        assert (kwargs["namespace"], kwargs["name"], kwargs["version"]) == ("ns-a", "my-graph", "v1beta1")
        assert core.list_namespaced_pod.call_args.kwargs["namespace"] == "ns-a"
        assert RUN_ID in core.list_namespaced_pod.call_args.kwargs["label_selector"]

    def test_404_is_absent_and_done(self, tmp_path: Path) -> None:
        custom, core = fake_clients([not_found(), not_found()])
        unresolved, rec = self.reap(record(tmp_path / "out", T0), (custom, core), tmp_path / "index.jsonl")
        assert unresolved == [] and rec["status"] == "done" and rec["note"].startswith("already absent (404)")
        custom.delete_namespaced_custom_object.assert_not_called()

    def test_uid_mismatch_is_never_deleted(self, tmp_path: Path) -> None:
        custom, core = fake_clients([live(OTHER_UID)])
        unresolved, rec = self.reap(record(tmp_path / "out", T0), (custom, core), tmp_path / "index.jsonl")
        assert unresolved == [] and rec["status"] == "done" and "UID mismatch" in rec["note"]
        custom.delete_namespaced_custom_object.assert_not_called()

    def test_uid_precondition_conflict_is_mismatch(self, tmp_path: Path) -> None:
        custom, core = fake_clients([live()], delete=client.ApiException(status=409))
        unresolved, rec = self.reap(record(tmp_path / "out", T0), (custom, core), tmp_path / "index.jsonl")
        assert unresolved == [] and rec["status"] == "done" and "409" in rec["note"]

    def test_not_yet_due_is_untouched(self, tmp_path: Path) -> None:
        custom, core = fake_clients([])
        future = T0 + datetime.timedelta(hours=2)
        unresolved, rec = self.reap(record(tmp_path / "out", future), (custom, core), tmp_path / "index.jsonl")
        assert unresolved == [] and rec["status"] == "open"
        custom.get_namespaced_custom_object.assert_not_called()

    def test_done_record_is_untouched(self, tmp_path: Path) -> None:
        custom, core = fake_clients([])
        _, rec = self.reap(record(tmp_path / "out", T0, status="done"), (custom, core), tmp_path / "index.jsonl")
        assert rec["status"] == "done"
        custom.get_namespaced_custom_object.assert_not_called()

    def test_unverified_removal_stays_open(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(dgd_runs, "DRIVER_CLEANUP_TIMEOUT", 0.05)
        custom, core = fake_clients([live()] * 200)
        unresolved, rec = self.reap(record(tmp_path / "out", T0), (custom, core), tmp_path / "index.jsonl")
        assert len(unresolved) == 1 and rec["status"] == "open"

    def test_record_without_context_never_uses_current_context(self, tmp_path: Path) -> None:
        index = tmp_path / "index.jsonl"
        dgd_runs.save_record(record(tmp_path / "out", T0, kube_context=None), index)
        with patch("kubernetes.config.load_kube_config") as load:
            assert len(dgd_runs.reap(index, now=T0 + datetime.timedelta(hours=1))) == 1
        load.assert_not_called()
        assert dgd_runs.latest_records(index)[UID]["status"] == "open"

    def test_uid_mismatch_with_surviving_pods_stays_open(self, tmp_path: Path) -> None:
        custom, core = fake_clients([live(OTHER_UID)], pods=[Mock()])
        unresolved, rec = self.reap(record(tmp_path / "out", T0), (custom, core), tmp_path / "index.jsonl")
        assert len(unresolved) == 1 and rec["status"] == "open"
        assert RUN_ID in core.list_namespaced_pod.call_args.kwargs["label_selector"]
        custom.delete_namespaced_custom_object.assert_not_called()

    def test_409_with_surviving_pods_stays_open(self, tmp_path: Path) -> None:
        custom, core = fake_clients([live()], pods=[Mock()], delete=client.ApiException(status=409))
        unresolved, rec = self.reap(record(tmp_path / "out", T0), (custom, core), tmp_path / "index.jsonl")
        assert len(unresolved) == 1 and rec["status"] == "open"

    def test_reaper_leaves_the_output_record_alone(self, tmp_path: Path) -> None:
        custom, core = fake_clients([not_found(), not_found()])
        out = tmp_path / "out"
        index = tmp_path / "index.jsonl"
        rec = record(out, T0)
        dgd_runs.save_record(rec, index)
        before = (out / "dgd-run.json").read_bytes()
        assert dgd_runs.reap(index, now=T0 + datetime.timedelta(hours=1), clients_for=lambda r: (custom, core)) == []
        assert (out / "dgd-run.json").read_bytes() == before
        assert dgd_runs.latest_records(index)[UID]["status"] == "done"

    def test_corrupt_index_line_is_reported_not_skipped(self, tmp_path: Path) -> None:
        index = tmp_path / "index.jsonl"
        dgd_runs.save_record(record(tmp_path / "out", T0 + datetime.timedelta(days=1)), index)
        with index.open("a") as f:
            f.write('{"uid": "x", "name"\n')
        problems = dgd_runs.reap(index, now=T0)
        assert len(problems) == 1 and f"{index}:2" in problems[0]
        result = CliRunner().invoke(main, ["reap-dgds", "--index", str(index)])
        assert result.exit_code == 1

    def test_status_less_line_does_not_shadow_an_open_record(self, tmp_path: Path) -> None:
        index = tmp_path / "index.jsonl"
        good = record(tmp_path / "out", T0)
        bad = {k: v for k, v in good.items() if k != "status"}
        index.write_text(json.dumps(good) + "\n" + json.dumps(bad) + "\n")
        records, errors = dgd_runs.read_index(index)
        assert records[UID]["status"] == "open" and len(errors) == 1 and ":2:" in errors[0]

    def test_unreadable_index_is_reported(self, tmp_path: Path) -> None:
        index = tmp_path / "index.jsonl"
        index.mkdir()
        assert len(dgd_runs.reap(index)) == 1

    def test_cli_exit_codes(self, tmp_path: Path) -> None:
        index = tmp_path / "index.jsonl"
        index.write_text("")
        assert CliRunner().invoke(main, ["reap-dgds", "--index", str(index)]).exit_code == 0
        dgd_runs.save_record(record(tmp_path / "out", T0, kube_context=None), index)
        assert CliRunner().invoke(main, ["reap-dgds", "--index", str(index)]).exit_code == 1


class TestMarkDone:
    def test_closes_when_dgd_is_absent(self, tmp_path: Path) -> None:
        index = tmp_path / "index.jsonl"
        dgd_runs.save_record(record(tmp_path / "out", T0), index)
        custom, core = fake_clients([not_found()])
        note = dgd_runs.close_record(UID, index, clients_for=lambda r: (custom, core))
        assert "absent (404)" in note and dgd_runs.latest_records(index)[UID]["status"] == "done"

    def test_closes_when_name_holds_another_uid(self, tmp_path: Path) -> None:
        index = tmp_path / "index.jsonl"
        dgd_runs.save_record(record(tmp_path / "out", T0), index)
        custom, core = fake_clients([live(OTHER_UID)], pods=[Mock()])
        assert "1 pod(s)" in dgd_runs.close_record(UID, index, clients_for=lambda r: (custom, core))

    def test_refuses_while_the_dgd_exists(self, tmp_path: Path) -> None:
        index = tmp_path / "index.jsonl"
        dgd_runs.save_record(record(tmp_path / "out", T0), index)
        custom, core = fake_clients([live()])
        with pytest.raises(RuntimeError, match="still exists"):
            dgd_runs.close_record(UID, index, clients_for=lambda r: (custom, core))
        assert dgd_runs.latest_records(index)[UID]["status"] == "open"

    def test_refuses_on_api_error(self, tmp_path: Path) -> None:
        index = tmp_path / "index.jsonl"
        dgd_runs.save_record(record(tmp_path / "out", T0), index)
        custom, core = fake_clients([client.ApiException(status=403)])
        with pytest.raises(client.ApiException):
            dgd_runs.close_record(UID, index, clients_for=lambda r: (custom, core))
        assert dgd_runs.latest_records(index)[UID]["status"] == "open"

    def test_unknown_uid(self, tmp_path: Path) -> None:
        with pytest.raises(LookupError):
            dgd_runs.close_record(UID, tmp_path / "index.jsonl")

    def test_cli_option_reports_failure(self, tmp_path: Path) -> None:
        result = CliRunner().invoke(main, ["reap-dgds", "--index", str(tmp_path / "i.jsonl"), "--mark-done", UID])
        assert result.exit_code == 1


class TestApprovalWrite:
    def args(self, out: Path, **over: Any) -> dict[str, Any]:
        return {
            "output_dir": out,
            "run_name": "s",
            "gpu_count": 2,
            "hard_stop_gpu_hours": 1.0,
            "approved_by": "Kapil",
            "decision_reference": "ref",
            **over,
        }

    def test_written_approval_binds_the_run(self, tmp_path: Path) -> None:
        path = dgd_runs.write_approval(**self.args(tmp_path / "exp"))
        data = json.loads(path.read_text())
        assert data["dgd_safeguards_version"] == dgd_runs.DGD_SAFEGUARDS_VERSION
        assert (data["run_name"], data["output_dir"]) == ("s", str((tmp_path / "exp").resolve()))
        assert dgd_runs.check_gpu_budget(tmp_path / "exp", "s", 1800) == (path, 2)
        assert not [f for f in path.parent.iterdir() if f.name.endswith(".tmp")]

    def test_refuses_to_overwrite(self, tmp_path: Path) -> None:
        path = dgd_runs.write_approval(**self.args(tmp_path))
        before = path.read_text()
        with pytest.raises(FileExistsError):
            dgd_runs.write_approval(**self.args(tmp_path, gpu_count=8))
        assert path.read_text() == before

    @pytest.mark.parametrize(
        "over", [{"gpu_count": 0}, {"hard_stop_gpu_hours": float("inf")}, {"approved_by": " "}, {"run_name": ""}]
    )
    def test_refuses_bad_values(self, tmp_path: Path, over: dict) -> None:
        with pytest.raises(ValueError):
            dgd_runs.write_approval(**self.args(tmp_path, **over))
        assert not (tmp_path / "gpu-approval.json").exists()

    def test_cli(self, tmp_path: Path) -> None:
        argv = [
            "approval-write",
            "--run-name=s",
            f"--output-dir={tmp_path}",
            "--gpu-count=2",
            "--hard-stop-gpu-hours=1.5",
            "--approved-by=Kapil",
            "--decision-reference=ref",
        ]
        assert CliRunner().invoke(main, argv).exit_code == 0
        assert json.loads((tmp_path / "gpu-approval.json").read_text())["hard_stop_gpu_hours"] == 1.5
        assert CliRunner().invoke(main, argv).exit_code == 1


class TestScenarioBudget:
    def test_sum_over_tests_must_fit(self, tmp_path: Path) -> None:
        write_approval(tmp_path, gpu_count=2, hard_stop_gpu_hours=1.5)
        one = ("a", 1800.0, spec_with(comp(1, "2")), None)
        assert dgd_runs.check_scenario_budget(tmp_path, "s", [one]) == 1.0
        with pytest.raises(dgd_runs.GpuBudgetError, match=r"sum over tests \(a 0.5 h x 2; b 0.5 h x 2\) = 2 GPU-h"):
            dgd_runs.check_scenario_budget(tmp_path, "s", [one, ("b", *one[1:])])

    def test_each_dgd_must_fit_gpu_count(self, tmp_path: Path) -> None:
        write_approval(tmp_path, gpu_count=1, hard_stop_gpu_hours=10.0)
        with pytest.raises(dgd_runs.GpuBudgetError, match="requests 2 GPUs"):
            dgd_runs.check_scenario_budget(tmp_path, "s", [("a", 60.0, spec_with(comp(1, "2")), None)])


class TestDeadlineReap:
    def test_spawn_is_detached_with_the_uid_and_deadline(self, tmp_path: Path, no_detached_reap: Mock) -> None:
        index = tmp_path / "idx" / "dgd-runs.jsonl"
        rec = record(tmp_path / "out", T0)
        dgd_runs.spawn_deadline_reap(rec, index)
        (argv,), kwargs = no_detached_reap.call_args
        logs = index.parent / "logs"
        assert argv[1:] == [
            "-m",
            "cloudai",
            "--log-file",
            str(logs / f"reap-{UID}.debug.log"),
            "reap-dgds",
            "--log-file",
            str(logs / f"reap-{UID}.debug.log"),
            "--index",
            str(index),
            "--uid",
            UID,
            "--not-before",
            T0.isoformat(),
        ]
        assert kwargs["start_new_session"] is True and kwargs["close_fds"] is True
        assert kwargs["stdin"] == subprocess.DEVNULL and kwargs["stderr"] == subprocess.STDOUT
        assert kwargs["stdout"].name == str(logs / f"reap-{UID}.log")

    def test_spawn_failure_never_raises(self, tmp_path: Path, no_detached_reap: Mock) -> None:
        no_detached_reap.side_effect = OSError("no fork")
        dgd_runs.spawn_deadline_reap(record(tmp_path / "out", T0), tmp_path / "dgd-runs.jsonl")

    def test_reaps_only_its_uid(self, tmp_path: Path) -> None:
        index = tmp_path / "index.jsonl"
        dgd_runs.save_record(record(tmp_path / "a", T0), index)
        dgd_runs.save_record(record(tmp_path / "b", T0, uid=OTHER_UID), index)
        custom, core = fake_clients([not_found(), not_found()])
        seen: list[str] = []

        def clients_for(r: dict) -> tuple[Mock, Mock]:
            seen.append(r["uid"])
            return custom, core

        assert dgd_runs.reap_uid(UID, index, clients_for=clients_for) == []
        latest = dgd_runs.latest_records(index)
        assert seen == [UID] and latest[UID]["status"] == "done" and latest[OTHER_UID]["status"] == "open"

    def test_already_done_is_a_no_op(self, tmp_path: Path) -> None:
        index = tmp_path / "index.jsonl"
        dgd_runs.save_record(record(tmp_path / "a", T0, status="done"), index)
        before = index.read_text()
        assert dgd_runs.reap_uid(UID, index, clients_for=Mock(side_effect=AssertionError("touched"))) == []
        assert index.read_text() == before

    def test_waits_until_not_before(self, tmp_path: Path) -> None:
        index = tmp_path / "index.jsonl"
        dgd_runs.save_record(record(tmp_path / "a", T0), index)
        clock = [T0 - datetime.timedelta(seconds=150)]
        slept: list[float] = []

        def sleep(seconds: float) -> None:
            slept.append(seconds)
            clock[0] += datetime.timedelta(seconds=seconds)

        custom, core = fake_clients([not_found(), not_found()])
        problems = dgd_runs.reap_uid(
            UID, index, T0, clients_for=lambda r: (custom, core), sleep=sleep, now=lambda: clock[0]
        )
        assert problems == [] and slept == [60.0, 60.0, 30.0]
        assert dgd_runs.latest_records(index)[UID]["status"] == "done"

    def test_cli_uid_and_not_before(self, tmp_path: Path) -> None:
        index = tmp_path / "index.jsonl"
        dgd_runs.save_record(record(tmp_path / "a", T0, status="done"), index)
        base = ["reap-dgds", "--index", str(index), "--uid", UID]
        assert CliRunner().invoke(main, [*base, "--not-before", T0.isoformat()]).exit_code == 0
        assert CliRunner().invoke(main, [*base, "--not-before", "2026-12-21T08:00:00"]).exit_code == 2
        assert CliRunner().invoke(main, ["reap-dgds", "--not-before", T0.isoformat()]).exit_code == 2
        assert CliRunner().invoke(main, [*base, "--now", "--not-before", T0.isoformat()]).exit_code == 2
        assert CliRunner().invoke(main, ["reap-dgds", "--now"]).exit_code == 2

    def test_cleanup_command_reaps_now_by_uid_then_is_idempotent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        index = tmp_path / "index.jsonl"
        rec = record(tmp_path / "a", dgd_runs.utcnow() + datetime.timedelta(days=1))  # deadline not reached yet
        dgd_runs.save_record(rec, index)
        dgd_runs.write_cleanup_command(rec, index)
        line = (tmp_path / "a" / "CLEANUP.txt").read_text()
        assert line.count("\n") == 1 and dgd_runs.cleanup_command(rec, index) == line.strip()
        argv = shlex.split(line)
        assert argv[3:7] == ["reap-dgds", "--uid", UID, "--now"]
        assert argv[argv.index("--kube-context") + 1] == "ctx-a" and argv[argv.index("--namespace") + 1] == "ns-a"
        log = Path(argv[argv.index("--log-file") + 1])
        assert log.is_absolute() and Path(argv[argv.index("--index") + 1]) == index.absolute()
        custom, core = fake_clients([live(), not_found()])
        with patch.object(dgd_runs, "api_clients", return_value=(core, None, custom)) as clients:
            early = CliRunner().invoke(main, [a for a in argv[3:] if a != "--now"])
            assert early.exit_code == 0 and dgd_runs.latest_records(index)[UID]["status"] == "open"
            custom.delete_namespaced_custom_object.assert_not_called()
            result = CliRunner().invoke(main, argv[3:])
            assert result.exit_code == 0, result.output
            assert custom.delete_namespaced_custom_object.call_args.kwargs["body"].preconditions.uid == UID
            assert clients.call_args.args == (Path("/kubeconfig"), "ctx-a")
            assert dgd_runs.latest_records(index)[UID]["status"] == "done"
            again = CliRunner().invoke(main, argv[3:])
        assert again.exit_code == 0 and "already absent" in again.output and "already absent" in log.read_text()
        assert custom.delete_namespaced_custom_object.call_count == 1
        wrong = [*argv[3:], "--namespace", "ns-b"]
        assert CliRunner().invoke(main, wrong).exit_code == 1
        assert not (tmp_path / "debug.log").exists()  # the default top-level log file is never opened

    def test_log_file_is_appended_not_truncated(self, tmp_path: Path) -> None:
        index, log = tmp_path / "index.jsonl", tmp_path / "logs" / "r.log"
        dgd_runs.save_record(record(tmp_path / "a", T0, status="done"), index)
        log.parent.mkdir()
        log.write_text("PRIOR\n")
        args = ["reap-dgds", "--log-file", str(log), "--index", str(index), "--uid", UID, "--now"]
        assert CliRunner().invoke(main, args).exit_code == 0
        text = log.read_text()
        assert text.startswith("PRIOR\n") and "already absent" in text

    def test_now_with_unknown_uid_fails(self, tmp_path: Path) -> None:
        index = tmp_path / "index.jsonl"
        dgd_runs.save_record(record(tmp_path / "a", T0), index)
        args = ["reap-dgds", "--index", str(index), "--uid", "no-such-uid", "--now"]
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 1 and "No run record with uid no-such-uid" in result.output

    @pytest.mark.parametrize(
        "extra",
        [
            ["--mark-done", ""],
            ["--mark-done", " "],
            ["--uid", ""],
            ["--uid", " "],
            ["--uid", UID, "--not-before", ""],
            ["--uid", UID, "--now", "--not-before", ""],
            ["--namespace", ""],
            ["--kube-context", ""],
            ["--uid", UID, "--kube-context", " "],
            ["--uid", UID, "--log-file", ""],
        ],
    )
    def test_empty_values_are_usage_errors_before_reaping(self, tmp_path: Path, extra: list[str]) -> None:
        index = tmp_path / "index.jsonl"
        dgd_runs.save_record(record(tmp_path / "a", T0), index)
        with patch.object(dgd_runs, "api_clients") as clients:
            result = CliRunner().invoke(main, ["reap-dgds", "--index", str(index), *extra])
        assert result.exit_code == 2, result.output
        clients.assert_not_called()
        assert dgd_runs.latest_records(index)[UID]["status"] == "open"

    def test_unwritable_log_file_is_refused(self, tmp_path: Path) -> None:
        blocker = tmp_path / "blocker"
        blocker.write_text("x")
        args = ["reap-dgds", "--log-file", str(blocker / "r.log"), "--index", str(tmp_path / "i.jsonl")]
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 2 and "not writable" in result.output

    def test_mark_done_with_empty_uid_and_uid_is_exclusive(self, tmp_path: Path) -> None:
        args = ["reap-dgds", "--index", str(tmp_path / "i.jsonl"), "--mark-done", "", "--uid", UID]
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 2 and "must not be empty" in result.output

    @staticmethod
    def _aliases(tmp_path: Path, index: Path) -> list[Path]:
        hard = tmp_path / "hard.log"
        os.link(index, hard)
        soft = tmp_path / "soft.log"
        soft.symlink_to(index)
        (tmp_path / "other" / "nested").mkdir(parents=True)
        (tmp_path / "link").symlink_to(tmp_path / "other" / "nested")
        # FileHandler abspath()s "link/.." to tmp_path (the index dir); a symlink-following check sees other/.
        return [index, hard, soft, tmp_path / "sub" / ".." / "index.jsonl", tmp_path / "link" / ".." / "index.jsonl"]

    def test_log_file_must_not_be_the_index(self, tmp_path: Path) -> None:
        index = tmp_path / "index.jsonl"
        dgd_runs.save_record(record(tmp_path / "a", T0), index)
        before = index.read_text()
        for alias in self._aliases(tmp_path, index):
            args = ["reap-dgds", "--index", str(index), "--log-file", str(alias)]
            result = CliRunner().invoke(main, args)
            assert result.exit_code == 2 and "must not be the --index" in result.output, alias
        assert index.read_text() == before

    def test_top_level_log_file_must_not_be_the_index(self, tmp_path: Path) -> None:
        index = tmp_path / "index.jsonl"
        dgd_runs.save_record(record(tmp_path / "a", T0), index)
        before = index.read_text()
        for alias in self._aliases(tmp_path, index):
            result = CliRunner().invoke(main, ["--log-file", str(alias), "reap-dgds", "--index", str(index)])
            assert result.exit_code == 2 and "must not be the --index" in result.output, alias
        assert index.read_text() == before

    def test_top_level_log_file_must_not_be_the_default_index(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        index = tmp_path / "index.jsonl"
        dgd_runs.save_record(record(tmp_path / "a", T0), index)
        before = index.read_text()
        monkeypatch.setenv(dgd_runs.INDEX_ENV, str(index))
        for alias in self._aliases(tmp_path, index):
            result = CliRunner().invoke(main, ["--log-file", str(alias), "run"])
            assert result.exit_code == 2 and "must not be the --index" in result.output, alias
        assert index.read_text() == before

    def test_top_level_index_log_file_is_accepted_with_a_safe_reap_log_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The group handler is delayed and reap-dgds replaces it before any record, so the index is never opened "w".
        index = tmp_path / "index.jsonl"
        dgd_runs.save_record(record(tmp_path / "a", T0), index)
        before = index.read_bytes()
        monkeypatch.setenv(dgd_runs.INDEX_ENV, str(index))
        safe = tmp_path / "safe.log"
        with patch.object(dgd_runs, "reap", return_value=[]) as reap:
            result = CliRunner().invoke(main, ["--log-file", str(index), "reap-dgds", "--log-file", str(safe)])
        assert result.exit_code == 0, result.output
        reap.assert_called_once()
        assert index.read_bytes() == before
        bad = CliRunner().invoke(main, ["--log-file", str(index), "reap-dgds"])
        assert bad.exit_code == 2 and "must not be the --index" in bad.output
        assert index.read_bytes() == before

    def test_root_log_file_default_index_with_other_index_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        default, other = tmp_path / "default.jsonl", tmp_path / "other.jsonl"
        dgd_runs.save_record(record(tmp_path / "a", T0), default)
        dgd_runs.save_record(record(tmp_path / "b", T0), other)
        before = default.read_bytes()
        monkeypatch.setenv(dgd_runs.INDEX_ENV, str(default))
        args = ["--log-file", str(default), "reap-dgds", "--index", str(other), "--uid", "missing"]
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 2 and "must not be the --index" in result.output
        assert default.read_bytes() == before

    @pytest.mark.parametrize("cmd", ["reap-dgds", "run"])
    @pytest.mark.parametrize("with_index", [False, True])
    @pytest.mark.parametrize("env_set", [False, True])
    @pytest.mark.parametrize("log_kind", ["builtin", "env", "explicit"])
    def test_root_log_file_never_aliases_any_index(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log_kind: str, env_set: bool, with_index: bool, cmd: str
    ) -> None:
        if (log_kind == "env" and not env_set) or (log_kind == "explicit" and not (with_index and cmd == "reap-dgds")):
            pytest.skip("combination does not exist")
        home = tmp_path / "home"
        monkeypatch.setenv("HOME", str(home))
        paths = {"builtin": home / ".cloudai" / "dgd-runs.jsonl", "env": tmp_path / "env.jsonl"}
        paths["explicit"] = tmp_path / "explicit.jsonl"
        if env_set:
            monkeypatch.setenv(dgd_runs.INDEX_ENV, str(paths["env"]))
        else:
            monkeypatch.delenv(dgd_runs.INDEX_ENV)
        for path in paths.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"keep\n")
        args = ["--log-file", str(paths[log_kind]), cmd]
        if with_index and cmd == "reap-dgds":
            args += ["--index", str(paths["explicit"]), "--uid", "missing"]
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 2 and "must not be the --index" in result.output, result.output
        assert all(path.read_bytes() == b"keep\n" for path in paths.values())

    def test_index_path_error_is_a_usage_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(dgd_runs.INDEX_ENV, "~nosuchuser-xyz/index.jsonl")
        result = CliRunner().invoke(main, ["--log-file", str(tmp_path / "x.log"), "run"])
        assert result.exit_code == 2 and "cannot compare" in result.output, result.output

    @pytest.mark.parametrize("top_level", [False, True])
    def test_log_file_resolve_error_is_a_usage_error(self, tmp_path: Path, top_level: bool) -> None:
        index = tmp_path / "missing-index.jsonl"
        log = tmp_path / "missing.log"
        args = ["reap-dgds", "--index", str(index)]
        args = ["--log-file", str(log), *args] if top_level else [*args, "--log-file", str(log)]
        with patch.object(Path, "resolve", side_effect=RuntimeError("Symlink loop")):
            result = CliRunner().invoke(main, args)
        assert result.exit_code == 2 and "cannot compare" in result.output, result.output

    @pytest.mark.parametrize("force", [True, False])
    def test_removal_wait_is_doubled_for_now_and_deadline(self, tmp_path: Path, force: bool) -> None:
        index = tmp_path / "index.jsonl"
        dgd_runs.save_record(record(tmp_path / "a", T0), index)
        custom, core = fake_clients([not_found()])
        with patch.object(dgd_runs, "wait_for_dgd_removal") as wait:
            problems = dgd_runs.reap_uid(UID, index, clients_for=lambda r: (custom, core), force=force)
        assert problems == []
        assert wait.call_args.kwargs["timeout"] == 2 * dgd_runs.DRIVER_CLEANUP_TIMEOUT

    def test_unverified_removal_logs_the_cleanup_command(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        index = tmp_path / "index.jsonl"
        rec = record(tmp_path / "a", T0)
        dgd_runs.save_record(rec, index)
        custom, core = fake_clients([not_found()])
        with patch.object(dgd_runs, "wait_for_dgd_removal", side_effect=TimeoutError("still there")):
            problems = dgd_runs.reap_uid(UID, index, clients_for=lambda r: (custom, core), force=True)
        assert problems and dgd_runs.latest_records(index)[UID]["status"] == "open"
        errors = [r for r in caplog.records if r.levelname == "ERROR" and "run this to retry" in r.getMessage()]
        assert errors and dgd_runs.cleanup_command(rec, index) in errors[0].getMessage()

    def test_stale_cleanup_file_is_not_reported_as_written(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        index = tmp_path / "index.jsonl"
        rec = record(tmp_path / "a", T0)
        (tmp_path / "a" / "CLEANUP.txt").write_text("some other command\n")
        caplog.set_level("INFO")
        dgd_runs.write_cleanup_command(rec, index)
        assert (tmp_path / "a" / "CLEANUP.txt").read_text() == "some other command\n"
        assert any(r.levelname == "ERROR" and "different command" in r.getMessage() for r in caplog.records)
        assert not any("also in" in r.getMessage() for r in caplog.records)
        caplog.clear()
        (tmp_path / "b").mkdir()
        rec_b = record(tmp_path / "b", T0)
        dgd_runs.write_cleanup_command(rec_b, index)
        dgd_runs.write_cleanup_command(rec_b, index)  # same command again: ok
        assert not any(r.levelname == "ERROR" for r in caplog.records)

    def test_cleanup_command_never_depends_on_path(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        argv = shlex.split(dgd_runs.cleanup_command(record(tmp_path / "a", T0), Path("rel-index.jsonl")))
        assert argv[:3] == [sys.executable, "-m", "cloudai"] and argv[0] != "cloudai"
        assert Path(argv[argv.index("--index") + 1]) == (tmp_path / "rel-index.jsonl").absolute()


@pytest.fixture
def owned_scenario(base_tr: TestRun) -> TestScenario:
    base_tr.test = AIDynamoK8sTestDefinition(
        name="dgd",
        description="d",
        test_template_name="AIDynamoK8s",
        cmd_args=AIDynamoK8sCmdArgs(
            dgd_template=Path("tests/workloads/ai_dynamo_k8s/dgd_with_aiperf.yaml"),
            dgd_name="my-graph",
            image="img@sha256:abc",
            model="Org/Model",
        ),
    )
    base_tr.time_limit = "30m"
    base_tr.output_path.mkdir(parents=True, exist_ok=True)
    return TestScenario(name="s", test_runs=[base_tr])


class TestRunnerIntegration:
    def make_runner(self, k8s_system: KubernetesSystem, scenario: TestScenario, tmp_path: Path) -> KubernetesRunner:
        k8s_system.kube_context = "test-context"
        return KubernetesRunner(mode="run", system=k8s_system, test_scenario=scenario, output_path=tmp_path / "sc")

    def test_constructor_does_not_check_the_approval(
        self, k8s_system: KubernetesSystem, owned_scenario: TestScenario, tmp_path: Path
    ) -> None:
        self.make_runner(k8s_system, owned_scenario, tmp_path)

    def test_create_refuses_without_approval(
        self, k8s_system: KubernetesSystem, owned_scenario: TestScenario, tmp_path: Path
    ) -> None:
        runner = self.make_runner(k8s_system, owned_scenario, tmp_path)
        create = Mock()
        with (
            patch.object(dgd_runs, "reap", return_value=[]),
            pytest.raises(dgd_runs.GpuBudgetError, match=r"No gpu-appro"),
        ):
            self.submit(runner, owned_scenario.test_runs[0], create)
        create.assert_not_called()

    def test_create_refuses_over_cap(
        self, k8s_system: KubernetesSystem, owned_scenario: TestScenario, tmp_path: Path
    ) -> None:
        write_approval(k8s_system.output_path, gpu_count=8, hard_stop_gpu_hours=1.0)
        runner = self.make_runner(k8s_system, owned_scenario, tmp_path)
        create = Mock()
        with patch.object(dgd_runs, "reap", return_value=[]), pytest.raises(dgd_runs.GpuBudgetError, match="exceeds"):
            self.submit(runner, owned_scenario.test_runs[0], create)
        create.assert_not_called()

    def test_dry_run_needs_no_approval(
        self, k8s_system: KubernetesSystem, owned_scenario: TestScenario, tmp_path: Path
    ) -> None:
        KubernetesRunner(mode="dry-run", system=k8s_system, test_scenario=owned_scenario, output_path=tmp_path / "s")

    def test_create_writes_record_and_index(
        self,
        k8s_system: KubernetesSystem,
        owned_scenario: TestScenario,
        tmp_path: Path,
        isolated_dgd_runs_index: Path,
    ) -> None:
        write_approval(k8s_system.output_path, gpu_count=8, hard_stop_gpu_hours=8.0)
        runner = self.make_runner(k8s_system, owned_scenario, tmp_path)
        tr = owned_scenario.test_runs[0]
        created = {"metadata": {"name": "my-graph", "uid": UID, "labels": {RUN_ID_LABEL: RUN_ID}}}

        def fake_create(spec: dict, on_created: Callable[[dict], None]) -> dict:
            on_created(created)
            return created

        with (
            patch.object(dgd_runs, "reap", return_value=[]) as mock_reap,
            patch.object(KubernetesSystem, "create_owned_dgd", side_effect=fake_create),
        ):
            runner._submit_test(tr)
        mock_reap.assert_called_once()
        rec = json.loads((tr.output_path / "dgd-run.json").read_text())
        assert (rec["uid"], rec["gpu_count"], rec["status"], rec["namespace"]) == (UID, 4, "open", "test-namespace")
        t0 = datetime.datetime.fromisoformat(rec["t0"])
        assert datetime.datetime.fromisoformat(rec["deadline"]) - t0 == datetime.timedelta(minutes=30)
        assert json.loads(isolated_dgd_runs_index.read_text().splitlines()[-1]) == rec

    def test_scenario_sum_over_cap_refuses_before_any_create(
        self, k8s_system: KubernetesSystem, owned_scenario: TestScenario, tmp_path: Path
    ) -> None:
        # Each test alone fits (0.5 h x 4 GPUs = 2 GPU-h <= 3); the two together (4 GPU-h) do not.
        write_approval(k8s_system.output_path, gpu_count=8, hard_stop_gpu_hours=3.0)
        second = deepcopy(owned_scenario.test_runs[0])
        second.name = "second"
        owned_scenario.test_runs.append(second)
        runner = self.make_runner(k8s_system, owned_scenario, tmp_path)
        create = Mock()
        with patch.object(dgd_runs, "reap", return_value=[]), pytest.raises(dgd_runs.GpuBudgetError, match="sum over"):
            self.submit(runner, owned_scenario.test_runs[0], create)
        create.assert_not_called()

    def test_later_creates_of_the_same_run_share_the_cap(
        self, k8s_system: KubernetesSystem, owned_scenario: TestScenario, tmp_path: Path
    ) -> None:
        # As DSE steps do: the same runner creates again. Each create alone fits (2 GPU-h <= 3), two do not.
        write_approval(k8s_system.output_path, gpu_count=8, hard_stop_gpu_hours=3.0)
        runner = self.make_runner(k8s_system, owned_scenario, tmp_path)
        tr = owned_scenario.test_runs[0]
        created = {"metadata": {"name": "my-graph", "uid": UID, "labels": {RUN_ID_LABEL: RUN_ID}}}
        with patch.object(dgd_runs, "reap", return_value=[]):
            self.submit(runner, tr, self.create_with(created))
            create = Mock()
            with pytest.raises(dgd_runs.GpuBudgetError, match="already committed by this run"):
                self.submit(runner, tr, create)
        create.assert_not_called()

    def test_approval_bound_to_another_run_refuses(
        self, k8s_system: KubernetesSystem, owned_scenario: TestScenario, tmp_path: Path
    ) -> None:
        write_approval(k8s_system.output_path, "another-scenario", gpu_count=8, hard_stop_gpu_hours=8.0)
        runner = self.make_runner(k8s_system, owned_scenario, tmp_path)
        create = Mock()
        with patch.object(dgd_runs, "reap", return_value=[]), pytest.raises(dgd_runs.GpuBudgetError, match="names run"):
            self.submit(runner, owned_scenario.test_runs[0], create)
        create.assert_not_called()

    def test_approval_in_parent_dir_only_refuses(
        self, k8s_system: KubernetesSystem, owned_scenario: TestScenario, tmp_path: Path
    ) -> None:
        write_approval(k8s_system.output_path.parent, gpu_count=8, hard_stop_gpu_hours=8.0)
        runner = self.make_runner(k8s_system, owned_scenario, tmp_path)
        create = Mock()
        with patch.object(dgd_runs, "reap", return_value=[]), pytest.raises(dgd_runs.GpuBudgetError, match="No gpu-"):
            self.submit(runner, owned_scenario.test_runs[0], create)
        create.assert_not_called()

    def test_create_records_marker_and_schedules_the_deadline_reap(
        self, k8s_system: KubernetesSystem, owned_scenario: TestScenario, tmp_path: Path, no_detached_reap: Mock
    ) -> None:
        self.approve(k8s_system)
        no_detached_reap.side_effect = OSError("no fork")  # a failed spawn does not fail the run
        runner = self.make_runner(k8s_system, owned_scenario, tmp_path)
        tr = owned_scenario.test_runs[0]
        created = {"metadata": {"name": "my-graph", "uid": UID, "labels": {RUN_ID_LABEL: RUN_ID}}}
        with patch.object(dgd_runs, "reap", return_value=[]):
            self.submit(runner, tr, self.create_with(created))
        rec = json.loads((tr.output_path / "dgd-run.json").read_text())
        assert (rec["dgd_safeguards_version"], rec["run_name"]) == (dgd_runs.DGD_SAFEGUARDS_VERSION, "s")
        assert rec["approval"] == str(k8s_system.output_path.resolve() / "gpu-approval.json")
        (argv,), _ = no_detached_reap.call_args
        assert argv[argv.index("--uid") + 1] == UID and argv[argv.index("--not-before") + 1] == rec["deadline"]
        assert (tr.output_path / "CLEANUP.txt").read_text().strip() == dgd_runs.cleanup_command(rec)

    def submit(self, runner: KubernetesRunner, tr: TestRun, create: Mock) -> None:
        with patch.object(KubernetesSystem, "create_owned_dgd", create):
            runner._submit_test(tr)

    def approve(self, k8s_system: KubernetesSystem, gpus: int = 8) -> None:
        write_approval(k8s_system.output_path, gpu_count=gpus, hard_stop_gpu_hours=8.0)

    def create_with(self, created: dict) -> Mock:
        def fake_create(spec: dict, on_created: Callable[[dict], None]) -> dict:
            on_created(created)
            return created

        return Mock(side_effect=fake_create)

    def test_created_dgd_write_failure_deletes_by_uid(
        self, k8s_system: KubernetesSystem, owned_scenario: TestScenario, tmp_path: Path, isolated_dgd_runs_index: Path
    ) -> None:
        self.approve(k8s_system)
        runner = self.make_runner(k8s_system, owned_scenario, tmp_path)
        created = {"metadata": {"name": "my-graph", "uid": UID, "labels": {RUN_ID_LABEL: RUN_ID}}}
        with (
            patch.object(dgd_runs, "reap", return_value=[]),
            patch.object(Path, "replace", side_effect=OSError("disk")),
            patch.object(KubernetesSystem, "_delete_dgd_by_uid") as delete,
            pytest.raises(OSError, match="disk"),
        ):
            self.submit(runner, owned_scenario.test_runs[0], self.create_with(created))
        assert delete.call_args.args[:3][::2] == ("my-graph", UID)

    def test_created_without_uid_is_never_deleted_by_name(
        self, k8s_system: KubernetesSystem, owned_scenario: TestScenario, tmp_path: Path, isolated_dgd_runs_index: Path
    ) -> None:
        self.approve(k8s_system)
        runner = self.make_runner(k8s_system, owned_scenario, tmp_path)
        created = {"metadata": {"name": "my-graph", "labels": {RUN_ID_LABEL: RUN_ID}}}
        with (
            patch.object(dgd_runs, "reap", return_value=[]),
            patch.object(KubernetesSystem, "_delete_dgd_by_uid") as delete,
            pytest.raises(RuntimeError, match=r"my-graph.*without a UID"),
        ):
            self.submit(runner, owned_scenario.test_runs[0], self.create_with(created))
        delete.assert_not_called()

    def test_unverified_expired_record_refuses_create(
        self, k8s_system: KubernetesSystem, owned_scenario: TestScenario, tmp_path: Path
    ) -> None:
        self.approve(k8s_system)
        runner = self.make_runner(k8s_system, owned_scenario, tmp_path)
        create = Mock()
        problem = [f"DGD 'old-graph' (uid={OTHER_UID}): 403"]
        with (
            patch.object(dgd_runs, "reap", return_value=problem),
            pytest.raises(RuntimeError, match=f"old-graph.*{OTHER_UID}"),
        ):
            self.submit(runner, owned_scenario.test_runs[0], create)
        create.assert_not_called()

    def test_reap_runs_before_the_driver_deadline_starts(
        self, k8s_system: KubernetesSystem, owned_scenario: TestScenario, tmp_path: Path
    ) -> None:
        # The driver directory is the first thing the driver path creates, right before its deadline starts.
        tr = owned_scenario.test_runs[0]
        tr.test.cmd_args.driver = "dram_guard"
        self.approve(k8s_system)
        runner = self.make_runner(k8s_system, owned_scenario, tmp_path)
        seen: list[bool] = []

        def reap() -> list[str]:
            seen.append((tr.output_path / "driver").exists())
            return []

        with patch.object(dgd_runs, "reap", side_effect=reap), pytest.raises(RuntimeError, match="reached create"):
            self.submit(runner, tr, Mock(side_effect=RuntimeError("reached create")))
        assert seen == [False]

    def test_index_read_error_refuses_create(
        self, k8s_system: KubernetesSystem, owned_scenario: TestScenario, tmp_path: Path, isolated_dgd_runs_index: Path
    ) -> None:
        self.approve(k8s_system)
        isolated_dgd_runs_index.write_text("{not json\n")
        runner = self.make_runner(k8s_system, owned_scenario, tmp_path)
        create = Mock()
        with pytest.raises(RuntimeError, match="unreadable run record"):
            self.submit(runner, owned_scenario.test_runs[0], create)
        create.assert_not_called()

    def test_not_yet_due_record_does_not_block(
        self, k8s_system: KubernetesSystem, owned_scenario: TestScenario, tmp_path: Path
    ) -> None:
        self.approve(k8s_system)
        dgd_runs.save_record(record(tmp_path / "old", dgd_runs.utcnow() + datetime.timedelta(hours=1)))
        runner = self.make_runner(k8s_system, owned_scenario, tmp_path)
        create = Mock(side_effect=RuntimeError("reached create"))
        with pytest.raises(RuntimeError, match="reached create"):
            self.submit(runner, owned_scenario.test_runs[0], create)

    def test_unwritable_index_refuses_before_create(
        self,
        k8s_system: KubernetesSystem,
        owned_scenario: TestScenario,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self.approve(k8s_system)
        blocked = tmp_path / "blocked"
        blocked.write_text("a file, not a directory")
        monkeypatch.setenv(dgd_runs.INDEX_ENV, str(blocked / "index.jsonl"))
        runner = self.make_runner(k8s_system, owned_scenario, tmp_path)
        create = Mock()
        with patch.object(dgd_runs, "reap", return_value=[]), pytest.raises(OSError):
            self.submit(runner, owned_scenario.test_runs[0], create)
        create.assert_not_called()

    def test_record_failure_after_create_deletes_by_uid_and_raises(
        self, k8s_system: KubernetesSystem, owned_scenario: TestScenario, tmp_path: Path
    ) -> None:
        self.approve(k8s_system)
        runner = self.make_runner(k8s_system, owned_scenario, tmp_path)
        created = {"metadata": {"name": "my-graph", "uid": UID, "labels": {RUN_ID_LABEL: RUN_ID}}}

        def fake_create(spec: dict, on_created: Callable[[dict], None]) -> dict:
            on_created(created)
            return created

        with (
            patch.object(dgd_runs, "reap", return_value=[]),
            patch.object(dgd_runs, "save_record", side_effect=OSError("disk full")),
            patch.object(KubernetesSystem, "_delete_dgd_by_uid") as delete,
            pytest.raises(OSError, match="disk full"),
        ):
            self.submit(runner, owned_scenario.test_runs[0], Mock(side_effect=fake_create))
        assert delete.call_args.args[:3] == ("my-graph", "v1beta1", UID)

    def test_dse_copy_of_the_test_run_still_gets_a_record(
        self, k8s_system: KubernetesSystem, owned_scenario: TestScenario, tmp_path: Path
    ) -> None:
        self.approve(k8s_system)
        runner = self.make_runner(k8s_system, owned_scenario, tmp_path)
        copy = deepcopy(owned_scenario.test_runs[0])
        copy.output_path = tmp_path / "step-2"
        copy.output_path.mkdir()
        created = {"metadata": {"name": "my-graph", "uid": UID, "labels": {RUN_ID_LABEL: RUN_ID}}}

        def fake_create(spec: dict, on_created: Callable[[dict], None]) -> dict:
            on_created(created)
            return created

        with patch.object(dgd_runs, "reap", return_value=[]):
            self.submit(runner, copy, Mock(side_effect=fake_create))
        assert json.loads((copy.output_path / "dgd-run.json").read_text())["gpu_count"] == 4

    def test_dgd_requesting_more_than_approved_refuses(
        self, k8s_system: KubernetesSystem, owned_scenario: TestScenario, tmp_path: Path
    ) -> None:
        self.approve(k8s_system, gpus=2)
        runner = self.make_runner(k8s_system, owned_scenario, tmp_path)
        create = Mock()
        with (
            patch.object(dgd_runs, "reap", return_value=[]),
            pytest.raises(dgd_runs.GpuBudgetError, match="requests 4"),
        ):
            self.submit(runner, owned_scenario.test_runs[0], create)
        create.assert_not_called()


class TestIbCounters:
    def test_delta_recorded(self, k8s_system: KubernetesSystem, tmp_path: Path) -> None:
        job = Mock()
        job.test_run.output_path = tmp_path
        before = {"decode": {"pod": "d", "counters": {"mlx5_0 1 port_rcv_data": 10}}}
        after = {"decode": {"pod": "d", "counters": {"mlx5_0 1 port_rcv_data": 110}}}
        k8s_system._record_ib_counters(job, before, after)
        data = json.loads((tmp_path / "ib-counters.json").read_text())
        assert data["ib_counters"] == {"decode": {"mlx5_0 1 port_rcv_data": 100}}

    def test_unreadable_is_unavailable_with_reason(self, k8s_system: KubernetesSystem, tmp_path: Path) -> None:
        job = Mock()
        job.test_run.output_path = tmp_path
        sample = {"decode": {"pod": "d", "counters": {}, "errors": ["ERR mlx5_0 1 port_rcv_data cat: no such file"]}}
        k8s_system._record_ib_counters(job, sample, sample)
        data = json.loads((tmp_path / "ib-counters.json").read_text())
        assert data["ib_counters"] == "unavailable" and data["reason"]
        assert "no such file" in data["before"]["decode"]["errors"][0]


@pytest.mark.parametrize("with_top_level", [True, False])
def test_aiperf_wrapper_selects_profiling_report(tmp_path: Path, with_top_level: bool) -> None:
    fake = tmp_path / "fake-aiperf"
    top = 'echo profiling > "$a/profile_export_aiperf.csv"; ' if with_top_level else ""
    fake.write_text(
        "#!/bin/sh\n"
        'while [ $# -gt 0 ]; do [ "$1" = --artifact-dir ] && a="$2"; shift; done\n'
        'mkdir -p "$a/phases/warmup" "$a/phases/profiling"\n'
        'echo warmup > "$a/phases/warmup/profile_export_aiperf.csv"\n'
        f'{top}echo profiling > "$a/phases/profiling/profile_export_aiperf.csv"\n'
    )
    fake.chmod(0o755)
    result_dir = tmp_path / "res"
    result_dir.mkdir()
    wrapper = ["bash", str(AIPERF_SH), "--result-dir", str(result_dir), "--model", "m", "--cmd", str(fake)]
    subprocess.run(
        [*wrapper, "--", "--concurrency", "1"],
        check=True,
        capture_output=True,
    )
    assert (result_dir / "benchmark_report.csv").read_text() == "profiling\n"


def test_read_index_reports_a_permission_error_on_exists(tmp_path: Path) -> None:
    with patch.object(Path, "exists", side_effect=PermissionError("denied")):
        records, errors = dgd_runs.read_index(tmp_path / "index.jsonl")
    assert records == {} and "cannot read the run index" in errors[0]


def test_log_cleanup_hint_swallows_permission_error(tmp_path: Path) -> None:
    job = Mock()
    job.test_run.output_path = tmp_path
    with patch.object(Path, "is_file", side_effect=PermissionError("denied")):
        KubernetesSystem._log_cleanup_hint(job)  # must not raise
