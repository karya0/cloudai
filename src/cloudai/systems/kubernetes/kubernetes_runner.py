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

import datetime
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import cast

from cloudai.core import BaseJob, BaseRunner, JobStatusResult, System, TestRun, TestScenario
from cloudai.models.output import Run, Status
from cloudai.output import elapsed_seconds
from cloudai.util import parse_time_limit

from . import dgd_runs
from .kubernetes_job import RUN_ID_LABEL, KubernetesJob
from .kubernetes_system import DgdCleanupError, KubernetesSystem, _retry_transient

CREATED_DGD_FILE_NAME = "created-dgd.json"


def _is_owned_dgd(tr: TestRun) -> bool:
    from cloudai.workloads.ai_dynamo_k8s import AIDynamoK8sTestDefinition

    return isinstance(tr.test, AIDynamoK8sTestDefinition)


def _driver_test(tr: TestRun) -> bool:
    from cloudai.workloads.ai_dynamo_k8s import AIDynamoK8sTestDefinition

    return isinstance(tr.test, AIDynamoK8sTestDefinition) and tr.test.cmd_args.driver is not None


class KubernetesRunner(BaseRunner):
    """Implementation of the Runner for a system using Kubernetes."""

    def __init__(self, mode: str, system: System, test_scenario: TestScenario, output_path: Path) -> None:
        super().__init__(mode, system, test_scenario, output_path)
        self._deadlines: dict[TestRun, float] = {}
        self._scenario_budget_checked = False
        self._committed_gpu_hours = 0.0
        tests = self.test_scenario.test_runs
        if len(tests) > 1 and any(_driver_test(tr) for tr in tests):
            raise ValueError("A Kubernetes scenario with a Dynamo experiment driver must contain exactly one test")

    def get_run_output(self, job: BaseJob, tr: TestRun, result: JobStatusResult | None = None) -> Run | None:
        """Record the status and artifact path of a Dynamo experiment driver."""
        if not _driver_test(tr):
            return None
        start = cast(KubernetesJob, job).start
        finish = datetime.datetime.now(datetime.timezone.utc) if result is not None else None
        status: Status = "running"
        if result is not None:
            status = "completed" if result.is_successful else "failed"
        return Run(
            path=str(tr.output_path.absolute()),
            jobid=str(job.id),
            status=status,
            start=start,
            finish=finish,
            duration=elapsed_seconds(start, finish),
            iteration=tr.current_iteration,
            step=tr.step,
        )

    def _submit_test(self, tr: TestRun) -> KubernetesJob:
        logging.info(f"Running test: {tr.name}")
        tr.output_path = self.get_job_output_path(tr)
        if _driver_test(tr) and (not tr.time_limit or parse_time_limit(tr.time_limit).total_seconds() <= 0):
            raise ValueError("A Dynamo experiment driver requires a positive time_limit")
        job_name = tr.name.replace(".", "-").lower()
        job_spec = self.get_json_gen_strategy(self.system, tr).gen_json()
        job_kind = job_spec.get("kind", "").lower()
        api_version = job_spec.get("apiVersion", "")
        logging.debug(f"Generated JSON string for test {tr.name}: {job_spec}")

        if self.mode == "run" and _is_owned_dgd(tr):
            return self._create_owned_dgd(tr, job_spec, job_kind, api_version)

        if self.mode == "run":
            k8s_system: KubernetesSystem = cast(KubernetesSystem, self.system)
            job_name = k8s_system.create_job(job_spec)

        job = KubernetesJob(tr, id=job_name, name=job_name, kind=job_kind, api_version=api_version)

        return job

    def _create_owned_dgd(self, tr: TestRun, job_spec: dict, job_kind: str, api_version: str) -> KubernetesJob:
        k8s_system: KubernetesSystem = cast(KubernetesSystem, self.system)
        if not k8s_system.kube_context:
            raise RuntimeError("ai_dynamo_k8s requires 'kube_context' in the system config to pin the cluster.")
        if tr.iterations > 1:
            raise RuntimeError("ai_dynamo_k8s supports iterations = 1 only (the DGD delete is asynchronous).")

        # Earlier graphs past their deadline go first, before this run's deadline starts. One that cannot be
        # verified gone (or an unreadable index) refuses the create; a not-yet-due record does not.
        try:
            problems = dgd_runs.reap()
        except Exception as exc:
            problems = [f"reap pass failed: {type(exc).__name__}: {exc}"]
        if problems:
            raise RuntimeError(
                "Refusing to create a DynamoGraphDeployment: an earlier run's graph or the run index could not be "
                "verified:\n  " + "\n  ".join(problems) + "\nFix it, or close a record after checking the graph is "
                "gone with: cloudai reap-dgds --mark-done <uid>"
            )
        approval, gpu_count = self._check_budget(k8s_system, tr, job_spec)
        limit = parse_time_limit(tr.time_limit).total_seconds() if tr.time_limit else None
        # A graph is never created unless its index entry can be written.
        dgd_runs.check_index_writable()

        # One T0 for the in-process deadline and the recorded one.
        t0_mono, t0 = time.monotonic(), dgd_runs.utcnow()
        deadline = None
        start = None
        if _driver_test(tr):
            from cloudai.workloads.ai_dynamo_k8s import AIDynamoK8sTestDefinition

            tdef = cast(AIDynamoK8sTestDefinition, tr.test)
            marker = tr.output_path / tdef.success_marker
            if marker.exists() or marker.is_symlink():
                raise FileExistsError(f"Dynamo experiment result already exists: {marker}")
            # Exclusive creation fences a second invocation against the same output directory.
            (tr.output_path / "driver").mkdir()
            assert limit
            deadline = t0_mono + limit
            start = t0

        def make_job(created: dict) -> KubernetesJob:
            meta = created["metadata"]
            return KubernetesJob(
                tr,
                id=meta["name"],
                name=meta["name"],
                kind=job_kind,
                api_version=api_version,
                uid=meta["uid"],
                run_id=job_spec["metadata"]["labels"][RUN_ID_LABEL],
                start=start,
            )

        created = self._create_dgd_and_record_failure(tr, job_spec, deadline, make_job, t0, gpu_count, approval)
        if deadline is not None:
            self._deadlines[tr] = deadline
        elif limit:
            self._deadlines[tr] = t0_mono + limit
        return make_job(created)

    def _check_budget(self, k8s_system: KubernetesSystem, tr: TestRun, job_spec: dict) -> tuple[Path, int]:
        """Check the approval in the run's own --output-dir (bound to this scenario and dir) before a create."""
        system_out = Path(k8s_system.output_path)
        if not self._scenario_budget_checked:
            self._check_scenario_budget(k8s_system, system_out)
        # Every create must fit the approval: the DGD's own GPU request, not a cached count.
        limit = parse_time_limit(tr.time_limit).total_seconds() if tr.time_limit else None
        templates = dgd_runs.read_claim_templates(
            k8s_system.custom_objects_api, k8s_system.default_namespace, dgd_runs.claim_template_names(job_spec)
        )
        approval, gpus = dgd_runs.check_gpu_budget(
            system_out, self.test_scenario.name, limit, job_spec, templates, self._committed_gpu_hours
        )
        # Counted from here on, created or not: every later create of this process fits what is left of the cap.
        assert limit
        self._committed_gpu_hours += limit / 3600 * gpus
        return approval, gpus

    def _check_scenario_budget(self, k8s_system: KubernetesSystem, system_out: Path) -> None:
        """Before the first create: the scenario's DGD tests together must fit the approval's GPU-hour cap."""
        from cloudai.workloads.ai_dynamo_k8s.kubernetes_json_gen_strategy import AIDynamoK8sJsonGenStrategy

        planned: list[dgd_runs.PlannedDgd] = []
        for other in self.test_scenario.test_runs:
            if not _is_owned_dgd(other):
                continue
            if other.iterations > 1:
                raise dgd_runs.GpuBudgetError(
                    f"test {other.name!r}: ai_dynamo_k8s supports iterations = 1 only; refusing to create"
                )
            spec = cast(AIDynamoK8sJsonGenStrategy, self.get_json_gen_strategy(k8s_system, other)).render()
            templates = dgd_runs.read_claim_templates(
                k8s_system.custom_objects_api, k8s_system.default_namespace, dgd_runs.claim_template_names(spec)
            )
            limit = parse_time_limit(other.time_limit).total_seconds() if other.time_limit else None
            planned.append((other.name, limit, spec, templates))
        total = dgd_runs.check_scenario_budget(system_out, self.test_scenario.name, planned)
        logging.info(f"Scenario {self.test_scenario.name!r} may spend {total:.4g} GPU-h of its approval")
        self._scenario_budget_checked = True

    def _create_dgd_and_record_failure(
        self,
        tr: TestRun,
        job_spec: dict,
        deadline: float | None,
        make_job: Callable[[dict], KubernetesJob],
        t0: datetime.datetime,
        gpu_count: int,
        approval: Path,
    ) -> dict:
        k8s_system = cast(KubernetesSystem, self.system)
        accepted_job: KubernetesJob | None = None

        def persist(created: dict) -> None:
            nonlocal accepted_job
            try:
                if deadline is not None:
                    accepted_job = make_job(created)
                path = tr.output_path / CREATED_DGD_FILE_NAME
                tmp = path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(created, indent=2, default=str))
                tmp.replace(path)
                assert tr.time_limit  # checked with the GPU-hour cap at create (_create_owned_dgd)
                record = dgd_runs.new_record(
                    created=created,
                    system=k8s_system,
                    api_version=job_spec.get("apiVersion", ""),
                    t0=t0,
                    time_limit_seconds=parse_time_limit(tr.time_limit).total_seconds(),
                    gpu_count=gpu_count,
                    output_path=tr.output_path,
                    run_name=self.test_scenario.name,
                    approval=approval,
                )
                dgd_runs.save_record(record)
            except Exception:
                # Fail closed: a graph without a recoverable index entry must not run. Delete it by the UID in hand.
                name, uid = created["metadata"].get("name"), created["metadata"].get("uid")
                if not uid:
                    # Never delete by name: that could remove another graph. Needs manual cleanup.
                    logging.exception(f"Cannot record DynamoGraphDeployment run {name}; it has no UID, NOT deleting")
                    raise RuntimeError(
                        f"DynamoGraphDeployment '{name}' was created without a UID and cannot be recorded; "
                        "delete it by hand"
                    ) from None
                logging.exception(f"Cannot record DynamoGraphDeployment run {name}; deleting it by UID")
                try:
                    version = k8s_system._dgd_version(job_spec.get("apiVersion", ""))
                    k8s_system.delete_dgd_without_job(name, version, uid)
                except Exception:
                    logging.exception(f"Failed to delete DynamoGraphDeployment '{name}' (uid={uid}); delete it by hand")
                raise
            # Outside the try: a failed spawn never fails the run (it only logs; the wake reaper still covers it).
            dgd_runs.spawn_deadline_reap(record)
            dgd_runs.write_cleanup_command(record)

        try:
            if deadline is None:
                return k8s_system.create_owned_dgd(job_spec, on_created=persist)
            return k8s_system.create_owned_dgd(job_spec, on_created=persist, deadline=deadline)
        except BaseException as exc:
            if k8s_system._unknown_create:
                dgd_runs.write_unknown_create(tr.output_path, k8s_system._unknown_create)
            if accepted_job is not None:
                # create_owned_dgd already handles UID-fenced cleanup on this path.
                self._record_driver_failure(accepted_job, exc)
            raise

    def monitor_jobs(self) -> int:
        self._enforce_time_limits()
        if self.mode == "run":
            for job in list(self.jobs):
                k_job = cast(KubernetesJob, job)
                if _driver_test(job.test_run) and not k_job.driver_started:
                    self._run_driver(k_job)
        return super().monitor_jobs()

    def _run_driver(self, job: KubernetesJob) -> None:
        from cloudai.workloads.ai_dynamo_k8s import AIDynamoK8sTestDefinition
        from cloudai.workloads.ai_dynamo_k8s.drivers import get_driver
        from cloudai.workloads.ai_dynamo_k8s.drivers.base import DriverContext

        system = cast(KubernetesSystem, self.system)
        tr = job.test_run
        test = cast(AIDynamoK8sTestDefinition, tr.test)
        job.driver_started = True
        try:
            if not (job.uid and job.run_id and system.kube_context):
                raise RuntimeError("Dynamo driver requires a recorded DGD UID, run ID and Kubernetes context")
            name = test.cmd_args.driver
            assert name is not None
            driver = get_driver(name)
            ctx = DriverContext(
                name=job.name,
                uid=job.uid,
                namespace=system.default_namespace,
                api_version=job.api_version,
                run_id=job.run_id,
                core_v1=system.core_v1,
                custom_objects_api=system.custom_objects_api,
                output_dir=tr.output_path / "driver",
                deadline=self._deadlines[tr],
                kube_config_path=system.effective_kube_config_path,
                kube_context=system.kube_context,
                cancelled=lambda: self.shutting_down,
            )
            # Each attempt takes its timeout from what is left, so the deadline or a cancel ends the retries.
            _retry_transient("Identity check", lambda: system.check_owned_dgd_identity(job, ctx.request_timeout()))
            driver.run(ctx, driver.DriverArgs.model_validate(test.cmd_args.driver_args))
            ctx.timeout()
        except BaseException as exc:
            if not job.cleanup_verified:
                system.collect_driver_logs(job)
            try:
                system.delete_owned_dgd(job)
            except Exception:
                logging.exception("Failed to clean up Dynamo experiment %s", job.name)
            self._record_driver_failure(job, exc)
            raise
        try:
            system.collect_driver_logs(job)
            system.delete_owned_dgd(job)
            if self.shutting_down:
                raise InterruptedError("Dynamo experiment driver was cancelled")
            # Mark completion only after the driver succeeds and teardown is verified.
            with (tr.output_path / test.success_marker).open("x"):
                pass
        except BaseException as exc:
            self._record_driver_failure(job, exc)
            raise

    def _record_driver_failure(self, job: KubernetesJob, exc: BaseException) -> None:
        message = f"{type(exc).__name__}: {exc}"
        try:
            (job.test_run.output_path / "driver" / "driver-error.txt").write_text(f"{message}\n", encoding="utf-8")
        except (OSError, UnicodeError):
            logging.exception("Failed to record Dynamo experiment error for %s", job.name)
        try:
            self.update_run_output(job, JobStatusResult(False, error_message=message))
        except Exception:
            logging.exception("Failed to publish Dynamo experiment error for %s", job.name)

    def _enforce_time_limits(self) -> None:
        if self.mode != "run" or not self._deadlines:
            return
        now = time.monotonic()
        for job in list(self.jobs):
            if _driver_test(job.test_run):
                # The driver context checks the deadline before the callback and records any failure.
                continue
            deadline = self._deadlines.get(job.test_run)
            if deadline is not None and now > deadline:
                message = f"Job {job.id} for test {job.test_run.name} exceeded time_limit {job.test_run.time_limit}"
                logging.error(message)
                try:
                    self.shutdown()
                except DgdCleanupError as exc:
                    # The time-limit failure must survive a cleanup error; the reap pass decides removal.
                    raise TimeoutError(message) from exc
                # Not a JobFailureError: Runner.run swallows that and the CLI would exit 0.
                raise TimeoutError(message)

    def on_job_submit(self, tr: TestRun) -> None:
        json_gen = self.get_json_gen_strategy(self.system, tr)
        json_gen.store_test_run()

    def on_job_completion(self, job: BaseJob) -> None:
        k8s_system: KubernetesSystem = cast(KubernetesSystem, self.system)
        k_job = cast(KubernetesJob, job)
        if _is_owned_dgd(k_job.test_run):
            if self.mode == "run":
                k8s_system.delete_owned_dgd(k_job)
        elif k_job.kind == "dynamographdeployment":
            k8s_system._delete_dynamo_graph_deployment(k_job.name)
        else:
            k8s_system.store_logs_for_job(k_job.name, k_job.test_run.output_path)
            k8s_system.delete_job(k_job.name, k_job.kind)

    def kill_job(self, job: BaseJob) -> None:
        k8s_system: KubernetesSystem = cast(KubernetesSystem, self.system)
        k_job = cast(KubernetesJob, job)
        k8s_system.kill(k_job)
