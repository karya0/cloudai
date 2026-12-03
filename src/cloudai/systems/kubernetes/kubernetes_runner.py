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

import json
import logging
import time
from typing import cast

from cloudai.core import BaseJob, BaseRunner, TestRun
from cloudai.util import parse_time_limit

from .kubernetes_job import RUN_ID_LABEL, KubernetesJob
from .kubernetes_system import KubernetesSystem

CREATED_DGD_FILE_NAME = "created-dgd.json"


def _is_owned_dgd(tr: TestRun) -> bool:
    from cloudai.workloads.ai_dynamo_k8s import AIDynamoK8sTestDefinition

    return isinstance(tr.test, AIDynamoK8sTestDefinition)


class KubernetesRunner(BaseRunner):
    """Implementation of the Runner for a system using Kubernetes."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._deadlines: dict[TestRun, float] = {}

    def _submit_test(self, tr: TestRun) -> KubernetesJob:
        logging.info(f"Running test: {tr.name}")
        tr.output_path = self.get_job_output_path(tr)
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

        def persist(created: dict) -> None:
            (tr.output_path / CREATED_DGD_FILE_NAME).write_text(json.dumps(created, indent=2, default=str))

        created = k8s_system.create_owned_dgd(job_spec, on_created=persist)
        meta = created["metadata"]
        job = KubernetesJob(
            tr,
            id=meta["name"],
            name=meta["name"],
            kind=job_kind,
            api_version=api_version,
            uid=meta["uid"],
            run_id=job_spec["metadata"]["labels"][RUN_ID_LABEL],
        )
        if tr.time_limit:
            self._deadlines[tr] = time.monotonic() + parse_time_limit(tr.time_limit).total_seconds()
        return job

    def monitor_jobs(self) -> int:
        self._enforce_time_limits()
        return super().monitor_jobs()

    def _enforce_time_limits(self) -> None:
        if self.mode != "run" or not self._deadlines:
            return
        now = time.monotonic()
        for job in list(self.jobs):
            deadline = self._deadlines.get(job.test_run)
            if deadline is not None and now > deadline:
                message = f"Job {job.id} for test {job.test_run.name} exceeded time_limit {job.test_run.time_limit}"
                logging.error(message)
                self.shutdown()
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
