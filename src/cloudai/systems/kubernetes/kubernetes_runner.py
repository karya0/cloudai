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

import logging
from typing import cast

from cloudai.core import BaseJob, BaseRunner, JobSubmissionError, TestRun

from .kubernetes_job import KubernetesJob
from .kubernetes_system import KubernetesSystem


def _uses_dgd_template(tr: TestRun) -> bool:
    return getattr(tr.test.cmd_args, "dgd_template", None) is not None


class KubernetesRunner(BaseRunner):
    """Implementation of the Runner for a system using Kubernetes."""

    def run(self) -> None:
        test_runs = self.test_scenario.test_runs
        if len(test_runs) > 1 and any(_uses_dgd_template(tr) for tr in test_runs):
            raise ValueError("A test with dgd_template needs its own scenario; it must be the only test in it.")
        try:
            super().run()
        except BaseException:
            # Do not leave a graph holding GPUs, whatever ended the run.
            for job in self.jobs:
                k_job = cast(KubernetesJob, job)
                if k_job.uid:
                    try:
                        cast(KubernetesSystem, self.system).delete_tracked_dgd(k_job)
                    except Exception:
                        logging.exception(f"Failed to delete DynamoGraphDeployment '{k_job.name}' (UID {k_job.uid})")
            raise

    def _submit_test(self, tr: TestRun) -> KubernetesJob:
        logging.info(f"Running test: {tr.name}")
        tr.output_path = self.get_job_output_path(tr)
        job_name = tr.name.replace(".", "-").lower()
        try:
            job_spec = self.get_json_gen_strategy(self.system, tr).gen_json()
        except Exception as e:
            if self.mode != "run" or tr.step > 0:
                raise  # A dry run has no jobs to cancel, and in a sweep only this trial fails.
            logging.debug(f"Test {tr.name} is refused", exc_info=True)
            raise JobSubmissionError(tr.name, "", "", "", f"{type(e).__name__}: {e}") from e
        job_kind = job_spec.get("kind", "").lower()
        logging.debug(f"Generated JSON string for test {tr.name}: {job_spec}")

        uid = None
        k8s_system: KubernetesSystem = cast(KubernetesSystem, self.system)
        k8s_system._dry_run = self.mode == "dry-run"
        if self.mode == "run":
            if _uses_dgd_template(tr):
                job_name = job_spec["metadata"]["name"]
                uid = k8s_system.create_tracked_dgd(job_spec)
            else:
                job_name = k8s_system.create_job(job_spec)

        job = KubernetesJob(tr, id=job_name, name=job_name, kind=job_kind, uid=uid)

        return job

    def on_job_submit(self, tr: TestRun) -> None:
        json_gen = self.get_json_gen_strategy(self.system, tr)
        json_gen.store_test_run()

    def on_job_completion(self, job: BaseJob) -> None:
        k8s_system: KubernetesSystem = cast(KubernetesSystem, self.system)
        k_job = cast(KubernetesJob, job)
        if _uses_dgd_template(k_job.test_run):
            if self.mode == "run":
                k8s_system.delete_tracked_dgd(k_job)
        elif k_job.kind == "dynamographdeployment":
            k8s_system.delete_job(k_job.name, k_job.kind)
        else:
            k8s_system.store_logs_for_job(k_job.name, k_job.test_run.output_path)
            k8s_system.delete_job(k_job.name, k_job.kind)

    def kill_job(self, job: BaseJob) -> None:
        self.system.kill(job)
