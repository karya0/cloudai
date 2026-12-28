# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from __future__ import annotations

import json
import logging
import os
import shlex
import stat
import subprocess
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, TypeVar, cast

import urllib3

if TYPE_CHECKING:
    import kubernetes as k8s

from cloudai.core import BaseJob, System
from cloudai.util.lazy_imports import lazy
from cloudai.util.utils import kubernetes_request_timeout

from .kubernetes_job import RUN_ID_LABEL, KubernetesJob

DGD_NAME_LABEL = "nvidia.com/dynamo-graph-deployment-name"
LOST_CREATE_POLL_WINDOW = 60
LOST_CREATE_POLL_INTERVAL = 3
LOST_CREATE_REQUEST_TIMEOUT = 10
DRIVER_CLEANUP_TIMEOUT = 60
# Post-run cleanup requests get a fixed (connect, read) timeout and a bounded retry on transient API errors.
CLEANUP_REQUEST_TIMEOUT = (5.0, 30.0)
CLEANUP_RETRY_DELAYS = (1, 2, 4)
# aiperf results copy-back: a failed or incomplete kubectl cp is retried after these delays (seconds).
COPY_RETRY_DELAYS = (5, 15, 45)
# IB port counters, read in each worker pod around the aiperf run. The path is the sysfs view the pod sees; when the
# counters are not readable there, ib-counters.json records "unavailable" with each read's error instead.
IB_SYSFS_ROOT = "/sys/class/infiniband"
IB_COUNTERS_FILE_NAME = "ib-counters.json"
IB_COUNTERS_SH = (
    'for p in "$1"/*/ports/*; do [ -e "$p" ] || { echo "ERR no HCA port under $1"; break; }; '
    "d=${p%/ports/*}; for c in port_xmit_data port_rcv_data; do "
    'if v=$(cat "$p/counters/$c" 2>&1); then echo "OK ${d##*/} ${p##*/} $c $v"; '
    'else echo "ERR ${d##*/} ${p##*/} $c $v; ls: $(ls "$p" 2>&1 | tr "\\n" " ")"; fi; done; done'
)

T = TypeVar("T")


class DgdCleanupError(RuntimeError):
    """Removal of an owned DynamoGraphDeployment could not be completed or verified."""


def _is_transient_api_error(exc: Exception) -> bool:
    if isinstance(
        exc,
        (urllib3.exceptions.ConnectTimeoutError, urllib3.exceptions.MaxRetryError, urllib3.exceptions.ProtocolError),
    ):
        return True
    status = getattr(exc, "status", None) if isinstance(exc, lazy.k8s.client.ApiException) else None
    return status is not None and (status == 429 or status >= 500)


def _is_transient_while_polling(exc: Exception) -> bool:
    """Also accept timeouts and raw socket errors, for loops that a time window bounds."""
    return isinstance(exc, (OSError, urllib3.exceptions.TimeoutError)) or _is_transient_api_error(exc)


def _retry_transient(what: str, call: Callable[[], T]) -> T:
    """Run a Kubernetes API call, retrying transient errors with backoff; other errors (e.g. 404) propagate."""
    for delay in CLEANUP_RETRY_DELAYS:
        try:
            return call()
        except Exception as exc:
            if not _is_transient_api_error(exc):
                raise
            logging.warning(f"{what} failed ({type(exc).__name__}: {exc}); retrying in {delay}s")
            time.sleep(delay)
    return call()


def api_clients(
    kube_config_path: Path, kube_context: str | None
) -> tuple[k8s.client.CoreV1Api, k8s.client.BatchV1Api, k8s.client.CustomObjectsApi]:
    """Return Kubernetes API clients pinned to one kubeconfig file and, when given, one context."""
    configuration = lazy.k8s.client.Configuration()
    # As urllib3's default, but never sleep on Retry-After (up to 6 h) inside a call: our deadlines cannot end that.
    configuration.retries = urllib3.Retry(total=3, respect_retry_after_header=False)  # type: ignore[reportAttributeAccessIssue]
    if kube_context:
        lazy.k8s.config.load_kube_config(
            config_file=str(kube_config_path), context=kube_context, client_configuration=configuration
        )
    else:
        lazy.k8s.config.load_kube_config(config_file=str(kube_config_path), client_configuration=configuration)
    api = lazy.k8s.client.ApiClient(configuration)
    return lazy.k8s.client.CoreV1Api(api), lazy.k8s.client.BatchV1Api(api), lazy.k8s.client.CustomObjectsApi(api)


def _dgd_identity(answer: Any) -> tuple[Any, Any, Any, Any]:
    """Return the name, namespace, run id and UID in an API answer, None for each one missing or malformed."""
    meta = answer.get("metadata") if isinstance(answer, dict) else None
    meta = meta if isinstance(meta, dict) else {}
    labels = meta.get("labels")
    run_id = labels.get(RUN_ID_LABEL) if isinstance(labels, dict) else None
    return meta.get("name"), meta.get("namespace"), run_id, meta.get("uid")


def _checked_create_response(created: Any, name: str, namespace: str, run_id: str) -> dict[str, Any]:
    *identity, uid = _dgd_identity(created)
    if identity != [name, namespace, run_id] or not uid:
        raise RuntimeError(f"The create response for DynamoGraphDeployment '{name}' does not identify this run's graph")
    return created


def delete_dgd_by_uid(
    custom_objects_api: k8s.client.CustomObjectsApi,
    namespace: str,
    name: str,
    version: str,
    uid: str,
    request_timeout: float | tuple[float, float] | None = None,
) -> None:
    """Delete a DGD only if it still has this UID (DeleteOptions.preconditions.uid); a 404 is success, 409 raises."""
    logging.debug(f"Deleting DynamoGraphDeployment '{name}' with uid={uid}")
    extra: dict[str, Any] = {} if request_timeout is None else {"_request_timeout": request_timeout}
    try:
        custom_objects_api.delete_namespaced_custom_object(
            group="nvidia.com",
            version=version,
            namespace=namespace,
            plural="dynamographdeployments",
            name=name,
            body=lazy.k8s.client.V1DeleteOptions(preconditions=lazy.k8s.client.V1Preconditions(uid=uid)),
            **extra,
        )
    except lazy.k8s.client.ApiException as e:
        if e.status == 404:
            logging.debug(f"DynamoGraphDeployment '{name}' (uid={uid}) already deleted.")
        elif e.status == 409:
            logging.error(f"DynamoGraphDeployment '{name}' now has a different UID than {uid}; not deleting it.")
            raise
        else:
            raise


def read_dgd(
    custom_objects_api: k8s.client.CustomObjectsApi,
    namespace: str,
    name: str,
    version: str,
    timeout: tuple[float, float],
) -> dict[str, Any]:
    return cast(
        dict,
        custom_objects_api.get_namespaced_custom_object(
            group="nvidia.com",
            version=version,
            namespace=namespace,
            plural="dynamographdeployments",
            name=name,
            _request_timeout=timeout,
        ),
    )


def wait_for_dgd_removal(
    custom_objects_api: k8s.client.CustomObjectsApi,
    core_v1: k8s.client.CoreV1Api,
    namespace: str,
    name: str,
    version: str,
    uid: str,
    pod_selector: str | None,
    timeout: float | None = None,
) -> None:
    """Return once the DGD reads NotFound and no pod matches pod_selector; raise TimeoutError otherwise."""
    deadline = time.monotonic() + (DRIVER_CLEANUP_TIMEOUT if timeout is None else timeout)
    while deadline - time.monotonic() > 0:
        try:
            meta = _retry_transient(
                f"Reading DynamoGraphDeployment '{name}'",
                lambda: read_dgd(custom_objects_api, namespace, name, version, CLEANUP_REQUEST_TIMEOUT),
            )["metadata"]
        except lazy.k8s.client.ApiException as exc:
            if exc.status != 404:
                raise
            if deadline - time.monotonic() <= 0:
                break
            pods = _retry_transient(
                f"Listing pods of DynamoGraphDeployment '{name}'",
                lambda: core_v1.list_namespaced_pod(
                    namespace=namespace, label_selector=pod_selector, _request_timeout=CLEANUP_REQUEST_TIMEOUT
                ),
            )
            if not pods.items:
                return
        else:
            if meta.get("uid") != uid:
                raise RuntimeError(f"DynamoGraphDeployment '{name}' now has a different UID")
        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
    raise TimeoutError(f"Could not verify removal of DynamoGraphDeployment '{name}' and its pods")


class KubernetesSystem(System):
    """Represents a Kubernetes system."""

    kube_config_path: Path
    kube_context: str | None = None
    default_namespace: str
    scheduler: str = "kubernetes"
    monitor_interval: float = 1.0
    gpus_per_node: int = 1
    use_host_network: bool | None = None
    _core_v1: Optional[k8s.client.CoreV1Api] = None
    _batch_v1: Optional[k8s.client.BatchV1Api] = None
    _custom_objects_api: Optional[k8s.client.CustomObjectsApi] = None
    _genai_perf_completed: bool = False
    _unknown_create: str | None = None  # what to check by hand when the last create's outcome is unknown
    _kube_config_file: Optional[Path] = None

    def __getstate__(self) -> dict[str, Any]:
        """Return the state for pickling, excluding non-picklable Kubernetes client objects."""
        state = self.model_dump(exclude={"_core_v1", "_batch_v1", "_custom_objects_api"})
        return state

    def __deepcopy__(self, _memo: dict[int, Any] | None = None) -> "KubernetesSystem":
        """
        Create a deep copy of the KubernetesSystem instance.

        Args:
            _memo: Dictionary to keep track of objects that have already been copied.

        Returns:
            A new KubernetesSystem instance with reinitialized Kubernetes clients.
        """
        state = self.__getstate__()
        new_instance = KubernetesSystem(**state)
        new_instance.model_post_init(None)
        return new_instance

    def model_post_init(self, _context: Any = None) -> None:
        """Initialize the KubernetesSystem instance."""
        kube_config_path = self.kube_config_path.expanduser()
        if not self.kube_context and not kube_config_path.is_file():
            home_directory = Path.home()
            kube_config_path = home_directory / ".kube" / "config"

        if not kube_config_path.is_file():
            error_message = (
                f"Kube config file '{kube_config_path}' not found. This file is required to configure the "
                f"Kubernetes environment. Please verify that the file exists at the specified path."
            )
            logging.error(error_message)
            raise FileNotFoundError(error_message)

        # Instantiate Kubernetes APIs
        kube_config_path = kube_config_path.resolve()
        logging.debug(f"Loading kube config from: {kube_config_path}")
        self._kube_config_file = kube_config_path
        self._core_v1, self._batch_v1, self._custom_objects_api = api_clients(kube_config_path, self.kube_context)

        logging.debug(f"{self.__class__.__name__} initialized")

    @property
    def core_v1(self) -> k8s.client.CoreV1Api:
        """Returns the Kubernetes Core V1 API client."""
        assert self._core_v1 is not None
        return self._core_v1

    @property
    def effective_kube_config_path(self) -> Path:
        """Return the resolved path backing the initialized Kubernetes clients."""
        assert self._kube_config_file is not None
        return self._kube_config_file

    @property
    def batch_v1(self) -> k8s.client.BatchV1Api:
        """Returns the Kubernetes Batch V1 API client."""
        assert self._batch_v1 is not None
        return self._batch_v1

    @property
    def custom_objects_api(self) -> k8s.client.CustomObjectsApi:
        """Returns the Kubernetes Custom Objects API client."""
        assert self._custom_objects_api is not None
        return self._custom_objects_api

    def __repr__(self) -> str:
        """
        Provide a structured string representation of the system.

        Returns
            str: A string that contains the system name, scheduler type, kube config path, namespace, and image.
        """
        return (
            f"System Name: {self.name}\n"
            f"Scheduler Type: {self.scheduler}\n"
            f"Kube Config Path: {self.kube_config_path}\n"
            f"Default Namespace: {self.default_namespace}"
        )

    def update(self) -> None:
        """
        Update the system object for a Kubernetes system.

        Currently not implemented for KubernetesSystem.
        """
        pass

    def kubectl_cmd(self, *args: str) -> list[str]:
        """Return a kubectl command line; with kube_context set it pins --kubeconfig and --context."""
        cmd = ["kubectl"]
        if self.kube_context:
            if self._kube_config_file is not None:
                cmd.extend(["--kubeconfig", str(self._kube_config_file)])
            cmd.extend(["--context", self.kube_context])
        return [*cmd, *args]

    @staticmethod
    def _dgd_version(api_version: str) -> str:
        """Return the version part of a DGD apiVersion such as 'nvidia.com/v1beta1'; default v1alpha1."""
        return api_version.split("/", 1)[1] if "/" in api_version else "v1alpha1"

    @staticmethod
    def _owned_dgd_name(job: KubernetesJob) -> str | None:
        """Return the DGD name when the job runs an ai_dynamo_k8s graph, else None."""
        from cloudai.workloads.ai_dynamo_k8s import AIDynamoK8sTestDefinition

        return job.name if isinstance(job.test_run.test, AIDynamoK8sTestDefinition) else None

    @staticmethod
    def _has_dynamo_driver(job: KubernetesJob) -> bool:
        from cloudai.workloads.ai_dynamo_k8s import AIDynamoK8sTestDefinition

        test = job.test_run.test
        return isinstance(test, AIDynamoK8sTestDefinition) and test.cmd_args.driver is not None

    def get_network_attachment_definitions(self) -> list[str]:
        """Return all NetworkAttachmentDefinitions in the cluster as 'namespace/name' strings."""
        cmd = self.kubectl_cmd("get", "network-attachment-definitions", "--all-namespaces", "-o", "json")
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as e:
            logging.debug("Failed to list NetworkAttachmentDefinitions: %s", e.stderr)
            return []

        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError as e:
            logging.debug("Failed to parse NetworkAttachmentDefinitions output: %s", e)
            return []

        return [f"{item['metadata']['namespace']}/{item['metadata']['name']}" for item in data.get("items", [])]

    def resolve_cni_networks(self) -> list[str] | None:
        """
        Determine which CNI networks to use, or None if host networking should be used.

        - use_host_network=True:  always use hostNetwork, skip CNI discovery.
        - use_host_network=False: require CNI; raise if none are found.
        - use_host_network=None:  try CNI, fall back to hostNetwork if none found.
        """
        if self.use_host_network is True:
            return None

        if networks := self.get_network_attachment_definitions():
            return networks

        if self.use_host_network is False:
            raise RuntimeError(
                "use_host_network=False but no NetworkAttachmentDefinitions were found in the cluster. "
                "Ensure the CNI operator is installed and net-attach-defs are configured."
            )

        return None  # auto mode: fall back to hostNetwork

    def is_job_running(self, job: BaseJob) -> bool:
        k_job: KubernetesJob = cast(KubernetesJob, job)
        return self._is_job_running(k_job)

    def is_job_completed(self, job: BaseJob) -> bool:
        k_job: KubernetesJob = cast(KubernetesJob, job)
        return not self._is_job_running(k_job)

    def _is_job_running(self, job: KubernetesJob) -> bool:
        logging.debug(f"Checking for job '{job.name}' of kind '{job.kind}' to determine if it is running.")

        if "mpijob" in job.kind.lower():
            return self._is_mpijob_running(job)
        elif "job" in job.kind.lower():
            return self._is_batch_job_running(job.name)
        elif "dynamographdeployment" in job.kind.lower():
            return self._is_dynamo_graph_deployment_running(job)
        else:
            error_message = f"Unsupported job kind: '{job.kind}'."
            logging.error(error_message)
            raise ValueError(error_message)

    def _is_mpijob_running(self, job: KubernetesJob) -> bool:
        try:
            mpijob = self.custom_objects_api.get_namespaced_custom_object(
                group="kubeflow.org",
                version="v2beta1",
                namespace=self.default_namespace,
                plural="mpijobs",
                name=job.name,
            )

            assert isinstance(mpijob, dict)
            status: dict = cast(dict, mpijob.get("status", {}))
            conditions = status.get("conditions", [])
            logging.debug(f"MPIJob '{job.name}': {conditions=} {status=}")

            self.store_logs_for_job(job.name, job.test_run.output_path)

            # Consider an empty conditions list as running
            if not conditions:
                return True

            for condition in conditions:
                if condition["type"] == "Succeeded" and condition["status"] == "True":
                    return False
                if condition["type"] == "Failed" and condition["status"] == "True":
                    return False

            # If the job has been created but is neither succeeded nor failed, it is considered running
            return any(condition["type"] == "Created" and condition["status"] == "True" for condition in conditions)

        except lazy.k8s.client.ApiException as e:
            if e.status == 404:
                logging.debug(f"MPIJob '{job.name}' not found. It may have completed and been removed from the system.")
                return False
            else:
                error_message = (
                    f"Error occurred while retrieving status for MPIJob '{job.name}' "
                    f"Error code: {e.status}. Message: {e.reason}. Please check the job name, namespace, and "
                    "Kubernetes API server."
                )
                logging.error(error_message)
                raise

    def _is_batch_job_running(self, job_name: str) -> bool:
        try:
            k8s_job: Any = self.batch_v1.read_namespaced_job_status(name=job_name, namespace=self.default_namespace)

            if not (hasattr(k8s_job, "status") and hasattr(k8s_job.status, "conditions")):
                logging.debug(f"Job '{job_name}' does not have expected status attributes.")
                return False

            conditions = k8s_job.status.conditions or []

            # Consider an empty conditions list as running
            if not conditions:
                return True

            for condition in conditions:
                if condition.type == "Complete" and condition.status == "True":
                    return False
                if condition.type == "Failed" and condition.status == "True":
                    return False

            return any(condition.type == "Created" and condition.status == "True" for condition in conditions)

        except lazy.k8s.client.ApiException as e:
            if e.status == 404:
                logging.debug(
                    f"Batch job '{job_name}' not found.It may have completed and been removed from the system."
                )
                return False
            else:
                logging.error(
                    f"Error occurred while retrieving status for batch job '{job_name}'."
                    f"Error code: {e.status}. Message: {e.reason}. Please check the job name and Kubernetes API server."
                )
                raise

    def _get_pods_cmd(self, selector: str | None) -> list[str]:
        cmd = self.kubectl_cmd("get", "pods", "-n", self.default_namespace)
        if selector is not None:
            cmd.extend(["-l", selector])
        return cmd

    def are_vllm_pods_ready(self, job: KubernetesJob) -> bool:
        selector = self._owned_pod_selector(job)
        cmd = self._get_pods_cmd(selector)
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as e:
            logging.error(f"Failed to get pods: {e}")
            return False

        all_ready = True
        vllm_pods_found = False

        for line in result.stdout.splitlines():
            if line.startswith("NAME"):
                continue

            columns = line.split()
            if len(columns) < 3:
                continue

            pod_name = columns[0]
            if selector is None and job.name not in pod_name:
                continue

            vllm_pods_found = True
            ready_status = columns[1]
            pod_status = columns[2]

            if pod_status == "Terminating":
                logging.debug(f"Pod {pod_name} is terminating")
                return False

            try:
                ready_count, total_count = map(int, ready_status.split("/"))
            except (ValueError, IndexError) as e:
                logging.error(f"Failed to parse ready status '{ready_status}' for pod {pod_name}: {e}")
                return False

            if pod_status == "Running" and ready_count == total_count:
                logging.debug(f"Pod {pod_name} is running and ready ({ready_status})")
            else:
                logging.debug(f"Pod {pod_name} is {pod_status} but not fully ready ({ready_status})")
                all_ready = False

        if not vllm_pods_found:
            logging.debug("No vLLM pods found")
            return False

        return all_ready

    def _owned_pod_selector(self, job: KubernetesJob) -> str | None:
        """Return the pod selector of an owned graph's current run (name plus run-id), else None."""
        graph_name = self._owned_dgd_name(job)
        if graph_name is None:
            return None
        if not job.run_id:
            raise RuntimeError(f"DynamoGraphDeployment '{graph_name}' job has no run-id; cannot select its pods.")
        return f"{DGD_NAME_LABEL}={graph_name},{RUN_ID_LABEL}={job.run_id}"

    def _get_dynamo_pod_by_role(self, role: str, selector: str | None = None) -> str:
        if selector is None:
            pods = self.core_v1.list_namespaced_pod(namespace=self.default_namespace)
        else:
            pods = self.core_v1.list_namespaced_pod(namespace=self.default_namespace, label_selector=selector)
        for pod in pods.items:
            labels = pod.metadata.labels
            logging.debug(f"Found pod: {pod.metadata.name} with labels: {labels}")
            if labels and str(labels.get("nvidia.com/dynamo-component", "")).lower() == role.lower():  # v0.6.x
                return pod.metadata.name
            if labels and str(labels.get("nvidia.com/dynamo-component-type", "")).lower() == role.lower():  # v0.7.x
                return pod.metadata.name
        raise RuntimeError(f"No pod found for the role '{role}'")

    def _run_genai_perf(self, job: KubernetesJob) -> None:
        from cloudai.workloads.ai_dynamo.ai_dynamo import AIDynamoTestDefinition

        if not isinstance(job.test_run.test, AIDynamoTestDefinition):
            raise TypeError("Test definition must be an instance of AIDynamoTestDefinition")
        tdef = cast(AIDynamoTestDefinition, job.test_run.test)

        genai_perf_results_path = "/tmp/cloudai/genai-perf"
        frontend_pod = self._get_dynamo_pod_by_role(role="frontend", selector=self._owned_pod_selector(job))

        wrapper_script_path = tdef.cmd_args.genai_perf.script.installed_path

        pod_wrapper_path = "/tmp/genai_perf.sh"

        logging.debug(f"Copying wrapper script {wrapper_script_path} to pod {frontend_pod}")
        cp_wrapper_cmd = self.kubectl_cmd(
            "cp",
            str(wrapper_script_path),
            f"{self.default_namespace}/{frontend_pod}:{pod_wrapper_path}",
        )
        subprocess.run(cp_wrapper_cmd, capture_output=True, text=True, check=True)

        chmod_cmd = ["chmod", "+x", pod_wrapper_path]
        kubectl_exec_cmd = self.kubectl_cmd("exec", "-n", self.default_namespace, frontend_pod, "--", *chmod_cmd)
        logging.debug(f"Making wrapper script executable in pod={frontend_pod}")
        try:
            result = subprocess.run(kubectl_exec_cmd, capture_output=True, text=True, timeout=60 * 10, check=True)
            logging.debug(f"chmod exited {result.returncode}: {result.stdout} {result.stderr}")
        except Exception as e:
            logging.debug(f"Error making wrapper script executable in pod '{frontend_pod}': {e}")

        genai_perf_config: list[str] = [
            "--cmd",
            tdef.cmd_args.genai_perf.cmd,
            "--report-name",
            tdef.cmd_args.genai_perf.report_name,
        ]

        extra_args = tdef.cmd_args.genai_perf.extra_args
        if isinstance(extra_args, list):
            extra_args = " ".join(extra_args)
        if extra_args:
            genai_perf_config.extend(["--extra-args", extra_args])

        # Build genai-perf arguments as --key value pairs for parse_genai_perf_args
        genai_perf_cmd_parts: list[str] = []
        if tdef.cmd_args.genai_perf.args:
            for k, v in tdef.cmd_args.genai_perf.args.model_dump(exclude_none=True).items():
                genai_perf_cmd_parts.extend([f"--{k}", str(v)])

        wrapper_cmd = [
            "/bin/bash",
            pod_wrapper_path,
            "--result-dir",
            genai_perf_results_path,
            "--gpus-per-node",
            str(self.gpus_per_node),
            "--model",
            tdef.cmd_args.dynamo.model,
            "--url",
            "http://localhost",
            "--port",
            str(tdef.cmd_args.dynamo.port),
            "--endpoint",
            tdef.cmd_args.dynamo.endpoint,
            *genai_perf_config,
            "--",
            *genai_perf_cmd_parts,
        ]

        kubectl_exec_cmd = self.kubectl_cmd("exec", "-n", self.default_namespace, frontend_pod, "--", *wrapper_cmd)
        logging.debug(f"Executing genai-perf in pod={frontend_pod} cmd={kubectl_exec_cmd}")
        try:
            result = subprocess.run(kubectl_exec_cmd, capture_output=True, text=True, timeout=60 * 10)
            logging.debug(f"genai-perf exited with code {result.returncode}")
            with (job.test_run.output_path / "genai_perf.log").open("w") as f:
                f.write(result.stdout)
                if result.stderr:
                    f.write("\nSTDERR:\n")
                    f.write(result.stderr)
        except Exception as e:
            logging.debug(f"Error executing genai-perf command in pod '{frontend_pod}': {e}")

        self._copy_genai_perf_results(job, frontend_pod, genai_perf_results_path)

    def _copy_genai_perf_results(self, job: KubernetesJob, frontend_pod: str, genai_perf_results_path: str) -> None:
        from cloudai.workloads.ai_dynamo.ai_dynamo import AIDynamoTestDefinition

        tdef = cast(AIDynamoTestDefinition, job.test_run.test)
        assert isinstance(tdef, AIDynamoTestDefinition)
        cmd = self.kubectl_cmd(
            "cp",
            f"{self.default_namespace}/{frontend_pod}:{genai_perf_results_path}",
            str(job.test_run.output_path),
        )
        logging.debug(f"Copying results with command: {' '.join(cmd)}")
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
        except OSError as e:
            logging.error(f"Error copying results with command: {' '.join(cmd)}: {e}")
            return
        if result.returncode != 0:
            logging.error(f"Error copying results with command: {' '.join(cmd)}: {result.stderr}")
            return

        report_path = job.test_run.output_path / tdef.cmd_args.genai_perf.report_name
        if not report_path.exists():
            logging.error(f"Genai-perf report not found at {report_path}")
            return

        (job.test_run.output_path / tdef.success_marker).touch()
        logging.debug(f"Success marker touched at {job.test_run.output_path / tdef.success_marker}")

    def _run_aiperf(self, job: KubernetesJob) -> None:
        """Run aiperf in the frontend pod's aiperf container and copy its results to the output dir."""
        from cloudai.workloads.ai_dynamo.ai_dynamo import AIPERF_ARTIFACTS_DIR
        from cloudai.workloads.ai_dynamo_k8s import AIDynamoK8sTestDefinition
        from cloudai.workloads.ai_dynamo_k8s.ai_dynamo_k8s import AIPERF_LOG, AIPERF_REFUSED

        tdef = job.test_run.test
        if not isinstance(tdef, AIDynamoK8sTestDefinition):
            raise TypeError("Test definition must be an instance of AIDynamoK8sTestDefinition")
        aiperf = tdef.cmd_args.aiperf

        # Results are never removed: earlier results here mean this is not a fresh output dir, so refuse.
        output_path = job.test_run.output_path
        names = [AIPERF_ARTIFACTS_DIR, aiperf.report_name, tdef.success_marker, AIPERF_LOG]
        found = [name for name in names if os.path.lexists(output_path / name)]
        if found:
            # Not raised: the caller stores pod logs; the refusal record keeps the run from reading as a success.
            logging.error(f"Earlier aiperf results {found} under {output_path}; refusing to run aiperf over them")
            try:
                # O_EXCL|O_NOFOLLOW: never follow a symlink and never truncate an existing file.
                os.close(
                    os.open(output_path / AIPERF_REFUSED, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
                )
            except OSError as e:
                logging.error(f"Cannot record the aiperf refusal in {output_path}: {e}")
            return

        container = aiperf.container
        results_path = "/tmp/cloudai/aiperf"
        pod_wrapper_path = "/tmp/cloudai/aiperf.sh"
        frontend_pod = self._get_dynamo_pod_by_role(role="frontend", selector=self._owned_pod_selector(job))
        pod_ref = f"{self.default_namespace}/{frontend_pod}"

        def exec_cmd(*cmd: str) -> list[str]:
            return self.kubectl_cmd("exec", "-n", self.default_namespace, frontend_pod, "-c", container, "--", *cmd)

        cp_wrapper_cmd = self.kubectl_cmd(
            "cp", "-c", container, str(aiperf.script.installed_path), f"{pod_ref}:{pod_wrapper_path}"
        )
        try:
            # The exclusive mkdir fails on an existing results dir, so the copy-back holds only this run's files.
            subprocess.run(
                exec_cmd("/bin/sh", "-c", f"mkdir -p /tmp/cloudai && mkdir {results_path}"),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=60,
                check=True,
            )
            subprocess.run(cp_wrapper_cmd, capture_output=True, text=True, errors="replace", timeout=120, check=True)
        except Exception as e:
            # Not raised: the caller stores pod logs and the missing marker fails the run.
            logging.error(f"Cannot prepare the aiperf container '{container}' in pod '{frontend_pod}': {e}")
            logging.error(f"stderr: {getattr(e, 'stderr', None)}")
            return

        # The wrapper appends 'profile' to --cmd and adds --url, --endpoint-type chat, --streaming, --artifact-dir.
        model = tdef.cmd_args.model
        assert model is not None  # required for AIPerf by the workload schema
        cmd = aiperf.cmd.split()
        if cmd and cmd[-1] == "profile":
            cmd = cmd[:-1]
        profile_args: list[str] = []
        for k, v in aiperf.args.items():
            if v is True:
                profile_args.append(f"--{k}")
            elif v is not None and v is not False:
                profile_args.extend([f"--{k}", str(v)])
        wrapper_cmd = [
            "/bin/bash",
            pod_wrapper_path,
            "--result-dir",
            results_path,
            "--model",
            model,
            "--port",
            str(tdef.cmd_args.port),
            "--report-name",
            aiperf.report_name,
            *(["--cmd", " ".join(cmd)] if cmd else []),
            "--",
            *profile_args,
        ]
        kubectl_exec_cmd = exec_cmd(*wrapper_cmd)
        logging.debug(f"Executing aiperf in pod={frontend_pod} container={container} cmd={kubectl_exec_cmd}")
        run_ok = self._exec_aiperf(job, frontend_pod, kubectl_exec_cmd, exec_cmd)

        # Best effort, also after a failed run, for forensics; only a clean exit can earn the marker.
        self._copy_aiperf_results(job, frontend_pod, results_path, run_ok)

    def _exec_aiperf(
        self, job: KubernetesJob, frontend_pod: str, kubectl_exec_cmd: list[str], exec_cmd: Callable[..., list[str]]
    ) -> bool:
        """Run the aiperf wrapper; log any failure at ERROR and return whether it exited cleanly."""
        from cloudai.workloads.ai_dynamo_k8s import AIDynamoK8sTestDefinition
        from cloudai.workloads.ai_dynamo_k8s.ai_dynamo_k8s import AIPERF_LOG

        aiperf = cast(AIDynamoK8sTestDefinition, job.test_run.test).cmd_args.aiperf
        output_path = job.test_run.output_path
        run_ok = False
        try:
            result = subprocess.run(
                kubectl_exec_cmd, capture_output=True, text=True, errors="replace", timeout=aiperf.timeout
            )
            with (output_path / AIPERF_LOG).open("w") as f:
                f.write(result.stdout)
                if result.stderr:
                    f.write("\nSTDERR:\n")
                    f.write(result.stderr)
            run_ok = result.returncode == 0
            if not run_ok:
                logging.error(
                    f"aiperf exited with code {result.returncode} in pod '{frontend_pod}': "
                    f"{(result.stderr or '')[-1000:]}"
                )
        except subprocess.TimeoutExpired as e:
            stderr = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            logging.error(
                f"aiperf timed out after {aiperf.timeout}s in pod '{frontend_pod}'; killing it. "
                f"stderr: {stderr[-1000:]}"
            )
            try:
                kill = subprocess.run(
                    exec_cmd("pkill", "-f", "aiperf"), capture_output=True, text=True, errors="replace", timeout=30
                )
                # 0: signalled; 1: nothing matched or nothing could be signalled; else pkill failed.
                logging.error(
                    f"pkill -f aiperf in pod '{frontend_pod}' exited with code {kill.returncode}"
                    f"{'' if kill.returncode == 0 else '; aiperf may still be running'}: {(kill.stderr or '')[-500:]}"
                )
            except Exception as kill_err:
                logging.error(f"Could not kill aiperf in pod '{frontend_pod}': {kill_err}")
        except Exception as e:
            logging.error(f"Error executing aiperf command in pod '{frontend_pod}': {e}")
        return run_ok

    def _copy_aiperf_results(
        self, job: KubernetesJob, frontend_pod: str, results_path: str, run_ok: bool = True
    ) -> None:
        """
        Copy the pod's results dir into output_path, retrying with backoff on a failed or incomplete copy.

        A copy counts only when kubectl cp exits 0 and every file the pod lists is present locally with the same
        size (a reset stream can leave truncated files behind). Only a verified copy of a clean run earns the marker.
        """
        from cloudai.workloads.ai_dynamo_k8s import AIDynamoK8sTestDefinition
        from cloudai.workloads.ai_dynamo_k8s.ai_dynamo_k8s import aiperf_run_problem

        tdef = cast(AIDynamoK8sTestDefinition, job.test_run.test)
        aiperf = tdef.cmd_args.aiperf
        output_path = job.test_run.output_path
        cmd = self.kubectl_cmd(
            "cp", "-c", aiperf.container, f"{self.default_namespace}/{frontend_pod}:{results_path}", str(output_path)
        )
        logging.debug(f"Copying results with command: {' '.join(cmd)}")
        delays = (*COPY_RETRY_DELAYS, None)
        for attempt, delay in enumerate(delays, 1):
            problem = None
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=120)
            except Exception as e:
                problem = f"{e}"
            else:
                if result.returncode != 0:
                    problem = result.stderr
            if problem is None and run_ok:
                # A failed run's copy is for inspection only, so only a clean run needs the verified copy.
                problem = self._copy_mismatch(frontend_pod, aiperf.container, results_path, output_path)
            if problem is None:
                break
            logging.error(
                f"Error copying results with command: {' '.join(cmd)} (attempt {attempt}/{len(delays)}): {problem}"
            )
            if delay is None:
                logging.error("aiperf results were not copied back verifiably; no success marker")
                return
            time.sleep(delay)

        if not run_ok:
            logging.error("aiperf run failed; results copied for inspection only, no success marker")
            return
        problem = aiperf_run_problem(job.test_run.output_path, aiperf.report_name)
        if problem:
            logging.error(f"aiperf run not marked successful: {problem}")
            return

        (job.test_run.output_path / tdef.success_marker).touch()
        logging.debug(f"Success marker touched at {job.test_run.output_path / tdef.success_marker}")

    def _copy_mismatch(self, frontend_pod: str, container: str, results_path: str, output_path: Path) -> str | None:
        """Return why the local copy differs from the pod's results dir, or None when every pod file matches."""
        list_cmd = self.kubectl_cmd(
            "exec", "-n", self.default_namespace, frontend_pod, "-c", container, "--",
            "/bin/sh", "-c", 'cd "$1" && find . -type f -exec wc -c {} +', "sh", results_path,
        )  # fmt: skip
        try:
            result = subprocess.run(list_cmd, capture_output=True, text=True, errors="replace", timeout=60)
        except Exception as e:
            return f"cannot list {results_path} in pod '{frontend_pod}': {e}"
        if result.returncode != 0:
            return f"cannot list {results_path} in pod '{frontend_pod}': {(result.stderr or '')[-500:]}"
        expected: dict[str, int] = {}
        for line in result.stdout.splitlines():
            size, _, name = line.strip().partition(" ")
            if name.startswith("./") and size.isdigit():  # skips wc's 'total' lines
                expected[name[2:]] = int(size)
        if not expected:
            return f"pod '{frontend_pod}' lists no result files under {results_path}"
        for name, size in sorted(expected.items()):
            local = output_path / name
            st = local.lstat() if os.path.lexists(local) else None
            if st is None or not stat.S_ISREG(st.st_mode) or st.st_size != size:
                return f"{local} is missing or incomplete ({st.st_size if st else 'absent'} of {size} bytes)"
        return None

    def _sample_ib_counters(self, job: KubernetesJob) -> dict[str, Any]:
        """
        Read port_xmit_data / port_rcv_data of every HCA port visible in each worker pod's main container.

        Never raises: a pod whose counters cannot be read records why (stderr and the port's directory listing).
        """
        samples: dict[str, Any] = {}
        selector = self._owned_pod_selector(job)
        for role in ("prefill", "decode"):
            try:
                pod = self._get_dynamo_pod_by_role(role, selector=selector)
                cmd = self.kubectl_cmd(
                    "exec", "-n", self.default_namespace, pod, "-c", "main", "--", "/bin/sh", "-c", IB_COUNTERS_SH,
                    "sh", IB_SYSFS_ROOT,
                )  # fmt: skip
                result = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=60)
                counters: dict[str, int] = {}
                errors: list[str] = []
                for line in result.stdout.splitlines():
                    parts = line.split(" ", 4)
                    if parts[0] == "OK" and len(parts) == 5 and parts[4].strip().isdigit():
                        counters[" ".join(parts[1:4])] = int(parts[4])
                    elif line.strip():
                        errors.append(line[:300])
                samples[role] = {"pod": pod, "rc": result.returncode, "counters": counters, "errors": errors[:40]}
                if result.stderr:
                    samples[role]["stderr"] = result.stderr[-500:]
            except Exception as e:
                samples[role] = {"error": f"{type(e).__name__}: {e}"}
        return samples

    def _record_ib_counters(self, job: KubernetesJob, before: dict[str, Any], after: dict[str, Any]) -> None:
        """Write ib-counters.json: per-port deltas, or "unavailable" with the reason. Never fails the run."""
        try:
            deltas: dict[str, dict[str, int]] = {}
            for role, b in before.items():
                a = after.get(role) or {}
                if b.get("pod") is None or b.get("pod") != a.get("pod"):
                    continue
                common = set(b.get("counters", {})) & set(a.get("counters", {}))
                if common:
                    deltas[role] = {k: a["counters"][k] - b["counters"][k] for k in sorted(common)}
            record: dict[str, Any] = {"source": IB_SYSFS_ROOT, "before": before, "after": after}
            if deltas:
                record["ib_counters"] = deltas
            else:
                record["ib_counters"] = "unavailable"
                record["reason"] = "no counter was readable both before and after aiperf in the same worker pod"
            (job.test_run.output_path / IB_COUNTERS_FILE_NAME).write_text(json.dumps(record, indent=2) + "\n")
        except Exception:
            logging.exception("Cannot record IB counters")

    def _check_deployment_conditions(self, conditions: list) -> bool:
        logging.debug(f"Checking deployment conditions: {conditions}")
        if not conditions:
            return True

        for condition in conditions:
            if condition["type"] == "Ready" and condition["status"] == "True":
                return True
            if condition["type"] == "Failed" and condition["status"] == "True":
                return False

        return True

    def _dgd_conditions(self, job: KubernetesJob) -> list:
        deployment = cast(
            dict,
            self.custom_objects_api.get_namespaced_custom_object(
                group="nvidia.com",
                version=self._dgd_version(job.api_version),
                namespace=self.default_namespace,
                plural="dynamographdeployments",
                name=job.name,
            ),
        )
        status: dict = cast(dict, deployment.get("status", {}))
        return status.get("conditions", [])

    def _is_dynamo_graph_deployment_running(self, job: KubernetesJob) -> bool:
        if self._has_dynamo_driver(job):
            # Drivers are invoked by the runner, so status and dependency checks have no side effects.
            return not job.driver_started
        if self._genai_perf_completed:
            return False

        conditions: list | None = None
        owned = self._owned_dgd_name(job) is not None
        if owned:
            # The graph's own Ready condition must hold too: a Ready frontend alone is not a ready graph.
            conditions = self._dgd_conditions(job)
            ready = any(c.get("type") == "Ready" and c.get("status") == "True" for c in conditions)
            ready = ready and self.are_vllm_pods_ready(job)
        else:
            ready = self.are_vllm_pods_ready(job)

        if ready:
            if owned:
                ib_before = self._sample_ib_counters(job)
                self._run_aiperf(job)
                self._record_ib_counters(job, ib_before, self._sample_ib_counters(job))
            else:
                self._run_genai_perf(job)
            self._genai_perf_completed = True

            selector = self._owned_pod_selector(job)
            # An owned graph's frontend pod also carries the aiperf container; read the 'main' container's log.
            log_kwargs = {"container": "main"} if owned else {}
            for pod_role in {"decode", "prefill", "frontend"}:
                try:
                    pod_name = self._get_dynamo_pod_by_role(pod_role, selector=selector)
                    logging.debug(f"Fetching logs for {pod_role=} {pod_name=}")
                    logs = self.core_v1.read_namespaced_pod_log(
                        name=pod_name, namespace=self.default_namespace, **log_kwargs
                    )
                    with (job.test_run.output_path / f"{pod_role}_pod.log").open("w") as f:
                        f.write(logs)
                except Exception as e:
                    logging.debug(f"Error fetching logs for role '{pod_role}': {e}")

            return False

        if conditions is None:
            conditions = self._dgd_conditions(job)
        return self._check_deployment_conditions(conditions)

    def kill(self, job: BaseJob) -> None:
        """
        Terminate a Kubernetes job.

        Args:
            job (BaseJob): The job to be terminated.
        """
        k_job: KubernetesJob = cast(KubernetesJob, job)
        if self._owned_dgd_name(k_job) is None:
            self.store_logs_for_job(k_job.name, k_job.test_run.output_path)
            self.delete_job(k_job.name, k_job.kind)
            return
        if k_job.cleanup_verified:
            return
        try:
            self.collect_driver_logs(k_job)
        finally:
            self.delete_owned_dgd(k_job)

    def delete_owned_dgd(self, job: KubernetesJob) -> None:
        """Delete a recorded ai_dynamo_k8s DGD and verify graph and run-labeled pod absence."""
        if not job.uid:
            raise DgdCleanupError(f"DynamoGraphDeployment '{job.name}' has no recorded UID; cannot verify cleanup")
        if job.cleanup_verified:
            return
        uid = job.uid
        try:
            try:
                _retry_transient(
                    f"Reading DynamoGraphDeployment '{job.name}'",
                    lambda: self.check_owned_dgd_identity(job, CLEANUP_REQUEST_TIMEOUT, allow_deleting=True),
                )
            except lazy.k8s.client.ApiException as exc:
                if exc.status != 404:
                    raise
            else:
                _retry_transient(
                    f"Deleting DynamoGraphDeployment '{job.name}'",
                    lambda: self._delete_dgd_by_uid(
                        job.name, self._dgd_version(job.api_version), uid, request_timeout=CLEANUP_REQUEST_TIMEOUT
                    ),
                )
            self._wait_for_driver_cleanup(job)
        except Exception as exc:
            self._log_cleanup_hint(job)
            raise DgdCleanupError(
                f"Cleanup of DynamoGraphDeployment '{job.name}' (uid={uid}) in namespace '{self.default_namespace}' "
                f"failed: {type(exc).__name__}: {exc}. The graph or its pods may still hold GPUs."
            ) from exc
        job.cleanup_verified = True
        self._genai_perf_completed = False
        self._mark_run_record_done(job)

    @staticmethod
    def _log_cleanup_hint(job: KubernetesJob) -> None:
        """At ERROR, name CLEANUP.txt and the by-UID command that removes the graph by hand; never raises."""
        from .dgd_runs import CLEANUP_FILE_NAME, RUN_RECORD_FILE_NAME, cleanup_command

        out = job.test_run.output_path
        if not (out / RUN_RECORD_FILE_NAME).is_file():
            return  # no run record, so no by-UID command to name; the cleanup error itself is logged by the caller
        try:
            command = cleanup_command(json.loads((out / RUN_RECORD_FILE_NAME).read_text()))
            logging.error(
                f"Removal not verified; the graph may still hold GPUs. See {out / CLEANUP_FILE_NAME}: {command}"
            )
        except Exception:
            logging.exception(f"Cannot build the cleanup command; see {out / CLEANUP_FILE_NAME} if it exists")

    @staticmethod
    def _mark_run_record_done(job: KubernetesJob) -> None:
        """Close this run's record (dgd-run.json) once CloudAI itself verified removal; the reaper skips it then."""
        from .dgd_runs import RUN_RECORD_FILE_NAME, mark_done

        path = job.test_run.output_path / RUN_RECORD_FILE_NAME
        try:
            if not path.is_file():
                return
            record = json.loads(path.read_text())
            if record.get("uid") == job.uid and record.get("status") == "open":
                mark_done(record, "absence verified by CloudAI cleanup")
        except Exception:
            logging.exception(f"Cannot mark the run record {path} done")

    def _read_owned_dgd(self, job: KubernetesJob, timeout: tuple[float, float]) -> dict[str, Any]:
        return read_dgd(
            self.custom_objects_api, self.default_namespace, job.name, self._dgd_version(job.api_version), timeout
        )

    def check_owned_dgd_identity(
        self, job: KubernetesJob, timeout: tuple[float, float], *, allow_deleting: bool = False
    ) -> None:
        """Require the live graph to match the identity recorded at admission."""
        meta = self._read_owned_dgd(job, timeout)["metadata"]
        if (
            meta.get("uid") != job.uid
            or not job.run_id
            or (meta.get("labels") or {}).get(RUN_ID_LABEL) != job.run_id
            or (not allow_deleting and meta.get("deletionTimestamp"))
        ):
            raise RuntimeError(f"DynamoGraphDeployment '{job.name}' no longer matches the created graph")

    def _wait_for_driver_cleanup(self, job: KubernetesJob) -> None:
        assert job.uid is not None
        wait_for_dgd_removal(
            self.custom_objects_api,
            self.core_v1,
            self.default_namespace,
            job.name,
            self._dgd_version(job.api_version),
            job.uid,
            self._owned_pod_selector(job),
            # Twice the base budget (first check and in-process reap pass alike): in rev2 the first 60 s check
            # timed out and only the reap pass, 60 s later, verified removal.
            timeout=2 * DRIVER_CLEANUP_TIMEOUT,
        )

    def collect_driver_logs(self, job: KubernetesJob) -> None:
        """Best effort snapshot of owned graph pod logs with a separate, bounded budget."""
        from cloudai.workloads.ai_dynamo_k8s import AIDynamoK8sTestDefinition

        deadline = time.monotonic() + LOST_CREATE_REQUEST_TIMEOUT
        try:
            test = job.test_run.test
            if isinstance(test, AIDynamoK8sTestDefinition) and test.cmd_args.driver is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                pods = self.core_v1.list_namespaced_pod(
                    namespace=self.default_namespace,
                    label_selector=self._owned_pod_selector(job),
                    _request_timeout=kubernetes_request_timeout(remaining),
                )
                self._store_logs_for_pods(
                    job.name,
                    job.test_run.output_path,
                    [pod.metadata.name for pod in pods.items],
                    container="main",
                    extra_containers=[test.cmd_args.aiperf.container],
                    deadline=deadline,
                )
                return

            output_dir = job.test_run.output_path / "driver-pods"
            pods = self.core_v1.list_namespaced_pod(
                namespace=self.default_namespace,
                label_selector=self._owned_pod_selector(job),
                _request_timeout=LOST_CREATE_REQUEST_TIMEOUT,
            )
            output_dir.mkdir(exist_ok=True)
            for pod in pods.items:
                for container in pod.spec.containers:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return
                    try:
                        logs = self.core_v1.read_namespaced_pod_log(
                            name=pod.metadata.name,
                            namespace=self.default_namespace,
                            container=container.name,
                            _request_timeout=kubernetes_request_timeout(remaining),
                        )
                        (output_dir / f"{pod.metadata.name}_{container.name}.log").write_text(logs)
                    except Exception:
                        logging.warning("Failed to collect logs for %s/%s", pod.metadata.name, container.name)
        except Exception:
            logging.exception("Failed to collect logs for Dynamo experiment %s", job.name)

    def _delete_dgd_by_uid(
        self, name: str, version: str, uid: str, request_timeout: float | tuple[float, float] | None = None
    ) -> None:
        delete_dgd_by_uid(self.custom_objects_api, self.default_namespace, name, version, uid, request_timeout)

    def delete_dgd_without_job(self, name: str, version: str, uid: str) -> None:
        """Delete by UID, retrying transient errors: without a job, no later cleanup pass of this run covers it."""
        _retry_transient(
            f"Deleting DynamoGraphDeployment '{name}'",
            lambda: self._delete_dgd_by_uid(name, version, uid, request_timeout=LOST_CREATE_REQUEST_TIMEOUT),
        )

    def delete_job(self, job_name: str, job_kind: str) -> None:
        if "mpijob" in job_kind.lower():
            self._delete_mpi_job(job_name)
        elif "job" in job_kind.lower():
            self._delete_batch_job(job_name)
        elif "dynamographdeployment" in job_kind.lower():
            self._delete_dynamo_graph_deployment(job_name)
        else:
            error_message = f"Unsupported job kind: '{job_kind}'."
            logging.error(error_message)
            raise ValueError(error_message)

    def _delete_mpi_job(self, job_name: str) -> None:
        logging.debug(f"Deleting MPIJob '{job_name}'")
        try:
            self.custom_objects_api.delete_namespaced_custom_object(
                group="kubeflow.org",
                version="v2beta1",
                namespace=self.default_namespace,
                plural="mpijobs",
                name=job_name,
                body=lazy.k8s.client.V1DeleteOptions(propagation_policy="Foreground", grace_period_seconds=5),
            )
            logging.debug(f"MPIJob '{job_name}' deleted successfully")
        except lazy.k8s.client.ApiException as e:
            if e.status == 404:
                logging.debug(f"MPIJob '{job_name}' not found. It may have already been deleted.")
            else:
                logging.error(
                    f"An error occurred while attempting to delete MPIJob '{job_name}'. "
                    f"Error code: {e.status}. Message: {e.reason}. "
                    "Please verify the job name and Kubernetes API server."
                )
                raise

    def _delete_batch_job(self, job_name: str) -> None:
        logging.debug(f"Deleting batch job '{job_name}'")
        try:
            api_response = self.batch_v1.delete_namespaced_job(
                name=job_name,
                namespace=self.default_namespace,
                body=lazy.k8s.client.V1DeleteOptions(propagation_policy="Foreground", grace_period_seconds=5),
            )
        except lazy.k8s.client.ApiException as e:
            if e.status == 404:
                logging.debug(f"Batch job '{job_name}' not found. It may have already been deleted.")
                return

            logging.error(
                f"An error occurred while attempting to delete batch job '{job_name}'. "
                f"Error code: {e.status}. Message: {e.reason}. "
                "Please verify the job name and Kubernetes API server."
            )
            raise

        api_response = cast("k8s.client.V1Status", api_response)
        logging.debug(f"Batch job '{job_name}' deleted with status: {api_response.status}")

    def _delete_dynamo_graph_deployment(self, job_name: str) -> None:
        logging.debug(f"Deleting DynamoGraphDeployment '{job_name}'")
        cmd = self.kubectl_cmd("delete", "dgd", job_name, "-n", self.default_namespace)
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        except Exception as e:
            logging.error(f"Error deleting DynamoGraphDeployment with command: {' '.join(cmd)}: {e}")
            return
        if result.returncode != 0:
            logging.debug(f"Failed to delete DynamoGraphDeployment: {result.stderr}")

        self._genai_perf_completed = False

    def create_job(self, job_spec: Dict[Any, Any], timeout: int = 60, interval: int = 1) -> str:
        """
        Create a job in the Kubernetes system in a blocking manner.

        Args:
            job_spec (Dict[Any, Any]): The job specification.
            timeout (int): The maximum time to wait for the job to be created and observable.
            interval (int): The time to wait between checks, in seconds.

        Returns:
            str: The job name.

        Raises:
            ValueError: If the job specification does not contain a valid 'kind' field.
            TimeoutError: If the job is not observable within the timeout period.
        """
        logging.debug(f"Creating job with spec: {job_spec}")
        job_name = self._create_job(job_spec)

        # Wait for the job to be observable by Kubernetes
        start_time = time.time()
        while time.time() - start_time < timeout:
            if self._is_job_observable(job_name, job_spec.get("kind", ""), job_spec.get("apiVersion", "")):
                logging.debug(f"Job '{job_name}' is now observable.")
                return job_name
            logging.debug(f"Waiting for job '{job_name}' to become observable...")
            time.sleep(interval)

        raise TimeoutError(f"Job '{job_name}' was not observable within {timeout} seconds.")

    def create_owned_dgd(
        self,
        job_spec: Dict[Any, Any],
        timeout: int = 60,
        interval: int = 1,
        on_created: Callable[[dict[str, Any]], None] | None = None,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        """
        Create an ai_dynamo_k8s DynamoGraphDeployment without touching any existing graph.

        A DGD that already exists (409 AlreadyExists) fails the run. The caller's on_created callback must persist
        the UID before any deletion can occur, including when the create response is lost. After it succeeds,
        an exception waiting for observation triggers deletion by the recorded UID.

        Returns:
            dict[str, Any]: The create response, including metadata.uid.
        """
        name = job_spec["metadata"]["name"]
        run_id = job_spec["metadata"]["labels"][RUN_ID_LABEL]
        version = self._dgd_version(job_spec.get("apiVersion", ""))
        self._unknown_create = None
        request_timeout: int | tuple[float, float] = LOST_CREATE_REQUEST_TIMEOUT
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"DynamoGraphDeployment '{name}' has no time left for create")
            request_timeout = kubernetes_request_timeout(min(LOST_CREATE_REQUEST_TIMEOUT, remaining))
        try:
            created = self.custom_objects_api.create_namespaced_custom_object(
                group="nvidia.com",
                version=version,
                namespace=self.default_namespace,
                plural="dynamographdeployments",
                body=job_spec,
                _request_timeout=request_timeout,
            )
            created = _checked_create_response(created, name, self.default_namespace, run_id)
        except lazy.k8s.client.ApiException as e:
            if e.status == 409:
                raise RuntimeError(
                    f"DynamoGraphDeployment '{name}' already exists in namespace '{self.default_namespace}'; "
                    "refusing to replace it."
                ) from e
            self._reap_lost_create(name, version, run_id, on_created)
            raise
        except BaseException:
            self._reap_lost_create(name, version, run_id, on_created)
            raise
        logging.debug(f"DynamoGraphDeployment '{name}' created with uid={created['metadata']['uid']}")

        if on_created is not None:
            on_created(created)
        try:
            self._wait_for_dgd_observable(name, version, timeout, interval, deadline)
        except BaseException:
            if on_created is not None:
                try:
                    self.delete_dgd_without_job(name, version, created["metadata"]["uid"])
                except Exception:
                    logging.exception(f"Failed to delete DynamoGraphDeployment '{name}' after a failed create")
            raise
        return created

    def _wait_for_dgd_observable(
        self, name: str, version: str, timeout: int, interval: int, deadline: float | None
    ) -> None:
        observe_deadline = time.monotonic() + timeout
        if deadline is not None:
            observe_deadline = min(deadline, observe_deadline)
        while (remaining := observe_deadline - time.monotonic()) > 0:
            try:
                if self._is_dynamo_graph_deployment_observable(
                    name,
                    version,
                    request_timeout=kubernetes_request_timeout(min(LOST_CREATE_REQUEST_TIMEOUT, remaining)),
                ):
                    return
            except Exception as e:
                if not _is_transient_while_polling(e):
                    raise
                logging.warning(f"Cannot observe DynamoGraphDeployment '{name}' yet: {type(e).__name__}")
            time.sleep(min(interval, max(0.0, observe_deadline - time.monotonic())))
        raise TimeoutError(f"DynamoGraphDeployment '{name}' was not observable within {timeout} seconds.")

    def _reap_lost_create(
        self, name: str, version: str, run_id: str, on_created: Callable[[dict[str, Any]], None] | None
    ) -> None:
        """
        After a failed create call, delete the DGD by UID if it was committed by this run (matching run-id).

        A timed-out POST may still commit after the first 404, so the GET is polled for a bounded window.
        """

        def unknown(why: str) -> None:
            selector = f"{RUN_ID_LABEL}={run_id}"
            columns = "custom-columns=NAME:.metadata.name,UID:.metadata.uid,LABELS:.metadata.labels"
            lookup = self.kubectl_cmd("get", "dgd", "-n", self.default_namespace, "-l", selector, "-o", columns)
            self._unknown_create = (
                f"Create of DynamoGraphDeployment '{name}' in namespace '{self.default_namespace}' failed and its "
                f"state is unknown ({why}): a graph may be up and hold GPUs. This read-only command lists the graphs "
                f"of this run ({selector}):\n{shlex.join(lookup)}\n"
                "Check the UID and labels of what it lists and decide. Remove a graph only by that UID, never by name."
            )
            logging.error(self._unknown_create, exc_info=True)

        try:
            existing = self._poll_for_dgd(name, version)
        except Exception as exc:
            return unknown(f"reading it back failed with {type(exc).__name__}")
        if existing is None:
            return unknown(f"it did not appear within {LOST_CREATE_POLL_WINDOW}s")
        *identity, uid = _dgd_identity(existing)
        owner = identity[2]
        if owner and owner != run_id:
            logging.error(f"DynamoGraphDeployment '{name}' has run id {owner}, not {run_id}: not ours, not touched")
            return
        if identity != [name, self.default_namespace, run_id] or not uid:
            return unknown("it was read back without this name and namespace, a UID or a run id")
        if on_created is None:
            return
        try:
            on_created(existing)
        except Exception:
            logging.exception(f"on_created failed for DynamoGraphDeployment '{name}' (uid={uid})")
            return
        try:
            self.delete_dgd_without_job(name, version, uid)
        except Exception:
            logging.exception(
                f"Failed to delete DynamoGraphDeployment '{name}' (uid={uid}) after a lost create response"
            )

    def _poll_for_dgd(self, name: str, version: str) -> dict | None:
        """
        GET the DGD until it appears or LOST_CREATE_POLL_WINDOW seconds (wall clock) pass.

        A 404, a request timeout or a transient API or network error counts as "not seen yet"; other errors propagate.
        """
        deadline = time.monotonic() + LOST_CREATE_POLL_WINDOW
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                return cast(
                    dict,
                    self.custom_objects_api.get_namespaced_custom_object(
                        group="nvidia.com",
                        version=version,
                        namespace=self.default_namespace,
                        plural="dynamographdeployments",
                        name=name,
                        _request_timeout=kubernetes_request_timeout(min(LOST_CREATE_REQUEST_TIMEOUT, remaining)),
                    ),
                )
            except Exception as e:
                missing = isinstance(e, lazy.k8s.client.ApiException) and e.status == 404
                if not (missing or _is_transient_while_polling(e)):
                    raise
                logging.debug(f"GET of DynamoGraphDeployment '{name}' failed; treating as not seen", exc_info=True)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            time.sleep(min(LOST_CREATE_POLL_INTERVAL, remaining))

    def _create_job(self, job_spec: Dict[Any, Any]) -> str:
        api_version = job_spec.get("apiVersion", "")
        kind = job_spec.get("kind", "").lower()

        if "mpijob" in kind:
            return self._create_mpi_job(job_spec)
        elif ("batch" in api_version) and ("job" in kind):
            return self._create_batch_job(job_spec)
        elif "dynamographdeployment" in kind:
            return self._create_dynamo_graph_deployment(job_spec)
        else:
            error_message = (
                f"Unsupported job kind: '{job_spec.get('kind')}'.\n"
                "Please review the job specification generation logic to ensure that the 'kind' field is set "
                "correctly.\n"
            )
            logging.error(error_message)
            raise ValueError(error_message)

    def _create_batch_job(self, job_spec: Dict[Any, Any]) -> str:
        api_response = self.batch_v1.create_namespaced_job(body=job_spec, namespace=self.default_namespace)

        if not isinstance(api_response, lazy.k8s.client.V1Job) or api_response.metadata is None:
            raise ValueError("Job creation failed or returned an unexpected type")

        job_name: str = api_response.metadata.name
        logging.debug(f"Job '{job_name}' created with status: {api_response.status}")
        return job_name

    def _create_mpi_job(self, job_spec: Dict[Any, Any]) -> str:
        api_response = self.custom_objects_api.create_namespaced_custom_object(
            group="kubeflow.org",
            version="v2beta1",
            namespace=self.default_namespace,
            plural="mpijobs",
            body=job_spec,
        )

        job_name: str = api_response["metadata"]["name"]
        logging.debug(f"MPIJob '{job_name}' created with status: {api_response.get('status')}")
        return job_name

    def _create_dynamo_graph_deployment(self, job_spec: Dict[Any, Any]) -> str:
        logging.debug(f"Attempting to delete existing job='{job_spec['metadata']['name']}' before creation.")
        self._delete_dynamo_graph_deployment(job_spec["metadata"]["name"])

        logging.debug("Creating DynamoGraphDeployment with spec")
        try:
            api_response = self.custom_objects_api.create_namespaced_custom_object(
                group="nvidia.com",
                version=self._dgd_version(job_spec.get("apiVersion", "")),
                namespace=self.default_namespace,
                plural="dynamographdeployments",
                body=job_spec,
            )
        except lazy.k8s.client.ApiException as e:
            logging.error(f"An error occurred while creating DynamoGraphDeployment: {e.reason}")
            self._delete_dynamo_graph_deployment(job_spec["metadata"]["name"])
            raise

        job_name = str(api_response["metadata"]["name"])
        logging.debug(f"DynamoGraphDeployment '{job_name}' created with status: {api_response.get('status')}")
        return job_name

    def _is_job_observable(self, job_name: str, job_kind: str, api_version: str = "") -> bool:
        logging.debug(f"Checking if job '{job_name}' of kind '{job_kind}' is observable.")

        if "mpijob" in job_kind.lower():
            return self._is_mpijob_observable(job_name)
        elif "job" in job_kind.lower():
            return self._is_batch_job_observable(job_name)
        elif "dynamographdeployment" in job_kind.lower():
            return self._is_dynamo_graph_deployment_observable(job_name, self._dgd_version(api_version))
        else:
            logging.error(f"Unsupported job kind: '{job_kind}'")
            return False

    def _is_mpijob_observable(self, job_name: str) -> bool:
        logging.debug(f"Attempting to observe MPIJob '{job_name}'.")
        try:
            api_instance = self.custom_objects_api
            mpijob = api_instance.get_namespaced_custom_object(
                group="kubeflow.org",
                version="v2beta1",
                namespace=self.default_namespace,
                plural="mpijobs",
                name=job_name,
            )
            if mpijob:
                logging.debug(f"MPIJob '{job_name}' found with details: {mpijob}.")
                return True
            else:
                logging.debug(f"MPIJob '{job_name}' is not yet observable.")
                return False
        except lazy.k8s.client.ApiException as e:
            if e.status == 404:
                logging.debug(f"MPIJob '{job_name}' not found.")
                return False
            else:
                logging.error(
                    f"An error occurred while checking if MPIJob '{job_name}' is observable: {e.reason}. "
                    f"Please check the job name, namespace, and Kubernetes API server."
                )
                raise

    def _is_batch_job_observable(self, job_name: str) -> bool:
        logging.debug(f"Attempting to observe batch job '{job_name}'.")
        try:
            return self.batch_v1.read_namespaced_job_status(name=job_name, namespace=self.default_namespace) is not None
        except lazy.k8s.client.ApiException as e:
            if e.status == 404:
                logging.debug(f"Batch job '{job_name}' not found.")
                return False
            else:
                logging.error(
                    f"An error occurred while checking if batch job '{job_name}' is observable: {e.reason}. "
                    f"Please check the job name, namespace, and Kubernetes API server."
                )
                raise

    def _is_dynamo_graph_deployment_observable(
        self, job_name: str, version: str = "v1alpha1", request_timeout: tuple[float, float] | None = None
    ) -> bool:
        logging.debug(f"Attempting to observe DynamoGraphDeployment '{job_name}'.")
        try:
            api_instance = self.custom_objects_api
            extra = {} if request_timeout is None else {"_request_timeout": request_timeout}
            deployment = api_instance.get_namespaced_custom_object(
                group="nvidia.com",
                version=version,
                namespace=self.default_namespace,
                plural="dynamographdeployments",
                name=job_name,
                **extra,
            )
            if deployment:
                logging.debug(f"DynamoGraphDeployment '{job_name}' found with details: {deployment}.")
                return True
            else:
                logging.debug(f"DynamoGraphDeployment '{job_name}' is not yet observable.")
                return False
        except lazy.k8s.client.ApiException as e:
            if e.status == 404:
                logging.debug(f"DynamoGraphDeployment '{job_name}' not found.")
                return False
            else:
                logging.error(
                    f"An error occurred while checking if DynamoGraphDeployment '{job_name}' "
                    f"is observable: {e.reason}. Please check the job name, namespace, and "
                    "Kubernetes API server."
                )
                raise

    def list_jobs(self) -> List[Any]:
        """
        List all jobs in the Kubernetes system's default namespace.

        Returns
            List[Any]: A list of jobs in the namespace.
        """
        logging.debug(f"Listing jobs in namespace '{self.default_namespace}'")
        return self.batch_v1.list_namespaced_job(namespace=self.default_namespace).items

    def create_node_group(self, name: str, node_list: List[str]) -> None:
        """
        Create a node group in the Kubernetes system.

        Args:
            name (str): The name of the node group.
            node_list (List[str]): List of node names to be included in the group.
        """
        logging.debug(f"Creating node group '{name}' with nodes: {node_list}")
        for node in node_list:
            body = {"metadata": {"labels": {"cloudai/node-group": name}}}
            logging.debug(f"Labeling node '{node}' with group '{name}'")
            self.core_v1.patch_node(node, body)

    def store_logs_for_job(
        self,
        job_name: str,
        output_dir: Path,
        selector: str | None = None,
        container: str | None = None,
        extra_containers: list[str] | None = None,
    ) -> None:
        """
        Retrieve and store logs for all pods associated with a given job.

        Args:
            job_name (str): The name of the job.
            output_dir (Path): The directory where logs will be saved.
            selector (str | None): Label selector to find the pods, instead of the kubeflow job-name label.
            container (str | None): Container to read; required for multi-container pods.
            extra_containers (list[str] | None): Further containers, stored best effort as <pod>_<container>.log.
        """
        if selector:
            pods = self.core_v1.list_namespaced_pod(namespace=self.default_namespace, label_selector=selector)
            pod_names = [p.metadata.name for p in pods.items]
        else:
            pod_names = self.get_pod_names_for_job(job_name)
        self._store_logs_for_pods(
            job_name, output_dir, pod_names, container=container, extra_containers=extra_containers
        )

    def _store_logs_for_pods(
        self,
        job_name: str,
        output_dir: Path,
        pod_names: list[str],
        *,
        container: str | None,
        extra_containers: list[str] | None,
        deadline: float | None = None,
    ) -> None:
        def request_kwargs() -> dict[str, Any] | None:
            if deadline is None:
                return {}
            remaining = deadline - time.monotonic()
            return {"_request_timeout": kubernetes_request_timeout(remaining)} if remaining > 0 else None

        if not pod_names:
            logging.debug(f"No pods found for job '{job_name}'")
            return

        output_dir.mkdir(parents=True, exist_ok=True)

        stdout_file_path = output_dir / "stdout.txt"

        with ExitStack() as files:
            stdout_file = None
            for pod_name in pod_names:
                read_kwargs = request_kwargs()
                if read_kwargs is None:
                    return
                try:
                    log_kwargs = {"container": container} if container else {}
                    logs = self.core_v1.read_namespaced_pod_log(
                        name=pod_name, namespace=self.default_namespace, **log_kwargs, **read_kwargs
                    )

                    log_file_path = output_dir / f"{pod_name}.txt"
                    with log_file_path.open("w") as log_file:
                        log_file.write(logs)
                    logging.debug(f"Logs for pod '{pod_name}' saved to '{log_file_path}'")

                    # Keep any existing stdout until a main log has been read.
                    stdout_file = stdout_file or files.enter_context(stdout_file_path.open("w"))
                    stdout_file.write(logs + "\n")

                except lazy.k8s.client.ApiException as e:
                    logging.debug(f"Error retrieving logs for pod '{pod_name}': {e}")

                for extra in extra_containers or []:
                    read_kwargs = request_kwargs()
                    if read_kwargs is None:
                        return
                    try:
                        extra_logs = self.core_v1.read_namespaced_pod_log(
                            name=pod_name, namespace=self.default_namespace, container=extra, **read_kwargs
                        )
                        (output_dir / f"{pod_name}_{extra}.log").write_text(extra_logs)
                    except Exception as e:  # best effort: the pod may not have this container
                        logging.debug(f"No '{extra}' logs for pod '{pod_name}': {e}")

    def get_pod_names_for_job(self, job_name: str) -> List[str]:
        """
        Retrieve pod names associated with a given job.

        Args:
            job_name (str): The name of the job.

        Returns:
            List[str]: A list of pod names associated with the job.
        """
        pod_names = []
        try:
            pods = self.core_v1.list_namespaced_pod(namespace=self.default_namespace)
            for pod in pods.items:
                if pod.metadata.labels and pod.metadata.labels.get("training.kubeflow.org/job-name") == job_name:
                    pod_names.append(pod.metadata.name)
        except lazy.k8s.client.ApiException as e:
            logging.error(f"Error retrieving pods for job '{job_name}': {e}")
        return pod_names
