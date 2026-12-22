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

import argparse
import datetime
import logging
import logging.config
import os
import signal
import types
from pathlib import Path
from typing import Callable

import click

import cloudai.core
import cloudai.handlers
from cloudai.systems.kubernetes import DgdCleanupError


def register_signal_handlers(signal_handler: Callable) -> None:
    """Register the CLI's termination signals for a running experiment."""
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
        signal.signal(sig, signal_handler)


def handle_dry_run_and_run(args: argparse.Namespace) -> int:
    """Translate CLI options and experiment outcomes into a process exit code."""
    try:
        system, tests, scenario = cloudai.handlers.load_experiment(
            args.test_scenario, args.system_config, tests_dir=args.tests_dir, hook_dir=args.hook_dir
        )
        if args.output_dir is not None:
            system.output_path = args.output_dir.absolute()
        runner = cloudai.handlers.create_experiment_runner(
            system,
            scenario,
            mode=args.mode,
            single_sbatch=args.single_sbatch,
        )
    except (
        cloudai.core.MissingTestError,
        cloudai.core.SystemConfigParsingError,
        cloudai.core.TestConfigParsingError,
        cloudai.core.TestScenarioParsingError,
        FileNotFoundError,
        OSError,
        ValueError,
    ) as exc:
        logging.error(str(exc))
        return 1

    def on_start(_experiment: object, cancel: Callable[[], None]) -> None:
        def cancel_on_signal(signum: int, _frame: types.FrameType | None) -> None:
            logging.info(f"Signal {signum} received, shutting down...")
            cancel()

        register_signal_handlers(cancel_on_signal)

    try:
        successful = cloudai.handlers.execute_experiment(
            runner,
            tests,
            enable_cache_without_check=args.enable_cache_without_check,
            on_start=on_start,
        )
    except cloudai.handlers.InstallationError:
        return 1
    except DgdCleanupError as exc:
        # The test results are already recorded; cleanup must still fail the run, but without a traceback.
        logging.error(str(exc))
        logging.debug("Cleanup failure details", exc_info=True)
        return 1

    if args.single_sbatch or not any(tr.is_dse_job for tr in scenario.test_runs):
        return 0
    return 0 if successful else 1


def setup_logging(log_file: str, log_level: str, mode: str = "w") -> None:
    """
    Configure logging for the application.

    Args:
        log_level (str): The logging level (e.g., DEBUG, INFO).
        log_file (str): The name of the log file.
        mode (str): The log file's open mode ("w" truncates, "a" appends).
    """
    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {log_level}")

    LOGGING_CONFIG = {
        "version": 1,
        "disable_existing_loggers": True,
        "formatters": {
            "standard": {"format": "%(asctime)s - %(levelname)s - %(message)s"},
            "short": {"format": "[%(levelname)s] %(message)s"},
        },
        "handlers": {
            "default": {
                "level": log_level.upper(),
                "formatter": "short",
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
            },
            "debug_file": {
                "level": "DEBUG",
                "formatter": "standard",
                "class": "logging.FileHandler",
                "filename": log_file,
                "mode": mode,
                # Opened at the first record, so a subcommand that reconfigures logging (reap-dgds --log-file)
                # never truncates the default ./debug.log first.
                "delay": True,
            },
        },
        "loggers": {
            "": {
                "handlers": ["default", "debug_file"],
                "level": "DEBUG",
                "propagate": False,
            },
            "bokeh": {
                "handlers": ["debug_file"],
                "propagate": False,
            },
            "kubernetes": {
                "handlers": [],
                "propagate": False,
            },
        },
    }
    logging.config.dictConfig(LOGGING_CONFIG)


def common_options(f):
    f = click.option(
        "--system-config",
        "system_cfg",
        required=True,
        envvar="CLOUDAI_SYSTEM_CONFIG",
        type=click.Path(exists=True, resolve_path=True, path_type=Path),
        help="System config path. Can also be set via the CLOUDAI_SYSTEM_CONFIG environment variable.",
    )(f)
    f = click.option(
        "--tests-dir",
        required=False,
        type=click.Path(exists=True, resolve_path=True, path_type=Path, file_okay=False, dir_okay=True),
        help="Directory with Test configs.",
    )(f)
    f = click.option(
        "--test-scenario",
        "scenario_cfg",
        required=True,
        type=click.Path(exists=True, resolve_path=True, path_type=Path),
        help="Scenario config path.",
    )(f)
    f = click.option(
        "--hook-dir",
        required=False,
        default=None,
        type=click.Path(exists=True, resolve_path=True, path_type=Path, file_okay=False, dir_okay=True),
        help="Directory with hook scenario and test configs.",
    )(f)
    return f


output_dir_opt = click.option(
    "--output-dir",
    default=None,
    required=False,
    type=click.Path(resolve_path=True, path_type=Path, writable=True, file_okay=False),
    help="Output directory",
)
cache_without_check_opt = click.option(
    "--enable-cache-without-check",
    is_flag=True,
    default=False,
    help="Enable cache without checking.",
)
single_sbatch_opt = click.option(
    "--single-sbatch", is_flag=True, default=False, help="Use single sbatch for all test runs (Slurm only)."
)


@click.group(name="CloudAI", context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--log-file", default="debug.log", help="Log file path for storing verbose output.")
@click.option("--log-level", default="INFO", help="Log level for standard output.")
@click.version_option(prog_name="CloudAI")
def main(log_file, log_level):
    """CloudAI is a benchmark framework focused on grading Data Center scale AI systems."""
    # The handler opens log_file with mode "w" at its first record; never let that truncate the default run index.
    # reap-dgds reconfigures logging before any record (the handler is delayed) and guards the file itself.
    if click.get_current_context().invoked_subcommand != "reap-dgds":
        _log_file_is_index(log_file, None, "--log-file")
    setup_logging(log_file, log_level)


@main.command()
@common_options
def install(system_cfg: Path, tests_dir: Path, scenario_cfg: Path, hook_dir: Path | None):
    """Install the necessary components for workloads."""
    args = argparse.Namespace(
        system_config=system_cfg,
        tests_dir=tests_dir,
        test_scenario=scenario_cfg,
        hook_dir=hook_dir,
        mode="install",
    )
    exit(cloudai.handlers.handle_install_and_uninstall(args))


@main.command()
@common_options
def uninstall(system_cfg: Path, tests_dir: Path, scenario_cfg: Path, hook_dir: Path | None):
    """Uninstall the components used by workloads."""
    args = argparse.Namespace(
        system_config=system_cfg,
        tests_dir=tests_dir,
        test_scenario=scenario_cfg,
        hook_dir=hook_dir,
        mode="uninstall",
    )
    exit(cloudai.handlers.handle_install_and_uninstall(args))


@main.command()
@common_options
@output_dir_opt
@cache_without_check_opt
@single_sbatch_opt
def dry_run(
    system_cfg: Path,
    tests_dir: Path,
    scenario_cfg: Path,
    hook_dir: Path | None,
    output_dir: Path,
    enable_cache_without_check: bool,
    single_sbatch: bool,
):
    """Dry run a scenario without executing it."""
    args = argparse.Namespace(
        system_config=system_cfg,
        tests_dir=tests_dir,
        test_scenario=scenario_cfg,
        hook_dir=hook_dir,
        output_dir=output_dir,
        mode="dry-run",
        enable_cache_without_check=enable_cache_without_check,
        single_sbatch=single_sbatch,
    )
    exit(handle_dry_run_and_run(args))


@main.command()
@common_options
@output_dir_opt
@cache_without_check_opt
@single_sbatch_opt
def run(
    system_cfg: Path,
    tests_dir: Path,
    scenario_cfg: Path,
    hook_dir: Path | None,
    output_dir: Path,
    enable_cache_without_check: bool,
    single_sbatch: bool,
):
    """
    Run all the workloads from a scenario.

    It includes installing necessary components, executing the scenario, and generating reports.
    """
    args = argparse.Namespace(
        system_config=system_cfg,
        tests_dir=tests_dir,
        test_scenario=scenario_cfg,
        hook_dir=hook_dir,
        output_dir=output_dir,
        mode="run",
        enable_cache_without_check=enable_cache_without_check,
        single_sbatch=single_sbatch,
    )
    exit(handle_dry_run_and_run(args))


@main.command()
@common_options
@click.option(
    "--result-dir",
    required=True,
    type=click.Path(exists=True, resolve_path=True, path_type=Path, file_okay=False),
    help="Path to a scenario results directory.",
)
def generate_report(system_cfg: Path, tests_dir: Path, scenario_cfg: Path, hook_dir: Path | None, result_dir: Path):
    """
    Generate a report from the results of a scenario.

    While this process is automatically executed as part of "run" command, one can also invoke it manually using this
    command.
    """
    args = argparse.Namespace(
        system_config=system_cfg,
        tests_dir=tests_dir,
        test_scenario=scenario_cfg,
        hook_dir=hook_dir,
        result_dir=result_dir,
    )
    exit(cloudai.handlers.handle_generate_report(args))


@main.command()
@click.argument(
    "configs_dir",
    type=click.Path(exists=True, resolve_path=True, path_type=Path, file_okay=True, dir_okay=True),
)
@click.option(
    "--tests-dir",
    type=click.Path(exists=True, resolve_path=True, path_type=Path, file_okay=False, dir_okay=True),
    help="Directory with Test configs.",
)
def verify_configs(configs_dir: Path, tests_dir: Path):
    """Verify the configuration TOML files."""
    args = argparse.Namespace(configs_dir=configs_dir, tests_dir=tests_dir)
    raise click.exceptions.Exit(1 if cloudai.handlers.handle_verify_all_configs(args) else 0)


@main.command()
@click.argument("type", type=click.Choice(["reports", "agents", "reward-functions"], case_sensitive=False))
@click.option("-v", "--verbose", is_flag=True, default=False, help="Verbose output.")
def list(type: str, verbose: bool):
    """List available in Registry items."""
    cloudai.handlers.handle_list_registered_items(type, verbose)


def _parse_not_before(value: str) -> datetime.datetime:
    try:
        when = datetime.datetime.fromisoformat(value)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--not-before") from exc
    if when.tzinfo is None:
        raise click.BadParameter("needs a UTC offset", param_hint="--not-before")
    return when


def _same_file(a: Path, b: Path) -> bool:
    """Return whether both paths name the same file (symlinks and hard links included)."""
    try:
        if a.exists() and b.exists():
            return a.samefile(b)
    except OSError:
        pass
    return a.resolve() == b.resolve()


def _index_paths(index: Path | None) -> list[Path]:
    """List every run-index path a log file must never name (explicit, env-configured and built-in)."""
    from cloudai.systems.kubernetes import dgd_runs

    paths = [index, dgd_runs.index_path(), Path(dgd_runs.DEFAULT_INDEX).expanduser()]
    return [Path(os.path.abspath(p)) for p in paths if p is not None]


def _log_file_is_index(log_file: str | Path, index: Path | None, what: str) -> Path:
    """
    Return the log path as logging.FileHandler will open it.

    Uses os.path.abspath, so ".." collapses lexically before any symlink. Refuses with a usage error when the path is,
    or cannot be shown not to be, any index path (_index_paths).

    Called wherever a log handler can open in mode "w": main() for every subcommand but reap-dgds, reap-dgds itself.
    """
    try:
        normalized = Path(os.path.abspath(log_file))
        aliased = any(_same_file(normalized, p) for p in _index_paths(index))
    except (OSError, RuntimeError) as exc:
        raise click.UsageError(f"cannot compare {what} {log_file} with the index: {exc}") from exc
    if aliased:
        raise click.UsageError(f"{what} must not be the --index file")
    return normalized


def _check_reap_args(
    mark_done: str | None,
    uid: str | None,
    not_before: str | None,
    reap_now: bool,
    kube_context: str | None,
    namespace: str | None,
    reap_log_file: Path | None,
    index: Path | None = None,
) -> Path | None:
    """
    Raise usage errors for reap-dgds before anything is reaped.

    Covers empty values, bad combinations and an unwritable log file.

    Returns the normalized --log-file path (the one value checked, probed and then opened), or None.
    """
    for flag, value in (
        ("--mark-done", mark_done),
        ("--uid", uid),
        ("--not-before", not_before),
        ("--namespace", namespace),
        ("--kube-context", kube_context),
        ("--log-file", None if reap_log_file is None else str(reap_log_file)),
    ):
        if value is not None and (not value.strip() or (flag == "--log-file" and value == ".")):
            raise click.UsageError(f"{flag} must not be empty")
    if mark_done is not None and uid is not None:
        raise click.UsageError("--mark-done and --uid are exclusive")
    if (not_before is not None or reap_now or kube_context is not None or namespace is not None) and uid is None:
        raise click.UsageError("--not-before, --now, --kube-context and --namespace need --uid")
    if not_before is not None and reap_now:
        raise click.UsageError("--now and --not-before are exclusive")
    if reap_log_file is None:
        return None
    reap_log_file = _log_file_is_index(reap_log_file, index, "--log-file")
    try:
        reap_log_file.parent.mkdir(parents=True, exist_ok=True)
        reap_log_file.open("a").close()
    except OSError as exc:
        raise click.UsageError(f"--log-file {reap_log_file} is not writable: {exc}") from exc
    return reap_log_file


@main.command()
@click.option(
    "--index",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Run index (default: $CLOUDAI_DGD_RUNS_INDEX or ~/.cloudai/dgd-runs.jsonl).",
)
@click.option(
    "--mark-done",
    "mark_done",
    metavar="UID",
    default=None,
    help="Close one open record by hand, only after verifying its DGD is absent (404 or another UID).",
)
@click.option("--uid", default=None, help="Reap this record only (a done record is a no-op).")
@click.option(
    "--not-before",
    "not_before",
    default=None,
    metavar="ISO8601",
    help="With --uid: wait until this time (with a UTC offset) before reaping.",
)
@click.option(
    "--now",
    "reap_now",
    is_flag=True,
    default=False,
    help="With --uid: reap at once, before the deadline (exclusive with --not-before). Idempotent.",
)
@click.option("--kube-context", default=None, help="With --uid: refuse unless the record's kube context is this.")
@click.option("--namespace", default=None, help="With --uid: refuse unless the record's namespace is this.")
@click.option(
    "--log-file",
    "reap_log_file",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Append this command's debug log to PATH (instead of the top-level --log-file).",
)
def reap_dgds(
    index: Path | None,
    mark_done: str | None,
    uid: str | None,
    not_before: str | None,
    reap_now: bool,
    kube_context: str | None,
    namespace: str | None,
    reap_log_file: Path | None,
):
    """Delete, by recorded UID only, every ai_dynamo_k8s DGD whose run record is open and past its deadline."""
    from cloudai.systems.kubernetes import dgd_runs

    reap_log_file = _check_reap_args(
        mark_done, uid, not_before, reap_now, kube_context, namespace, reap_log_file, index
    )
    if reap_log_file is None:
        # The top-level handler stays active and opens its file with mode "w", which would truncate the index.
        root_log_file = click.get_current_context().find_root().params.get("log_file")
        if root_log_file:
            _log_file_is_index(root_log_file, index, "the top-level --log-file")
    if reap_log_file is not None:
        setup_logging(str(reap_log_file), click.get_current_context().find_root().params["log_level"], mode="a")
    if mark_done is not None:
        try:
            logging.info(dgd_runs.close_record(mark_done, index))
        except Exception as exc:
            logging.error(f"Not closing {mark_done}: {type(exc).__name__}: {exc}")
            exit(1)
        exit(0)
    if uid is not None:
        when = _parse_not_before(not_before) if not_before is not None else None
        problems = dgd_runs.reap_uid(uid, index, when, force=reap_now, kube_context=kube_context, namespace=namespace)
    else:
        problems = dgd_runs.reap(index)
    for problem in problems:
        logging.error(problem)
    exit(1 if problems else 0)


@main.command()
@click.option("--run-name", required=True, help="The scenario's name (name in the test scenario TOML).")
@click.option(
    "--output-dir",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="The --output-dir the run will be given; the approval is written there and read from there only.",
)
@click.option("--gpu-count", required=True, type=click.IntRange(min=1), help="Most GPUs one DGD may request.")
@click.option(
    "--hard-stop-gpu-hours",
    required=True,
    type=click.FloatRange(min=0, min_open=True),
    help="Cap on the sum over the scenario's tests of time_limit x DGD GPUs.",
)
@click.option("--approved-by", required=True, help="Who approved the GPU spend.")
@click.option("--decision-reference", required=True, help="Where the decision is recorded.")
def approval_write(
    run_name: str,
    output_dir: Path,
    gpu_count: int,
    hard_stop_gpu_hours: float,
    approved_by: str,
    decision_reference: str,
):
    """Write gpu-approval.json for one ai_dynamo_k8s run (atomic; never overwrites an existing file)."""
    from cloudai.systems.kubernetes import dgd_runs

    try:
        path = dgd_runs.write_approval(
            output_dir=output_dir,
            run_name=run_name,
            gpu_count=gpu_count,
            hard_stop_gpu_hours=hard_stop_gpu_hours,
            approved_by=approved_by,
            decision_reference=decision_reference,
        )
    except (OSError, ValueError) as exc:
        logging.error(f"Not writing the approval: {type(exc).__name__}: {exc}")
        exit(1)
    logging.info(f"Wrote {path}")
    exit(0)
