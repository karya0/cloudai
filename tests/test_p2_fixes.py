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


import os
from pathlib import Path
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from cloudai.cli import main
from cloudai.systems.kubernetes import KubernetesSystem


def test_reap_dgds_rejects_top_level_log_file_aliasing_index(tmp_path: Path) -> None:
    index = tmp_path / "index.jsonl"
    index.write_text("keep\n")
    link = tmp_path / "link.log"
    os.link(index, link)  # hard link: resolve() differs, samefile() does not

    for top in (index, link):
        result = CliRunner().invoke(main, ["--log-file", str(top), "reap-dgds", "--index", str(index)])
        assert result.exit_code != 0
        assert "--index" in result.output
        assert index.read_text() == "keep\n"


def test_reap_dgds_rejects_hard_linked_reap_log_file(tmp_path: Path) -> None:
    index = tmp_path / "index.jsonl"
    index.write_text("keep\n")
    link = tmp_path / "link.log"
    os.link(index, link)

    result = CliRunner().invoke(main, ["reap-dgds", "--index", str(index), "--log-file", str(link)])
    assert result.exit_code != 0
    assert index.read_text() == "keep\n"


def test_log_cleanup_hint_swallows_permission_error(tmp_path: Path) -> None:
    job = MagicMock()
    job.test_run.output_path = tmp_path
    with patch.object(Path, "is_file", side_effect=PermissionError("denied")):
        KubernetesSystem._log_cleanup_hint(job)  # must not raise
