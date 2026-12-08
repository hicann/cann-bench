# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import shutil
import subprocess
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[2] / "scripts" / "utils" / "build_golden_wheel.sh"


def _run_with_python_stub(tmp_path, args):
    bash = shutil.which("bash") or "/bin/bash"
    if not Path(bash).exists():
        pytest.skip("Bash is required for shell entrypoint tests")
    project = tmp_path / "bench"
    utils_dir = project / "scripts" / "utils"
    utils_dir.mkdir(parents=True)
    script = utils_dir / SCRIPT.name
    script.write_text(SCRIPT.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    (utils_dir / "build_golden_wheel.py").write_text("# stub\n", encoding="utf-8", newline="\n")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture = tmp_path / "argv.txt"
    python_stub = bin_dir / "python"
    python_stub.write_text(
        "#!/bin/bash\n"
        'if [[ "$1" == "-c" ]]; then exit 0; fi\n'
        'shift\n'
        'printf "%s\n" "$@" > "$CAPTURE_ARGV_FILE"\n',
        encoding="utf-8",
        newline="\n",
    )
    python_stub.chmod(0o755)
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "CAPTURE_ARGV_FILE": str(capture),
    }
    res = subprocess.run(
        [bash, str(script), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=5,
        stdin=subprocess.DEVNULL,
    )
    argv = capture.read_text(encoding="utf-8").splitlines() if capture.exists() else []
    return res, argv


@pytest.mark.parametrize(
    "args",
    [
        ["--operator"],
        ["--operator", ""],
        ["--operator", "--install"],
        ["--level"],
        ["--level", ""],
        ["--level", "-v"],
        ["--task-dir"],
        ["--task-dir", "--clean"],
        ["--output-dir"],
        ["--output-dir", ""],
    ],
)
def test_build_golden_wheel_rejects_missing_or_flag_option_values(tmp_path, args):
    res, argv = _run_with_python_stub(tmp_path, args)
    assert res.returncode != 0
    assert "缺少有效参数值" in res.stderr
    assert argv == []


def test_build_golden_wheel_forwards_valid_options(tmp_path):
    task_dir = str(tmp_path / "tasks")
    output_dir = str(tmp_path / "out")
    res, argv = _run_with_python_stub(
        tmp_path,
        ["--operator", "add", "--operator", "mul", "--level", "1", "--task-dir", task_dir, "--output-dir", output_dir],
    )
    assert res.returncode == 0
    assert argv == ["--task-dir", task_dir, "--operator", "add", "mul", "--level", "1", "--output-dir", output_dir]
