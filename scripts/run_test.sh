#!/usr/bin/env bash
# skeleton 分支的本地测试入口。
#
# 这个脚本只运行 skeleton 仓库现有的普通处理器测试，不是 master 的完整
# UT/ST 测试脚本。合入 master 时应保留 master 的 scripts/run_test.sh。
#
# 用法:
#   bash scripts/run_test.sh ut
#   bash scripts/run_test.sh all
#   bash scripts/run_test.sh ut -v
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

usage() {
    cat <<'EOF'
skeleton 测试入口

用法:
  bash scripts/run_test.sh [ut|all|e2e] [unittest 参数]

测试类型:
  ut    运行 tests/ 下的单元测试，默认选项
  all   先校验任务和题集结构，再运行单元测试
  e2e   skeleton 暂时没有端到端测试，跳过

示例:
  bash scripts/run_test.sh ut
  bash scripts/run_test.sh ut -v
  bash scripts/run_test.sh all
EOF
}

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    if command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN=python3
    else
        echo "[ERROR] 找不到 Python 解释器: ${PYTHON_BIN}" >&2
        exit 127
    fi
fi

TARGET="${1:-ut}"
if [ "$#" -gt 0 ]; then
    shift
fi

export PYTHONPATH="${PROJECT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
cd "${PROJECT_DIR}"

run_unit_tests() {
    echo "运行 skeleton 单元测试"
    echo "PYTHONPATH=${PYTHONPATH}"
    "${PYTHON_BIN}" -m unittest discover -s tests -p 'test_*.py' "$@"
}

case "${TARGET}" in
    ut)
        run_unit_tests "$@"
        ;;
    all)
        "${PYTHON_BIN}" -m cannbench validate --schema
        run_unit_tests "$@"
        ;;
    e2e)
        echo "skeleton 分支暂时没有端到端测试，跳过。"
        ;;
    -h|--help)
        usage
        ;;
    *)
        echo "[ERROR] 未知测试类型: ${TARGET}" >&2
        usage >&2
        exit 2
        ;;
esac
