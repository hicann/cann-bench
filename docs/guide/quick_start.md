# 快速入门

**文档版本：参见 [changelog](../changelog.md)**

本文档介绍如何使用评测工程进行算子代码生成评测。

## 前置条件

- Python 3.10+
- PyTorch 2.10.0 + torch_npu 2.10.0.post4；x86_64 的 pip 清单使用 torch 2.10.0+cpu
- Linux 昇腾环境；Python CLI 的若干模块会导入 torch_npu，`--device cpu` 不代表所有 CLI 路径都能在未安装扩展的纯 CPU 环境运行
- CANN 9.1.0 及以上版本（NPU 模式）

> CANN 版本不得低于 9.1.0：ACLNN 示例（examples/aclnn_launch_example）引用的 `aclnn_kernels/contiguous.h` 头文件仅在 CANN 9.1.0+ 提供。使用前请 source 对应版本的环境脚本并确认 `ASCEND_HOME_PATH` 指向 9.1.0+ 的 CANN 安装目录：
>
> ```bash
> source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 按实际安装路径调整
> ```
>
> ⚠️ **已知问题（CANN 9.2.0）**：在 CANN 9.2.0 环境下，ACLNN 示例构建出的 `.run` 包安装验证可能失败，报 `undefined symbol: aclnnInnerMlaPrologV3V1`（该符号在 9.2.0 中由 `libopapi_transformer.so` 而非 `libopapi.so` 提供），即使加 `--force` 跳过验证，`import cann_bench` 也会失败。规避方法：`--force` 安装后在运行前预加载该库：
>
> ```bash
> ./dist/cann_bench_*.run --quiet --force
> export LD_PRELOAD="$ASCEND_HOME_PATH/$(uname -m)-linux/lib64/libopapi_transformer.so:${LD_PRELOAD}"
> ```
>
> 在 CANN 9.1.0 环境下无此问题；如条件允许，快速体验建议使用 CANN 9.1.0。

## 安装

仓内运行通常不需要安装本项目包，只需安装依赖并配置 `PYTHONPATH`：

```bash
pip install -r requirements.txt
export PYTHONPATH="$(pwd)/src:${PYTHONPATH}"
```

> 仓库根目录已提供 `pyproject.toml`，但推荐的仓内运行方式仍是 `PYTHONPATH=src`。
> 若使用 `pip install -e .`，pip 会解析完整依赖（包括 `torch` / `torch_npu`），请确保当前 Python、CANN 和 NPU 依赖版本匹配。

## 评测命令

编写或生成算子前，请先阅读[评测输入与接口规范](../spec/submission_spec.md)，了解解包后 `source_dir`、`build.sh`/wheel 约束、接口发现方式及 auto-pipeline 校验规则编号，再阅读[算子提交行为与禁止规则](submission_rules.md)，了解检测范围、提交约束、违规处理及行为示例。通过 `cannbench.com` 网站提交时还需满足网站自身的 ZIP 上传规则。

### 评测会话

每次评测（含 Golden 自验证）或运行 `bash scripts/run_test.sh`，建议使用未加载自定义 vendor 环境的独立终端，仅激活所需 Python 环境并加载对应版本的 CANN 基础环境。不要复用先前手动加载 vendor 做独立算子调用的终端；从该终端启动子 shell 也会继承环境。

ACLNN 示例的 `libcust_opapi.so` 含有与内置算子同名的 `aclnnAdd`。手动加载 vendor 后，`ASCEND_CUSTOM_OPP_PATH`、`LD_LIBRARY_PATH` 中的 vendor 路径可能使原生 NPU 算子调用进入自定义实现，导致评测或测试进程段错误。请确保新终端未从启动脚本自动加载旧 vendor；在干净环境中启动新的 Python 进程。卸载 wheel 不会清理这些环境变量。

### 快速体验（评测任务样例）

项目提供了 Add/Sqrt 两个轻量评测任务 fixture，可用于快速验证评测流水线是否正常工作：

```bash
# 评测 add 算子
./scripts/run_evaluation.sh --source-dir examples/aclnn_launch_example \
    --task-dir examples/tasks/level2/add --no-perf

# 评测目录下所有 fixture 算子（add + sqrt）
./scripts/run_evaluation.sh --source-dir examples/aclnn_launch_example \
    --task-dir examples/tasks --no-perf
```

样例的 `metadata/VERSION` 为 `1.0.0`，默认使用评分权重档 `1`。
权重档取自评测集大版本；对旧版或自定义 fixture，可在命令前设置
`CANN_BENCH_SCORE_WEIGHTS=1` 显式选择档位。样例性能数据为占位值，
仅用于 `--no-perf` 流程验证，不用于衡量性能。

详见 [examples/tasks/README.md](../../examples/tasks/README.md)。

评测成功后若要在独立 Python 进程中直接调用 `cann_bench.add`，还需在当前终端加载 `.run` 实际安装的 vendor 环境。评测脚本中的环境配置不会传回终端：

```bash
# 已 source CANN 的 set_env.sh；按 .run 安装输出调整实际 vendor 目录
export CANN_BENCH_VENDOR_DIR="${ASCEND_OPP_PATH:-${ASCEND_HOME_PATH}/opp}/vendors/custom_ops"
source "${CANN_BENCH_VENDOR_DIR}/bin/set_env.bash"
```

再启动 Python 执行调用。旧安装没有环境脚本时，手动配置及动态库排查步骤见 [ACLNN 示例安装使用](../../examples/aclnn_launch_example/README.md#安装使用)。

独立调用时使用 CPU 计算数值对照（如 `x.cpu() + y.cpu()`）；完成后，后续评测和仓库测试请切换回[干净会话](#评测会话)。

### 从源码目录评测（推荐）

自动扫描、编译、安装 AI 生成的算子源码：

```bash
./scripts/run_evaluation.sh --source-dir /path/to/ai_ops
```

使用 `--source-dir` 或第一个位置参数指定源码目录时，脚本会先卸载当前 Python 环境中
已安装的 `cann_bench` / `cann_bench_golden`，以避免与本次构建的包发生算子注册冲突。
这也会卸载此前手工安装的 golden 或 ACLNN 示例 wheel，评测结束或失败后不会自动恢复原包。

### 评测指定算子

以下不带 `--source-dir` 的命令使用当前 Python 环境中的 `cann_bench` 包，需先安装包含
目标算子实现的 wheel。若刚运行过上面的源码评测，请重新安装所需 wheel；Add/Sqrt 示例包
只能评测它实际提供实现的算子。需要 golden 自验证时，可以先执行：

```bash
./scripts/utils/build_golden_wheel.sh --install
```

评测自己的实现时，重新执行 `python -m pip install --force-reinstall --no-deps /path/to/cann_bench.whl`
（将路径替换为实际 wheel），或继续通过 `--source-dir` 指定对应源码目录。

正式评测集会随版本变化，先运行 `./scripts/run_evaluation.sh -a list` 查看当前算子。
以下命令中的 `TASK_DIR` 填写实际的 `tasks/levelN/<op>` 目录，`OPERATOR_NAME`
填写该目录 `proto.yaml` 中的 `operator.name`；后续命令沿用这两个变量。

```bash
# 评测指定目录
./scripts/run_evaluation.sh --task-dir tasks/level1

# 评测单个算子目录
./scripts/run_evaluation.sh --task-dir "$TASK_DIR"

# 按算子名称筛选
./scripts/run_evaluation.sh --operator "$OPERATOR_NAME"

# 评测单个用例
./scripts/run_evaluation.sh --operator "$OPERATOR_NAME" --case-id 1

# 仅精度验证（不采集性能）
./scripts/run_evaluation.sh --operator "$OPERATOR_NAME" --no-perf

# 设置 warmup/repeat 参数
./scripts/run_evaluation.sh --operator "$OPERATOR_NAME" --warmup 5 --repeat 10
```

### 多卡并行评测

不指定 `--device-id` 时自动使用全部可用 NPU 卡：

```bash
# 多卡并行（自动检测）
./scripts/run_evaluation.sh --operator "$OPERATOR_NAME"

# 指定每卡进程数
./scripts/run_evaluation.sh --operator "$OPERATOR_NAME" --processes-per-card 4

# 指定进程超时
./scripts/run_evaluation.sh --operator "$OPERATOR_NAME" --timeout-per-process 600
```

### 单卡评测

```bash
# 单卡模式（指定设备 ID）
./scripts/run_evaluation.sh --device-id 0 --operator "$OPERATOR_NAME"
```

### 查看算子信息

```bash
# 列出所有算子
./scripts/run_evaluation.sh -a list

# 查看算子详情
./scripts/run_evaluation.sh -a info --operator "$OPERATOR_NAME"

# 查看配置
./scripts/run_evaluation.sh -a config
```

## 高级选项

`./scripts/run_evaluation.sh` 支持的参数：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--device <type>` | 设备类型 (cpu/npu) | npu |
| `--device-id <id>` | NPU 设备 ID（不指定则多卡并行） | None |
| `--processes-per-card <n>` | 每卡进程数（多卡模式） | 2 |
| `--timeout-per-process <n>` | 单进程超时（秒，等价于 cli `--timeout-per-operator`） | 300 |
| `--warmup <n>` | 预热次数 | 3 |
| `--repeat <n>` | 采集次数 | 5 |
| `--no-perf` | 关闭性能采集（仅精度验证） | False |
| `--perf-batch-cases` | 同一 TaskUnit 的 case 共用一次 Profiler；归属不确定时自动逐 case 回退 | True |
| `--no-perf-batch-cases` | 关闭批量 case，恢复逐 case Profiler | False |
| `--perf-batch-case-memory-limit-mb <mb>` | correctness 阶段单 case VmRSS 峰值上限；超限或采样失败的 case 改走逐 case Profiler | 32768 |
| `--profiler-level <level>` | Profiler 级别 (Level1/Level2) | Level1 |
| `--reports-dir <path>` | 报告输出目录 | reports/ 或 reports/&lt;bench_name&gt;/ |
| `--eval-seed <n>` | 输入生成种子 | 0（自动确定性） |
| `--input-dist <dist>` | uniform / normal（别名 norm） | uniform |
| `--build-timeout <seconds>` | 构建超时，正整数秒；CLI > CANN_BENCH_BUILD_TIMEOUT_SEC > 默认 | 600 |

> shell 已支持 `--reports-dir`、`--eval-seed`、`--input-dist` 和 `--build-timeout`。需要 `--op-timeout-sec` / `--no-iterative-compile` / `--eval-code` 等其他选项时可直调 CLI：
> ```bash
> PYTHONPATH=src python -m kernel_eval.cli eval --source-dir /path/to/ai_ops \
>     --op-timeout-sec 480
> ```
> 当前参数以 `bash scripts/run_evaluation.sh --help` 和 `PYTHONPATH=src python -m kernel_eval.cli eval --help` 为准；设计文档中的参数表是设计时快照。

## Golden 自验证

将 golden 函数打包成 `cann_bench` whl，通过 `run_evaluation.sh` 验证 golden(NPU) 与 golden(CPU fp64) 的精度一致性：

开始前按[评测会话说明](#评测会话)使用干净终端，避免先前加载的自定义 vendor 环境影响 Golden 中的原生 NPU 运算。

先运行 `./scripts/run_evaluation.sh -a list` 查看当前题集。下面的 `<op_name>`、
`level<N>` 和 `<op_dir>` 都是占位值，执行前请替换为实际值：`OP_NAME` 使用所选
目录 `proto.yaml` 中的 `operator.name`，`TASK_DIR` 使用同一算子的目录路径。
算子名称和目录名不一定相同，不要通过名称直接拼接路径。

```bash
# 1. 替换占位值，选择当前题集中的同一个算子
OP_NAME="<op_name>"
TASK_DIR="tasks/level<N>/<op_dir>"

# 2. 构建所选算子的 golden whl 并安装
./scripts/utils/build_golden_wheel.sh --operator "$OP_NAME" --install

# 3. 评测（golden 作为 AI 算子，golden(CPU fp64) 作为参考）
./scripts/run_evaluation.sh --task-dir "$TASK_DIR" --no-perf
```

验证其他算子时，同时修改构建的 `--operator` 和评测的 `--task-dir`；省略构建的
`--operator` 则打包全部 golden。完成横幅中的评测路径也是占位值，执行前请替换为
本次已打包算子的实际目录；使用自定义题集时填写对应路径。
安装后直接运行不带 `--source-dir` 的命令，以使用该 golden wheel。

> ⚠️ **`cann_bench` 包名冲突**：golden whl 与 [examples/aclnn_launch_example](../../examples/aclnn_launch_example/) 构建的 wheel 同名（都叫 `cann_bench`），二者互斥。golden wheel 是纯 Python 包，只提供 `torch.ops.cann_bench` 下的 golden 算子（取决于当前评测集），**不包含**示例的 `cann_bench.add` / `cann_bench.sqrt`。golden 自验证完成后如需使用示例算子，请先卸载 golden wheel，再安装示例 wheel 或将示例目录加入 `PYTHONPATH`：
>
> ```bash
> pip uninstall -y cann_bench
> pip install --force-reinstall --no-deps examples/aclnn_launch_example/dist/cann_bench-*.whl
> # 或：export PYTHONPATH="$(pwd)/examples/aclnn_launch_example:${PYTHONPATH}"
> ```

## 评测报告

默认 NPU 脚本入口分正确性、性能和最终汇总阶段；`--no-perf` 不请求性能阶段。精度失败、候选运行失败、性能未完成和 `reference_invalid` 的含义不同：参考失效表示评分不可判定，不能视为候选零分。退出码契约见[评测规范](../spec/benchmark_spec.md)。

评测完成后，报告输出到 `reports/`（其它评测集为 `reports/<bench_name>/`）目录。文件名由“语义前缀 + 阶段 + 时间戳”组成，形如 `<bench>_<stage>_eval_<时间戳>.{json,md,html}`（cann 分阶段评测会分别产出 `cann_correctness_eval_*`、`cann_performance_eval_*`、`cann_final_eval_*`）：

- `<...>.json`：JSON 格式详细报告
- `<...>.md`：Markdown 格式报告
- `<...>.html`：HTML 格式报告
- `reports/prof_data/`：性能采集数据

从已有 JSON 重建 HTML 时，当前脚本默认模板仍指向不存在的 `tasks/description.html`。可显式指定归档模板：

```bash
JSON_REPORT="reports/cann_final_eval_YYYYMMDD_HHMMSS.json"  # 替换为实际文件名
bash scripts/utils/gen_report.sh --json "$JSON_REPORT" \
  --template archives/season1/tasks/description.html
```

此模板来自 Season1，当前评分以 JSON 字段及规范为准。脚本重建尚未完整透传所有新增诊断/评分字段，不应覆盖原始 JSON，也不能把重建 HTML 当作新的评分结果。

## 下一步

- [评测输入与接口规范](../spec/submission_spec.md)：解包后的目录、构建、接口和校验规则编号
- [算子提交行为与禁止规则](submission_rules.md)：检测范围、提交约束、违规处理及行为示例
- [贡献指南](contributing.md)：如何提交新算子评测任务
- [评测基准规范](../spec/benchmark_spec.md)：算子定义和精度标准
- [评测工程设计](../design/evaluator_design.md)：评测器架构设计
- [性能采集设计](../design/perf_collection_design.md)：性能采集机制设计
