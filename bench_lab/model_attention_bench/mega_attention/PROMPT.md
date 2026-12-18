# MegaAttentionDsl 开发任务

依据 [task/desc.md](task/desc.md) 和 [task/proto.yaml](task/proto.yaml) 从零实现 `mega_attention_dsl`，按名接收全部输入和计算属性，返回七个张量。完整计算及 Window 写回必须在单个设备 kernel 内完成，请求边界、索引、页表和写槽从本次运行时输入读取。

公开用例包括 15 个请求共 95 行、17 个请求共 97 或 95 行，以及单请求单行和 3 个请求共 37 行的零历史场景。按 `cu_seqlens_q` 确定请求边界，从实际输入读取每个请求的历史长度、页表宽度和缓存页数。Window 和 CMP 均使用 FP8，每行 544 字节。

题包采用仓库 `tasks/level5` 的四类文件：

- `desc.md`：计算定义、接口、合法输入域与验收约束。
- `proto.yaml`：输入、输出、属性及 schema。
- `cases.yaml` / `cases.csv`：十四个公开用例，内容保持一致。
- `golden.py`：CPU 参考与耦合输入生成。

`history` 和 `variant` 仅用于生成用例，不是候选接口属性。公开 Golden 可用于理解和自检。独立设备正确性检查见 [evaluator/README.md](evaluator/README.md)。题包处于 `bench_lab`，正式题集注册和硬件性能计分尚未接入。

交付可重建的源码、构建与运行命令，以及实际执行的正确性、单 kernel、动态输入和性能验证证据。记录设备、软件版本、对照基线及计时方法；未验证项明确标记，不以 CPU 自检代替 NPU 验收。
