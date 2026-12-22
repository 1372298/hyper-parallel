# Qwen3-0.6B 掩码复用实验

换机后建议先跑 `probe` 复核单卡正确性，再用 `replay` 在同一台机器测基线和候选。
[实验报告](REPORT.md) · [RSI 报告](RSI_REPORT.md) · [910B3 测量记录](results/910b3.json)

**当前只取得单卡注意力结果。** 原八卡基线因资源冲突停止，整步 MFU 相对提高 5% 的目标仍需验证。

## 环境

从仓库根目录执行。使用匹配机器的 Ascend 驱动、CANN 9.2.0 和 Python 3.11 环境，安装兼容的 torch 2.13.0、torch_npu 2.13.0 和本仓库训练依赖。
原环境还使用 transformers 5.19.0、torchdata 0.11.0、NumPy 1.26.4、PyYAML 6.0.3 和 pybind11 3.1.0。
首次构建索引需要 C++ 编译器。已有 `env-use` 环境时可先执行 `source ~/env_use/env.sh 9.2.0 2.13.0`。

```bash
python -m pip install --no-deps --no-build-isolation -e .
python -c 'import hyper_parallel, torch, torch_npu; print(hyper_parallel.__file__, torch.__version__, torch_npu.__version__)'
npu-smi info -m
npu-smi info
```

确认导入位置指向当前仓库。脚本按 `npu-smi info -m` 的逻辑芯片映射检查占用，支持 `ASCEND_RT_VISIBLE_DEVICES` 指定的顺序。
需要能够读取设备健康状态和当前进程列表。容器内外的进程号或设备号映射不一致时先核对映射，避免把其他作业计入结果。

## 单卡复跑

选择一张空闲逻辑卡。使用固定种子的随机 Q/K/V 和 [240 行文档结束位置](boundaries.json)，无需训练数据、权重或峰值参数。

```bash
Q3_PROBE_DEVICE=0 bash examples/qwen3_mfu/run.sh probe
Q3_PROBE_DEVICE=0 bash examples/qwen3_mfu/run.sh packed
```

- `probe` 检查跨文档隔离、缓存失效、回退和逐位等价。使用第 1 行掩码预热 4 对，再交替测 20 对，每组含 28 次注意力前反向。结果写入 `attention.json`。
- `packed` 使用第 1 行的累积长度，对照 TND 变长注意力，在 `check_packed.json` 中记录输出、dQ、dK、dV 的误差和耗时。该路径仅用于探索。

## 八卡复跑

新机器需有原 WikiText-103 离线索引的 `.bin` 和 `.idx` 文件。将前缀改为实际绝对路径，末尾不要加扩展名。
脚本会核对[两个数据文件和模型配置的 SHA-256](inputs.json)、240 行的文档边界及[每步有效计算量](prior.json)。
模型使用 [Qwen3-0.6B 原始配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json)的[本地副本](model/config.json)随机初始化。

```bash
export WIKITEXT_PREFIX=/path/to/wikitext103_tnd/bin/wikitext103_train_text_document
bash examples/qwen3_mfu/run.sh prepare
bash examples/qwen3_mfu/run.sh dryrun
```

`prepare` 只生成配方及输入校验文件。`dryrun` 可选，使用 FakeTensor 模拟 rank 0 的两次更新，主机侧通信组映射处理仅在该模拟进程生效。

正式运行需连续独占同型号的 8 个逻辑芯片。确认环境中的 `CANN_VERSION` 为 `9.2.0`。
**峰值按新设备单个逻辑芯片的稠密 BF16 TFLOP/s 填写**，不要填整机总值、稀疏峰值或另一型号的参数。
若一块物理卡对应多个逻辑芯片，请先核实芯片口径。

```bash
read -r -p '单个逻辑芯片的稠密 BF16 TFLOP/s 数值 ' PEAK_TFLOPS
export PEAK_TFLOPS
bash examples/qwen3_mfu/run.sh replay
```

`replay` 会自行准备数据，调用[原配方入口](../../hyper_parallel/models/qwen3/recipe/run.sh)的 `--distributed --mfu-experiment` 模式。
普通训练命令保持原样。控制器先跑基线，依据本机 profile 选择[掩码复用](tools/variants/reuse_mask.py)，候选被保留后才做独立确认。
每轮都包含无 profiler 计时、独立采样及断点续训。两小时预算包含准备和等待，基线后最多 6 次试验，当前脚本只规划一个候选及一次确认。
资源冲突、验收失败或未发现相关热点时停止，不自动改并行配置或放宽精度条件。

每次命令打印独立目录 `output/qwen3_mfu/<模式>.<随机后缀>/`。控制器初始化后查看 `series/REPORT.md`、
`series/controller.json` 和 `series/trials/*/result.json`。是否达到目标以 `target_confirmed` 为准。
新一轮的 RSI 结论需按 [mfu-riser 验收规则](../../.agent/skills/mfu-riser/references/acceptance.md)独立复核。
输出目录含本机路径、进程和检查点等信息，应留在本机。
