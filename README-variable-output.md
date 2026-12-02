# 变长输出测评

在本仓库目录中使用原来的 `python aisbench_test.py` 命令，增加下列参数即可。

## 安装配套配置

先按主 README 配置 `config.py` 并安装 AISBench、transformers、torch 等原有依赖。
将本分支附带的配置复制到 `config.py` 中 `WORK_PATH` 指定的 AISBench 源码目录：

```bash
cp benchmark_configs/gsm8k_gen_0_shot_cot_str_perf_variable_output.py \
  /你的/benchmark/ais_bench/benchmark/configs/datasets/gsm8k/
```

该配置让 DatasetReader 读取每条数据的 `max_out_len`；只有封装脚本而没有这个配置，
变长输出测试无法正常运行。服务器私有配置、日志、生成数据和选题记录未包含在本次提交中。

## 变长输入与变长输出同时使用

```bash
python aisbench_test.py \
  --input_len 65536 --length_mean 65536 --length_std 32768 \
  --length_min 8192 --length_max 131072 \
  --output_len 1024 --output_length_min 256 --output_length_max 1024 \
  --data_num 128 --concurrency 64 --request_rate 0 \
  --dataset_type prefix_cache --repeat_rate 90% --prefix_test \
  --repeat 1 --dp 1 --seed 42 --npu_num 16
```

输入按原有截断高斯逻辑抽样；输出在包含端点的 256～1024 范围均匀抽样。
输入没有按长度排序。输出长度预算可由相同 seed 重现，但原有 prefix_cache
输入文本生成还依赖随机选题和 picked_ids.txt，不能仅凭相同 seed 断言两轮输入相同。
比较实验应保留实际数据文件，并核对 manifest 的 dataset_sha256。

## 均匀分布（包含上下界）

```bash
python aisbench_test.py \
  --input_len 131072 --output_len 1024 \
  --output_length_min 256 --output_length_max 1024 \
  --data_num 16 --concurrency 16 --request_rate 0 \
  --dataset_type prefix_cache --repeat_rate 100% --prefix_test \
  --repeat 1 --dp 1 --seed 42 --npu_num 16
```

## 高斯分布，可同时设置截断范围

把上面的两个输出范围参数替换成：

```bash
--output_length_mean 1024 --output_length_std 256 \
--output_length_min 256 --output_length_max 2048
```

采用与变长输入相同的采样函数：高斯结果四舍五入成整数，再截断到
上下界；std=0 表示固定为均值（仍应用截断）。不设范围时下界为1，
高斯没有显式上界。参数中的均值不是有限样本必然达到的实际均值。

已有 `--length_mean/std/min/max` 继续只控制输入，可以与输出参数组合。
输出长度使用独立的、由 `--seed` 派生的随机序列；不会因输入生成、
并发请求的发送顺序或重试而重新抽样。不加新参数时走原来的定长流程。
开启变长输出后，逐条抽样的值优先于 `--output_len`，后者不是截断上界。

## 实现与结果

- 为正式数据创建新的 JSONL 副本，逐行添加 `max_out_len`，不修改原始输入。
- AISBench 的 DatasetReader → GenInferencer → VLLMCustomAPIChat
  原生接口把该值传入每条HTTP请求的 `max_tokens`；不改AISBench核心。
- 前缀预热副本始终使用 `max_out_len=1`，与正式分布分开。
- 同目录生成 `*.output-lengths.json`，记录seed、分布、逐请求目标长度、
  实际抽样的min/max/mean、总目标token和数据hash，便于两种服务复用。
- 现有CSV中的输出长度列来自AISBench实际输出统计，不代表所有请求
  输出长度都相同。逐请求实际输出以 `gsm8k_details.jsonl` 为准。
- `max_tokens`是请求的输出上限。现有性能配置使用 `ignore_eos=True`；
  若服务出错、取消、遇到其他停止条件或超出上下文限制，实际输出仍可能
  少于目标。必须使用实际返回token统计性能。
- 变长输出仅面向性能模式，不用于 `--test_accuracy`。

变更文件：封装目录中的 `aisbench_test.py`、`output_lengths.py`，以及
benchmark配置目录下新增的
`gsm8k_gen_0_shot_cot_str_perf_variable_output.py`。

验证覆盖：均匀/高斯与截断、seed重现、源数据不变、非法参数、预热1token、
定长主流程兼容，以及实际AISBench reader/inferencer/流式和非流式请求体。
测试不向正在运行的模型发送请求，不启动或停止NPU服务。
