# 精度、确定性和内存共用一份 JSON

用例 JSON 描述每次调用的输入。执行节点 YAML 中的 `task` 决定跑什么。按 [GPU 执行说明](../steps/gpu-export.md) 通过本机 CUDA 或 SSH 执行同一份已审 JSON 的三项任务。

## 用例如何放在一起

以 `torch.add` 的二维 FP32 输入为例，展示 512 MiB 的 32 B 对齐和非对齐两条前向内存记录。下面是对齐组中一个张量的 YAML 片段，另一个改名为 `other`。

```yaml
- name: input
  type: tensor
  backward: false
  dtypes: {values: [fp32]}
  shapes:
    dim_numbers: {values: [2]}
    dim_values: [{values: [8192]}, {values: [8192]}]
  ranges: {valid: {values: [[-1, 1]]}}
```

每组单独生成时设 `dtype_numbers: 1`、`extra_numbers: 0`。内存用例在顶层和所有张量输入均设置 `backward: false`。合并时按[内存用例规则](../steps/step2-generate.md#4-核对覆盖并交付)分配 ID。

两个输入均为 `[8192,8192]` 时共 512 MiB，末轴占 32,768 字节。改为 `[8193,8191]` 时总量仅少 8 字节，末轴占 32,764 字节，满足非对齐场景。设备还要容纳输出和临时分配。

将下面的示例保存为 `torch_add.json`。ID 0、1 复用于精度和确定性，ID 900000、900001 分别对应两组内存用例。这里仅演示选例，不满足正式交付数量。JSON 不加注释或自定义任务字段。

```json
[
  {
    "name":"torch.add", "api":"pytorch", "api_type":"function", "id":0,
    "backward":false, "standard":{"acc":"cv_fused_double_benchmark"},
    "inputs":[
      {"name":"input","type":"tensor","dtype":"fp32","shape":[4,8],"range_values":[-1,1]},
      {"name":"other","type":"tensor","dtype":"fp32","shape":[4,8],"range_values":[-1,1]}
    ]
  },
  {
    "name":"torch.add", "api":"pytorch", "api_type":"function", "id":1,
    "backward":false, "standard":{"acc":"cv_fused_double_benchmark"},
    "inputs":[
      {"name":"input","type":"tensor","dtype":"fp32","shape":[4,8],"range_values":[-1,1]},
      {"name":"other","type":"tensor","dtype":"fp32","shape":[8],"range_values":[-1,1]}
    ]
  },
  {
    "name":"torch.add", "api":"pytorch", "api_type":"function", "id":900000,
    "backward":false, "standard":{"acc":"cv_fused_double_benchmark"},
    "inputs":[
      {"name":"input","type":"tensor","dtype":"fp32","backward":false,"shape":[8192,8192],"range_values":[-1,1]},
      {"name":"other","type":"tensor","dtype":"fp32","backward":false,"shape":[8192,8192],"range_values":[-1,1]}
    ]
  },
  {
    "name":"torch.add", "api":"pytorch", "api_type":"function", "id":900001,
    "backward":false, "standard":{"acc":"cv_fused_double_benchmark"},
    "inputs":[
      {"name":"input","type":"tensor","dtype":"fp32","backward":false,"shape":[8193,8191],"range_values":[-1,1]},
      {"name":"other","type":"tensor","dtype":"fp32","backward":false,"shape":[8193,8191],"range_values":[-1,1]}
    ]
  }
]
```

## GPU runner 如何选例

以下命令说明随包提供的 [GPU 脚本](../scripts/run_gpu_atk.sh) 如何使用 ATK 26.12.25 选例，调用端只提交 JSON。脚本将 `MEM` 设为逗号分隔的全部内存 ID，`-bl` 排除这些 ID，`-wl` 只跑这些 ID。若每条均指定了 `default_seed`，各命令都加 `--disable_id_seed`。

```bash
CASE=torch_add.json
MEM=900000,900001
DC_IDS=0,1  # AI 通过 dc_ids 传入，本例只有两条精度记录

# GPU 普通精度对照输出，仅跑非内存记录
printf 'nodes:\n  - {backend: gpu, devices: [0], task: [accuracy]}\n' > gpu_accuracy.yaml
python -m atk task -c "$CASE" -n gpu_accuracy.yaml --single_process --save_report_json \
  -bl "[$MEM]" --bm_device gpu --save_data output

# GPU 确定性，同一输入设置 10 轮
printf 'nodes:\n  - {backend: gpu, devices: [0], task: [accuracy_dc]}\n' > gpu_dc.yaml
python -m atk task -c "$CASE" -n gpu_dc.yaml --single_process --save_report_json \
  -wl "[$DC_IDS]" --dc_loop_nums 10

# GPU 内存采集，只跑内存用例
DEVICE=gpu
printf 'nodes:\n  - {backend: %s, devices: [0], task: [memory_device]}\n' "$DEVICE" > "${DEVICE}_mem.yaml"
python -m atk task -c "$CASE" -n "${DEVICE}_mem.yaml" --single_process --save_report_json -wl "[$MEM]"
```

- **精度**。第一条命令只取得 GPU 普通精度输出。本包在取回 GPU 结果后结束。
- **确定性**。正反向按每种 dtype 各选 6 条，混合记录按 ID 去重。两端使用 `offline/accuracy_dc/ids.txt` 中的同一组 ID。10 指确定性循环次数。ATK 还可安排基准执行，检测到不一致时可能提前结束。核对每个 ID 的执行结果。
- **内存**。单设备任务分别记录 `mem_info`、`memory_reserved`、`memory_allocated`。跨设备对比需按同一 API、ID 和输入配对，采集成功不代表对比已通过。
