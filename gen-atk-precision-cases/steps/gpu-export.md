# GPU 执行与离线包取回

只执行[主流程](../../SKILL.md)已审通过的 JSON。GPU 执行端可使用本机 Linux 或 SSH 主机，环境和设备由 `inputs/gpu.json` 指定。调用 [run.py](../../run.py)，由它将 [ATK 执行脚本](../scripts/run_gpu_atk.sh)、三份节点配置和本版 JSON 放入独立工作目录。

## 确定性选例

每份 JSON 只包含一个 API，使用原生 `function` 或 `method`，每条 `standard.acc` 均为 `cv_fused_double_benchmark`。ID 唯一，统一按 ID 造数或逐条填写 `default_seed`。

**确定性选例**　提交前由 AI 从本版 JSON 的精度用例中选取，排除内存 ID。

1. 按正向、反向和 dtype 分组，每组 6 条。正向看参与计算的输入类型，反向看实际求导的输入类型。无张量输入时按请求的输出 dtype 分组。混合类型可覆盖多个组，不足 6 条时全选并注明缺口。
2. 优先非空、单一 dtype 输入。先覆盖不同计算分支和参数行为，再兼顾维数和大小。相同 shape 可测不同行为，不按 ID 顺序取前 6 条。
3. 合并各组并按 ID 去重，用英文逗号连接，赋给 `DC_IDS`。不改 JSON，不另交文件。

主会话将同一批 ID 以整数数组写入检视记录的 `dc_ids`。执行器负责转换成环境变量 `DC_IDS`。[并行脚本](../scripts/parallel_atk.py)对三项任务分别按原 ID 分片。每个进程只看见一张物理卡，节点 YAML 仍使用逻辑卡 0。

## 执行

从包根目录执行。默认使用允许范围内的全部空闲 GPU。`devices` 可选，用于限定允许的卡号。单次指定可追加 `--device 0`，也可重复此参数指定多张卡。

```bash
python run.py run runs/torch.add/attempts/01/torch_add.json
```

预检通过后自动创建 `runs/<API>/gpu/<任务号>/job.json`。远端运行位置为 `<workdir>/<任务号>/`。脚本同步等待，取回 `*-complete.tar.gz` 或 `*-incomplete.tar.gz`，校验 SHA256、归档内的原始用例、任务状态和成功包中的确定性 ID。失败包同样保留。没有可取的归档时查原任务目录和终端输出。

## 结果核对

每张卡的 ID、日志和原始报告保存在 `logs/<任务>/<卡号>/`，按 ID 合并后仍只生成一个离线包。查看 `status.tsv` 和 `offline/<任务>/report/`。核对每个任务的 ID 集合、条数和原始结果。每条需成功，缺失、重复、多余或失败均须记录。运行脚本执行三个任务并检查输出，AI 继续核对真实执行证据。

| 任务 | 选取的用例 | 核对内容 |
|---|---|---|
| `accuracy` | 除内存用例外的全部 ID | 正向输出或反向梯度及对应元数据 |
| `accuracy_dc` | 核对 `offline/accuracy_dc/ids.txt` 与提交的 `dc_ids` 一致，使用同一组 ID | 同一输入执行 10 轮的确定性判定 |
| `memory_device` | 全部内存 ID | 每个 ID 的驱动总内存、框架预留内存、最大激活内存均有有效数值 |

无内存记录时 `memory_device` 记为 `SKIPPED`，注明原因。精度对照须保留 `offline/output/gpu_0/<文件名去掉扩展名>/<ID>/` 中的 `output_info.json` 及全部 `output_*.pt` 或 `output_grad_*.pt`。上游梯度和输入梯度全部原样保留。

`memory_device` 为 `OK` 表示已采集前向内存数据。GPU 与 NPU 均不执行内存反向。

可在归档目录查看文件清单或读取指定成员，不必重复落盘所有张量。

```bash
tar -tzf "$ARCHIVE"
tar -xOzf "$ARCHIVE" status.tsv
tar -xOzf "$ARCHIVE" logs/memory_device.log
```

按方向和输入、输出 dtype 汇总成功、失败、明确不支持与未完成的 ID。失败按[测试失败处理](../references/failure-handling.md)记录。完整归档是本次流程的终点，保留 `cases/`、`config/`、`logs/`、`offline/` 和 `status.tsv`。
