# PyTorch-API-ATK-SKILL

用 ATK 生成 PyTorch API 用例，独立检视后采集 GPU 离线数据，在 NPU 上进行精度、确定性和内存验收。

**首次使用**　解压后用 Claude Code 等支持独立会话的工具打开整个目录，直接复制[第 3 节的提示词](#3-把下面的话交给主会话)，替换五项输入。主会话准备配置后再运行预检。请先确认两端可登录，并具备安装或使用目标环境的权限。

将整个目录放在本地，用支持独立会话和终端的 AI 编程助手打开。按 [SKILL.md](SKILL.md) 提供 PyTorch 版本、源码地址、API 名称、GPU 和 NPU 地址。主会话准备下列本地配置。两端自动探测空闲卡，单卡跑全量，多卡按用例 ID 均分。

## 1. 提供本地材料

| 文件 | 填写方式 |
|---|---|
| [inputs/apis.example.json](inputs/apis.example.json) | 复制为 `inputs/apis.json`。每批填写一个 `torch_version`，在 `apis` 中逐项填全名和资料。不同版本分批。 |
| [inputs/gpu.example.json](inputs/gpu.example.json) | 使用 SSH 时复制为 `inputs/gpu.json`，填写 SSH 别名、GPU 上 Python 的绝对路径、可写工作目录。如需限定卡号可加 `"devices": [0, 1]`。 |
| [inputs/gpu.local.example.json](inputs/gpu.local.example.json) | 本机 Linux CUDA 模式选用此模板作为 `inputs/gpu.json`。 |

API 的 `name` 必填，`signature` 指定调用范围，省略时覆盖公开重载。`description` 提供功能和约束，`materials` 可列本地 HTML、Markdown、源码及测试文件。`pytorch_source` 可填同版本 PyTorch 源码根目录。相对路径均从 `inputs/` 解析。缺少材料时由主会话从指定源码获取。一个 API 的多个重载放在同一项中。材料应只包含接口事实，避免把预设结论传给检视员。

## 2. 准备环境

- 控制端用 Python 3.10+，本地生成端安装目标版 PyTorch 和 ATK。命令见[环境准备](gen-atk-precision-cases/README.md)。
- GPU 端使用 Linux、Bash、tar、sha256sum、匹配的 CUDA PyTorch、ATK 26.9.8 和双标杆精度扩展。本机 CUDA 用 Linux 或在已启用 GPU 的 WSL 中运行。Windows 控制端可直接使用 SSH。
- GPU、NPU 分别需要 `nvidia-smi`、`npu-smi`。NPU 端需匹配的 CANN、torch_npu、ATK 和双标杆扩展。
- SSH 模式使用本机 OpenSSH 配置和密钥代理，端口、用户和跳板机写入 SSH 配置。预先核对主机指纹并测试 `ssh my-gpu hostname`。脚本要求已受信任的主机和非交互登录。不要在目录里存放密码、令牌或私钥。
- 准备足够的工作区和归档空间。远端保留原始结果，脚本不会自动清理。每次只传一份已审 JSON、执行脚本和三个 GPU 节点 YAML，API 资料、评审记录和生成器留在本地。

在包根目录预检。第一条只读本地 API 清单，第二条检查 GPU 访问及环境，均不提交用例。

```bash
python run.py list
python run.py check
```

## 3. 把下面的话交给主会话

> 使用本目录的 SKILL.md，验证 <PyTorch 版本> 的 <API 名称>，源码为 <源码地址>，GPU 为 <GPU 地址>，NPU 为 <NPU 地址>。逐 API 生成用例，独立检视，有缺口时由原生成会话补例、原检视会话复审。仅运行检视通过的版本，取回 GPU 离线包后完成 NPU 验收。汇总各阶段耗时、失败原因和本地结果路径。不要发布或修改外部仓库。

`run.py` 负责材料校验、生成派审文字、GPU 调用和结果下载。分析接口、生成 YAML 和 JSON、独立检视与裁决由 AI 按流程完成。没有可用的独立检视会话时保留已生成材料，标明阻塞。

## 4. 查找结果

| 位置 | 内容 |
|---|---|
| `runs/<API>/attempts/<轮次>/` | YAML、可选生成器、原生 JSON、检视记录 |
| `runs/<API>/gpu/<任务号>/` | `job.json` 和本地归档，包含 `cases/`、`config/`、`logs/`、`offline/` 及 `status.tsv` |
| `runs/<API>/npu/<任务号>/` | NPU 分卡报告、日志及各任务汇总 |
| `runs/<批次号>-summary.md` | 主会话汇总各 API 的检视结论、三项任务结果、未完成项及证据路径 |

中途断线后，先核对原任务目录。已有归档时用 `python run.py fetch "本地含 job.json 的任务目录"` 重新下载，不重复派发。SSH 执行是前台任务，断线不保证任务继续运行。

**打包时保留整个目录结构。** 只分发模板、说明、Skill、脚本和示例。实际填写的两个配置、用户材料、运行目录、缓存以及任何真实设备信息都应留在使用方本地。
