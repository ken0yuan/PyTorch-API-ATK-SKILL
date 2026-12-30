# ATK 环境准备

## 前置准备

用例生成、GPU 导出和 NPU 验收统一使用 [AscendTest/ATK 26.12.25](https://gitcode.com/AscendTest/ATK/releases/tag/v26.12.25)。发行包内置单标杆和双标杆，无需另装精度插件。

先激活目标 PyTorch 环境。以下命令适用于 Linux、CPython 3.11，按主机架构二选一。其他 Python 版本从发行页选择匹配的 wheel 和 SHA-256。

### x86_64

```bash
python -m pip install 'numpy==1.26.4' 'pydantic==2.9.0' \
  'https://gitcode.com/AscendTest/ATK/releases/download/v26.12.25/atk-26.12.25-cp311-cp311-linux_x86_64.whl#sha256=546c7c5fcdaaac7e8598fe0618454c76f5eef60e2476ce6ff4ee8acd407ee27a'
```

### aarch64

```bash
python -m pip install 'numpy==1.26.4' 'pydantic==2.9.0' \
  'https://gitcode.com/AscendTest/ATK/releases/download/v26.12.25/atk-26.12.25-cp311-cp311-linux_aarch64.whl#sha256=a167a84f3e34a1a2a06f4b4de3f6e887453ec90b5b41b35ae93e775d1361028e'
```

## 验证安装

在每个执行环境中分别验证。GPU 的 CUDA 检查由[独立包](../README.md)的 `python run.py check` 执行。

```bash
python -m pip check
python -c 'from importlib.metadata import version; from atk.tasks.task_plugins_register import AccuracyFactory, init_task_registry; init_task_registry(); assert (version("atk"), version("pydantic")) == ("26.12.25", "2.9.0") and all(AccuracyFactory.get_accuracy(k).__module__.startswith("atk.") for k in ("cv_fused_double_benchmark", "single_bm"))'
```
