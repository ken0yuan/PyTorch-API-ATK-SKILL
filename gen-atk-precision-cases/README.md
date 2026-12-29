# ATK 环境准备

入口见[独立包说明](../README.md)。本地生成端需要 Python、目标版本 PyTorch 和 ATK。GPU 端需要匹配版本的 CUDA PyTorch、ATK 和精度扩展。同一台 Linux 主机可共用环境。

## 前置准备

以下是 Linux x86_64 的环境准备命令，供用例生成环境和 runner 部署时参考。先安装 ATK 26.9.8。

```bash
python -m pip install 'numpy==1.26.4' 'pydantic==2.13.4' 'git+https://gitcode.com/Ascend/ATK.git@57b2c741a78cf6ce34eab43b88739118cdac4871'
```

GPU 环境再下载 [双标杆精度扩展 atk-private-precision 0.1.0](https://gitcode.com/AscendTest/ATK/releases/download/v26.9.24-%E5%86%85%E9%83%A8%E7%B2%BE%E5%BA%A6%E6%A0%87%E5%87%86%E5%8C%85/atk_private_precision-0.1.0-cp39-abi3-linux_x86_64.whl#sha256=2ad200cd871146eb8316deb1997a317e2bfd009f1e7f3b868d1f30d81a483916)，在下载目录执行以下命令。

```bash
python -m pip install ./atk_private_precision-0.1.0-cp39-abi3-linux_x86_64.whl
python -m pip check
python -c 'import torch; assert torch.cuda.is_available(), "GPU 不可用"'
python -c 'from atk.tasks.post_process import get_accuracy_provider; assert get_accuracy_provider("cv_fused_double_benchmark") == "private", "双标杆比较器未加载"'
```

扩展依赖 `atk`、`torch`、`numpy`、`pandas`、`openpyxl`、`matplotlib`、`filelock`、`packaging` 和 `pydantic`。pip 会自动补齐缺少的依赖，安装时不要加 `--no-deps`。
