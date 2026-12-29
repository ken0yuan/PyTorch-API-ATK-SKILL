# Step 0 示例　分析 `torch.nn.MultiMarginLoss`

目标为 PyTorch 2.15.0 的公开 Module 调用。正确类得分应比每个竞争类至少高出 `margin`，达不到要求的部分计入损失。先确定批量大小 N 和类别数 C 怎样约束其他输入，再找出损失和梯度切换分支的临界点。

## 1. 公开调用与参数表

```python
loss = torch.nn.MultiMarginLoss(
    p=1, margin=1.0, weight=None, size_average=None, reduce=None, reduction="mean"
)
output = loss(input, target)
```

构造参数都可省略，前向签名为 `forward(self, input: Tensor, target: Tensor) -> Tensor`，两个输入必传。两组参数都可以按位置或关键字传入。`torch.nn.modules.loss.MultiMarginLoss` 是同一类的别名。这里只分析 Module，构造参数写入 ATK 的 `method_inputs`，调用参数写入 `inputs`。

| 阶段 | 参数与默认值 | 类型及范围 | 与其他参数的关系 |
|---|---|---|---|
| 构造 | `p=1` | int，1 或 2 | 只对正间隔项取一次或二次幂，反向公式随之改变 |
| 构造 | `margin=1.0` | float，允许负值、零和正值 | 和正确类、竞争类的得分共同决定分支。不要只取正数 |
| 构造 | `weight=None` | 可空，一维浮点 Tensor `[C]` | 按正确类别取 `weight[target]`。与输入同设备、同 dtype。省略或传 `None` 等效于全 1 |
| 构造 | `size_average=None` | 可空，旧版 bool 参数 | 归约开启时，`True` 取均值，`False` 求和 |
| 构造 | `reduce=None` | 可空，旧版 bool 参数 | `False` 保留逐样本损失，忽略 `size_average` |
| 构造 | `reduction="mean"` | str，`none`、`sum`、`mean` | 控制输出形状、上游梯度形状和缩放系数 |
| 前向 | `input` 必传 | 浮点 Tensor，通常为 `[C]` 或 `[N,C]` | 最后一维为类别数 C，每一行是一组得分，无需先做 softmax |
| 前向 | `target` 必传 | INT64 Tensor，标量或 `[N]` | 每个样本恰好一个类别索引，取值为 0 到 C−1，与输入同设备 |

**旧参数优先级**　两项都为 `None` 时使用 `reduction`。任一项非 `None` 时会发出弃用警告，另一项的 `None` 按 `True` 处理，并覆盖 `reduction`。例如 `size_average=False, reduction="mean"` 实际求和，`reduce=False, reduction="sum"` 实际不归约。兼容别名 `elementwise_mean` 会警告并按 `mean` 处理。在不传旧参数时，`reduction=None` 会报错。

## 2. 先按形状配对，再选 dtype 和布局

以下结论按 2.15 的实现和 CPU 实测整理。`[]` 代表零维标量，`[0]` 代表长度为零的向量。

| `input` | `target` | `reduction="none"` 的输出 | 需要区分的情况 |
|---|---|---|---|
| `[C]` | `[]` 或 `[1]` | 分别为 `[]` 或 `[1]` | 向量输入也能配长度为 1 的标签 |
| `[1,C]` | `[]` 或 `[1]` | 分别为 `[]` 或 `[1]` | 只有一个样本时，检查输出是否保留标签维数 |
| `[N,C]`，N > 1 | `[N]` | `[N]` | 不广播标量标签，也不接受 `[N,1]` |
| `[0,C]`，C > 0 | `[0]` | `[0]` | 空批次合法，梯度为 `[0,C]`。归约路径提前返回，只检查标量形状，不固定其数值 |
| `[]` | `[]` 或 `[1]` | 分别为 `[]` 或 `[1]` | 2.15 实现兼容的单样本单类别输入，标签只能取 0 |

非空输入要求 C ≥ 1。`sum` 和 `mean` 返回标量。C=1 时没有竞争类，有限输入的损失和梯度均为零。Module 返回一个 Tensor，不修改输入，不返回索引，无原地变体和 `out=` 参数。

| 维度 | 分析结论与应测范围 |
|---|---|
| dtype | 常规非空、未启用 autocast 时，CUDA 前反向覆盖 FP16、BF16、FP32、FP64，输出与输入同 dtype。CPU 原生内核支持 FP32、FP64。整数、布尔、复数均不在得分的分派范围内。做低精度对照时先按待测 dtype 量化，再将相同的得分和权重升精度计算 CPU Golden，标签保持 INT64 |
| 布局 | 稠密连续输入和非连续视图都要测。转置 `[C,N]` 得到 `[N,C]`，标签、权重可用步长为 2 的切片。与相同数值的连续副本比较损失和输入梯度 |
| 设备 | 正常调用将输入、标签、权重放在同一设备。另测同次调用中仅标签或权重异设备的行为，记录目标后端的实际检查结果。FP64 或 BF16 受硬件限制时保留缺口。CUDA autocast 将此算子列为 FP32 运算，应与直接低精度调用分开验证 |
| 尺寸 | 常规批量外，区分 N=0、1、多样本，C=1、2、常用值及 127、128、129。2.15 CUDA 内核每块 128 个线程，后三个值可检查跨步处理的边界 |

## 3. 从公式找到正反向边界

对一个样本，正确类为 `y`，类别得分为 `x`。令 `w = weight[y]`，无权重时取 1。只遍历 `i ≠ y` 的竞争类。

```text
zᵢ = margin − x[y] + x[i]
L  = w × Σ max(0, zᵢ)ᵖ / C
```

分母是全部类别数 C。批量求和得到 `sum`，再除以样本数 N 得到 `mean`，即使有权重也不除以权重之和。

**可手算的样本**　取 `input=[2,1,3,0]`、`target=0`、`margin=1`、`weight=[2,5,7,1]`。三个竞争类的间隔依次为 0、2、−1，只有索引 2 贡献损失。上游梯度取 1 时，CPU 实测如下。

| p | 损失 | `input.grad` | 能发现的问题 |
|---|---|---|---|
| 1 | 1 | `[-0.5,0,0.5,0]` | 错用竞争类权重、分母取 C−1、零间隔误激活 |
| 2 | 2 | `[-2,0,2,0]` | 漏掉平方或反向遗漏 `2zᵢ` |

**反向规则**　只对浮点 `input` 求一阶梯度，梯度形状与输入一致。`target` 是整数索引，`weight` 是不参与求导的 buffer。给权重设置 `requires_grad=True` 会报错。上游测试跳过二阶梯度。

- `none` 的上游梯度与输出同形，取每个样本对应的 `g`。`sum`、`mean` 共用一个标量 `g`。令 `D=C`，仅在 `mean` 时改为 `N×C`。
- 当 `zᵢ ≤ 0`，该竞争类梯度为 0，包含恰好等于零的点。当 `zᵢ > 0`，`p=1` 的梯度为 `g×w/D`，`p=2` 再乘 `2zᵢ`。正确类梯度为其余类别梯度之和的相反数。
- 在上述样本后追加 `[2,2,2,2]`，第二个标签取 3。固定 `p=1`，三种归约的输出分别为 `[1,0.75]`、`1.75`、`0.875`。对 `none` 传入 `[-2,3]`，两行梯度应为 `[1,0,-1,0]` 和 `[0.75,0.75,0.75,-2.25]`。这样能发现错误复用首个上游梯度的问题。

### 数值边界如何取值

| 要触发的行为 | 输入设计 | 核对重点 |
|---|---|---|
| 分支切换 | 固定 `x[y]=1, margin=1`，竞争类取 `−δ, 0, +δ`，先用 0.25，再用目标 dtype 的最小正规正数 | 正负两侧和零点分别验证。极小正数平方可能下溢，单看损失为 0 无法判断梯度分支 |
| 权重索引 | 同一批标签含 0 和 C−1。依次省略权重、传 `None`、全 1、非均匀、目标类权重为 0 或负值 | 有限普通输入下，零权重使对应行损失和梯度为零，负权重反转符号 |
| 低精度舍入 | BF16 得分 `[-0.251953125,-1]`，标签 0，`margin=0.75, p=1, weight=[2,1]` | 升至 FP32 后间隔为 0.001953125，逐步用 BF16 舍入得到 0。记录间隔及梯度，避免把分支差异误当普通浮点误差 |
| 大值及非有限值 | 对 `p=2` 取平方刚好在目标 dtype 表示范围两侧的正间隔。另将 NaN、±Inf 分别放在正确类和竞争类 | 将中间溢出、非有限输出位置和梯度分开记录。这些场景单列，不能套用有限值误差判定 |

## 4. 区分构造失败、调用失败和设备限制

每条负例只改变一个条件。其余参数保持合法，避免在造数或构造阶段提前失败。

| 发生位置 | 非法输入 | PyTorch 2.15 的预期行为 |
|---|---|---|
| 构造 | `p=3` 或 `p=None` | `ValueError`，含 `only p == 1 and p == 2` |
| 构造 | 标量或二维权重 | `ValueError`，含 `None or 1D tensor` |
| 前向 | 不传旧参数，`reduction="bad"` 或 `None` | `ValueError`，含 `not a valid value for reduction` |
| 前向 | `margin=None` | `TypeError`，含 `must be Number` |
| 前向 | 输入 `[0]`、`[N,0]` 或三维 | `RuntimeError`，含 `Expected non-empty vector or matrix` |
| 前向 | 输入 `[5,10]` 配标签 `[3]` 或 `[5,1]` | `RuntimeError`，含 `Expected target size [5]` |
| 前向 | 标签为 INT32 或浮点，权重类型与输入不一致 | 分别检查 `RuntimeError` 和 `expected scalar type` |
| 前向 | 权重为一维但长度与 C 不等，或权重要求梯度 | 分别触发 `RuntimeError`，含 `inconsistent weight size` 或 `not differentiable` |
| 前向 | 标签为 −1 或 C | CPU 报 `RuntimeError: target out of range`。CUDA 可能触发设备断言，单独进程验证，不混入正常导出批次 |

## 5. 已有证据与交给 Step 1 的缺口

| 核对来源 | 已知覆盖 | 仍要补什么 |
|---|---|---|
| PyTorch 2.15 的 `torch/testing/_internal/common_modules.py` 和同目录的 `common_methods_invocations.py` | Module 用 `[5,10]` 覆盖默认值、三种归约、`p=2`、`margin=0.5`、权重和标签长度错误。函数 OpInfo 另列标量、单样本、负间隔和负权重 | 将函数层边界带回 Module 验证。对照省略、显式默认值及旧参数冲突时的行为 |
| `common_nn.py` 和 `test/test_nn.py` | 有参考公式、空批次和 128 类反向测试。六组无归约测试在 C=10 时用 `floor(rand×8)` 生成标签 | 这六组无法命中末类 9。显式固定首尾标签，补 127、129 类及非连续视图 |
| PTA 快照 `a522b046` | `transfer_to_npu.py` 未见此类专用替换。`test/test_nn.py` 包含空批次用例，其 NPU FP32/FP64 项列在 `test/unsupported_test_cases/.pytorch-disabled-tests.json` | 禁用项不能计通过。跟踪实际前反向算子路径，空批次及 FP64 在目标设备复核 |
| 历史 op-plugin 联合构建（`torch_npu 2.15.0+git74e7bbe`） | `MultiMarginLossKernelNpuOpApi.cpp` 用类别索引取值、判断正间隔并归约。`test/test_base_ops/test_multi_margin_loss.py` 在 A2、A5 各通过 4 项。历史插件双标杆各通过 42 条，来自 21 组配置、每组两个种子 | 底层 ATen 的 `out` 测试不算 Module 覆盖。保留早期 BF16 加权求和第 111 号回归，损失通过但 GPU 梯度仅 53/55 个元素通过。上文的两类得分是同机制的缩小示例，并非原始失败输入 |
| ATK 26.9.8 原生 JSON 历史回放 | 42 条前向损失与历史 GPU 输出逐项相等。合并前反向时 ATK 完成 84 次调用，当时的导出脚本在反向 ID 1000 读取元数据失败 | 原生执行生成的上游梯度与历史指定值不同。把反向导出完整性、指定上游梯度复现、梯度数值正确性分别核对 |

**交给 [Step 1](../steps/step1-cases.md)**　按 N、C 联动生成得分、标签和权重。优先交叉 `p × 有效归约 × 有无权重`，分别安排正、零、负间隔和全不激活、单类激活、多类激活。反向补零、负值和逐样本不同的上游梯度。随机范围无法保证命中边界时，使用固定值或生成器构造。无法指定上游梯度的执行路径需单列缺口。

**版本依据**　[PyTorch 2.15 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.MultiMarginLoss.html)及 `v2.15.0` 源码。调用链为 `torch/nn/modules/loss.py` → `torch/nn/functional.py` → `aten::multi_margin_loss`。旧参数见 `torch/nn/_reduction.py`，形状和分支见 `aten/src/ATen/native/` 下的 `LossMulti.h`、`LossMultiMargin.cpp`、`cuda/MultiMarginLoss.cu`。反向注册见 `tools/autograd/derivatives.yaml`，二阶梯度限制见 `common_modules.py` 的 `test_gradgrad` 跳过项。示例数值在 `2.15.0+cpu`（`d0f2af8b`）核对。设备数据来自历史记录，本次未重跑 GPU 或 NPU。
