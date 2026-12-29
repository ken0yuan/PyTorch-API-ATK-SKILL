# 自写 ATK 生成器，只补参数之间的约束

## 什么时候值得写 Python？

以 `torch.mm(input, mat2)` 为例。左矩阵是 `[M,K]`，右矩阵是 `[K,N]`。如果 K 固定为 4，在 YAML 里把两处都填成 4，直接用 `generate: default` 即可。

如果 K 要覆盖 3、7、16，两处都填 `[3,7,16]` 仍可能抽到 `[4,7] × [3,5]`。这时让 ATK 抽一次 K，再用一行 Python 把它填到右矩阵。**判断依据是一个参数是否需要读另一个参数的实际取值。**

| 需要做什么 | 优先用什么 |
|---|---|
| 参数可以独立抽样，或只需固定少量组合 | 原生 YAML 和内置生成器 |
| 需要根据已抽出的参数计算形状、范围或具体值 | 继承 `CaseGenerator`，改写 `after_case_config` |
| 必须逐项枚举指定组合、保留历史 ID 或精确补齐漏项，抽样难以保证 | 在生成阶段用独立脚本构造或补充原生 `CaseConfig` 记录 |

## 怎么写？

在 YAML 中列出每个参数，把需要联动的字段先填成合法占位值。ATK 抽完一条用例后会调用 `after_case_config(self, case)`。读取决定其他参数的值，修改相关字段，最后 `return case`。ATK 负责生成 ID 和写出 JSON。

### 例 1　torch.mm 的两个矩阵共用 K

[mm.yaml](../assets/generators/mm.yaml) 中的 `generate: mm_inner` 对应下面的注册名。`case.inputs` 与 YAML 中的 `inputs` 顺序一致。右矩阵的行数先填 1 占位，只修改这一维，保留抽到的列数。

```python
from atk.case_generator.generator.base_generator import CaseGenerator
from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY


@GENERATOR_REGISTRY.register("mm_inner")
class MmGenerator(CaseGenerator):
    def after_case_config(self, case):
        left, right = case.inputs
        right.shape[0] = left.shape[1]
        return case
```

例如左矩阵抽到 `[4,7]`，右矩阵抽到 `[1,5]`，最终写入 JSON 的是 `[4,7] × [7,5]`。

### 例 2　MultiMarginLoss 的标签跟随输入变化

固定 `[3,5]` 时可以直接用[原生 YAML](../assets/margin.yaml)。若每条的 `[N,C]` 都可能变化，还要求命中首尾类别，就用 [margin_batch.yaml](../assets/generators/margin_batch.yaml) 中的 `generate: margin_labels`。构造参数 `p` 在 `case.method_inputs` 中，不参与这次修改。

```python
@GENERATOR_REGISTRY.register("margin_labels")
class MarginGenerator(CaseGenerator):
    def after_case_config(self, case):
        scores, target = case.inputs
        n, c = scores.shape
        target.shape = [n]
        target.dtype = "int64_fixed"
        target.range_values = [0, c - 1] + [i % c for i in range(2, n)]
        return case
```

例如输入 `[3,7]` 对应标签 `[0,6,2]`。这里用 `int64_fixed` 写入三个确定的值。若只写 `int64` 和范围 `[0,6]`，抽样可能漏掉 6。本例保证 N、C 至少为 2。单样本要分两条测首类和尾类。

## 怎样生成和检查 JSON？

两个类都在 [constraints.py](../assets/generators/constraints.py) 中。从 Skill 根目录运行以下命令，任选一个示例即可。模板按默认的 `gpu_compare=true` 编写，其他配置沿用 [Step 2](../steps/step2-generate.md)。

```bash
WORK=$(mktemp -d)
cp assets/generators/{constraints.py,mm.yaml,margin_batch.yaml} "$WORK/"
cd "$WORK"

python -m atk case -f mm.yaml -p constraints.py -s 1234
python -m atk case -f margin_batch.yaml -p constraints.py -s 1234
```

| 打开生成的文件 | 逐条核对 |
|---|---|
| `result/mm/json/all_mm.json` | 左矩阵列数等于右矩阵行数 |
| `result/margin_batch/json/all_margin_batch.json` | 标签长度为 N，前两个值是 0、C−1，其余值都在合法范围内 |

本地 ATK 26.9.8 运行这两个示例时，各抽出 6 条，按实际输入组合去重后各有 5 条。回到 [Step 2](../steps/step2-generate.md) 对照场景表补缺。**只有生成时需要 `-p`，执行时每个 API 只用一份原生 JSON。**

## 例 3　按 HuberLoss 的公式构造边界输入

令 `r = input - target`。当 `|r| < delta` 时损失为 `r²/2`，其余位置为 `delta × (|r| - delta/2)`。把输入范围写成 `[-2,2]` 不保证抽到分界点。这里固定 `target=0`，对每个正的 `delta` 直接构造所需的差值。

[huber_boundary.yaml](../assets/generators/huber_boundary.yaml) 用 `reduction='none'` 保留逐元素结果。[HuberBoundary](../assets/generators/constraints.py) 在 FP32 下用 `nextafter` 找到阈值左右紧邻的可表示数 `lo`、`hi`，实际写入以下 7 个点。

```text
input  = [-hi, -delta, -lo, 0, lo, delta, hi]
target = [  0,      0,   0, 0,  0,     0,  0]
```

在 Skill 根目录执行，输出在新工作目录的 `result/huber_boundary/json/all_huber_boundary.json`。

```bash
WORK=$(mktemp -d)
cp assets/generators/{constraints.py,huber_boundary.yaml} "$WORK/"
cd "$WORK"
python -m atk case -f huber_boundary.yaml -p constraints.py -s 1234
```

本例 `delta=1`，正侧三个值约为 0.99999994、1、1.00000012。两个公式在阈值处的值和一阶导数相同，另补 `±delta/2`、`±2×delta` 检查两段内部。更换 dtype 时要在目标类型下重新取邻点。该示例只构造一条正向边界用例，反向设计见[Step 1 的反向算例](../steps/step1-cases.md#反向复用正向输入)。
