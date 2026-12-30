# 示例　怎样发现 torch.max 漏了两组输入

我们要测 `torch.max(x, dim, keepdim)`。当 `x` 是一维、二维或三维张量时，是否都测过沿第一维和最后一维取最大值？

## 第一步　写出要测的 6 种搭配

`dim=0` 表示第一维，`dim=-1` 表示最后一维。一维张量的首尾是同一个轴，这里保留两种传参写法。

| 输入维数 | `dim=0` | `dim=-1` |
|---|---|---|
| 一维 | 要测 | 要测 |
| 二维 | 要测 | 要测 |
| 三维 | 要测 | 要测 |

## 第二步　把候选值写进 YAML

打开 [op_max.yaml](../assets/op_max.yaml)，看下面三处。

| 字段 | 值 | 含义 |
|---|---|---|
| `input.shapes.dim_numbers.values` | `[1,2,3]` | 从一维、二维和三维中选 |
| `dim.ranges.valid.values` | `[-1,0]` | 从最后一维和第一维中选 |
| `dtype_numbers` | `2` | 每种 dtype 生成 2 条，3 种 dtype 一共 6 条 |

这三个字段决定了候选范围和抽样数量。ATK 每次抽到了哪些搭配，还要打开 JSON 看。

要从头生成，可按[模板生成步骤](#从模板生成第一批用例)操作。下面直接用[随包保存的 6 条 ATK 记录](../assets/max_double.json)，无需安装 ATK。

## 第三步　把实际生成的 ID 填回表中

| 输入维数 | `dim=0` | `dim=-1` |
|---|---|---|
| 一维 | ID 2 | ID 1 |
| 二维 | ID 0、3 | **漏测** |
| 三维 | **漏测** | ID 4、5 |

6 条记录中有两种搭配各出现了两次，所以只覆盖了 4 种搭配。ID 0 和 3 的 dtype、形状不同，在其他检查中仍有价值。

## 第四步　补齐缺少的两种搭配

[补齐后的示例](../assets/max_supplemented.json)保留 ID 0～5，定向补入两条。

| ID | 输入 | 预期值和索引的形状 |
|---|---|---|
| 6 | `[4,8]`，`dim=-1`，`keepdim=False` | 均为 `[4]` |
| 7 | `[2,4,8]`，`dim=0`，`keepdim=True` | 均为 `[1,4,8]` |

## 第五步　回到 API 签名再看一遍

现在计划的 6 种搭配都出现了。继续对照[输入覆盖表](../steps/step1-cases.md)，能看到这些遗漏。

| 还要问什么 | 看实际记录得到的结论 | 下一步 |
|---|---|---|
| 默认参数测了吗 | 8 条都显式传了 `keepdim` | 与 ID 6 配对，保持同一输入，另一条省略 `keepdim` |
| 每个 rank 的合法轴都覆盖了吗 | 三维只用了 0 和 −1 | 补上 1、2、−2、−3，并另列越界轴 |
| 特殊形状和布局呢 | 没有标量、单元素、空轴或明确的非连续场景 | 区分归约轴为空与其他轴为空，按契约划分正例和负例 |
| dtype 全了吗 | 只出现 FP16、BF16、FP32 | 与目标版本支持清单逐项比对 |
| 索引错了能发现吗 | 输入取值范围不能保证出现重复最大值 | 设法定向构造重复最大值并核对首次出现的索引。无法表达时列缺口 |

这是按维规约的局部示例。若目标是整个 `torch.max`，全局规约、逐元素重载和适用的 `out=` 也要各自选例。

## 从模板生成第一批用例

下面是独立练习，使用 ATK 26.12.25 和默认的 GPU 对照配置。从 Skill 根目录开始，在同一个 Bash 终端运行。

```bash
SKILL_DIR="$PWD"
WORK=$(mktemp -d)
cp "$SKILL_DIR/assets/op_max.yaml" "$WORK/"
cd "$WORK"
pwd
```

打开 `op_max.yaml`，对照前文的候选范围填写参数。`dim_numbers` 选维数，`dim_values` 选轴长。若要固定为 `[3,5]`，维数填 `[2]`，两轴分别写 `{values: [3]}` 和 `{values: [5]}`。本次练习沿用模板原值。

```bash
python -m atk case -f op_max.yaml -s 1234
cp result/op_max/json/all_op_max.json torch_max.json
```

打开 `torch_max.json`，共 6 条记录。第 0 条的输入是 FP32、`[2,2]`，参数为 `dim=0`、`keepdim=False`。

## 自写生成器补充负轴场景

先完成[第一批用例](#从模板生成第一批用例)，继续在同一个工作目录操作。

假设要测每种维数下最小的合法负轴，并省略 `keepdim`。一维用 −1，二维用 −2，三维用 −3。若让轴从三个值中独立抽样，一维输入可能抽到非法的 −3。

**写 YAML**　下面的命令复制模板并把 `generate` 换成新注册名。保留模板的三个输入及顺序，让 ATK 先构造完整记录。新文件的测试目的改成“验证省略 keepdim 时按最小合法负轴规约”，生成后同步更新头部覆盖表和缺口。

```bash
sed 's/^generate: default/generate: max_first_axis/' op_max.yaml > max_first_axis.yaml
```

**写生成器**　将以下代码保存到工作目录的 `max_first_axis.py`。注册名必须与 YAML 的 `generate` 一致。

```python
from atk.case_generator.generator.base_generator import CaseGenerator
from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY


@GENERATOR_REGISTRY.register("max_first_axis")
class MaxFirstAxis(CaseGenerator):
    def after_case_config(self, case):
        x, dim, keepdim = case.inputs
        dim.range_values = -len(x.shape)
        case.inputs = [x, dim]
        return case
```

每抽出一条记录，ATK 调用一次 `after_case_config`。先按 YAML 顺序取出参数，再根据实际形状计算轴，最后只保留 `input` 和 `dim`。返回修改后的记录，ATK 负责分配 ID 和写出 JSON。换成其他约束时，改注册名、参数解包和联动规则即可。

**生成并查看结果**

```bash
python -m atk case -f max_first_axis.yaml -p max_first_axis.py -s 1234
python -c 'import json; print(json.load(open("result/max_first_axis/json/all_max_first_axis.json"))[0]["inputs"])'
```

第 0 条的 `input.shape` 为 `[2,2]`，`dim.range_values` 为 `-2`，`inputs` 里没有 `keepdim`。后续只换尺寸时，复用这份 Python 文件即可。

## 合并两批原生用例

以下命令合并本练习生成的 `torch_max.json` 和 `result/max_first_axis/json/all_max_first_axis.json`。两批都按 ID 造数，第一批显式传入 `keepdim`，第二批省略。保留原 ID，跳过第二批中已出现的输入，只为新增记录分配新 ID。结果写入新目录，保留原文件。

```bash
python - <<'PY'
import json
from pathlib import Path

rows = json.loads(Path("torch_max.json").read_bytes())
extra = json.loads(Path("result/max_first_axis/json/all_max_first_axis.json").read_bytes())

def key(row):
    return json.dumps(row["inputs"], sort_keys=True)

seen = {key(row) for row in rows}
next_id = max(row["id"] for row in rows) + 1
for row in extra:
    if key(row) in seen:
        continue
    seen.add(key(row))
    row["id"] = next_id
    rows.append(row)
    next_id += 1

Path("final").mkdir(exist_ok=True)
with open("final/torch_max.json", "x", encoding="utf-8") as f:
    json.dump(rows, f, indent=2)
print(len(rows), "final/torch_max.json")
PY
```

本例得到 12 条前向记录。这里两批的 API、方向和精度配置相同，函数只有 `inputs` 需要比较。处理 Module 时还要比较 `method_inputs`，正反向分开统计。

**合并后的 ID 会影响造数。** 本练习验证两种传法都有覆盖。ID 1 和 7 的形状、dtype 和轴相同，但默认分别用 1 和 7 造数。若要比较省略与显式 `False` 的输出是否相同，保留不同 ID，给全文件每条写入 `default_seed`（原来按 ID 造数的填原 ID），再把配对两条的种子设成同一个值。运行三项任务时均加 `--disable_id_seed`，见 [GPU 执行说明](../steps/gpu-export.md)。相同造数规则下仍需核对实际输入一致，再对比输出。
