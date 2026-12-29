# Step 2 · ATK 用例生成

根据 [Step 1 的场景表](step1-cases.md) 编写 YAML，选择生成器，再用 ATK 生成用例。每个 API 在工作目录生成一份原生双标杆 JSON。

**返工补例**　复用上一版 YAML、生成器和 JSON，只新增或修正涉及缺口的记录。未受影响的用例保留原 ID、种子和输入配置。只对新增和受影响的用例重新造数核验，共用逻辑变更时覆盖所有受影响记录。合并后按第 4 节核对全量去重、数量和覆盖。

## 1. 编写 YAML

将[函数模板](../assets/op_max.yaml)或 [Module 模板](../assets/margin.yaml)复制到工作目录，命名为 `case.yaml`。

**文件头**用中文注释依次写明测试目的、API 名称、精简签名、覆盖维度表、未覆盖项及原因、注意事项。表格按「覆盖维度｜说明｜覆盖情况」列全 11 个维度。不适用的维度写明原因，尚未执行的标为「待执行」。

**正文**按实际调用填写。

- **调用方式**　`name` 填 API 全名，`api` 填 `pytorch`。函数用 `api_type: function`，参数写入 `inputs`。Module 用 `api_type: method`，构造参数写入 `method_inputs`，前向参数写入 `inputs`。
- **写回结果**　仅 `function` 可用顶层 `outputs` 选择写回后的实参。`outputs: 0` 取第一个位置参数，`outputs: out` 取已传入的关键字参数 `out`。直接使用返回值时省略该字段。
- **输入参数**　张量用 `tensor`，填写 `dtypes`、`shapes` 和 `ranges.valid`。普通参数用 `attr`，列出类型和合法候选值。省略参数时删除整项，显式传默认值时保留该项。
- **数量与方向**　用 `dtype_numbers` 设置每种 dtype 的抽样数，按 Step 1 的参考比例抽样。顶层 `backward` 指定执行方向。反向用例中，为需要求导的输入张量设置 `backward: true`。
- **精度配置**　YAML 和生成的 JSON 始终使用 `standard.acc: cv_fused_double_benchmark`。`gpu_compare` 只控制本次是否执行 GPU 导出，不写入 YAML。

**特殊形状**　按 dtype 分批，在 YAML 顶层设置 `generation_strategy: enhanced` 和 `extra_numbers: all`，保留上述双标杆配置。按 Step 1 限制维数和布局。合并各批时通用空张量每个适用维数只留 1 条末轴为 0 的记录。下边界核对全 1。精度用例在各张量的 `boundary` 下设置 `has_upper_border: false`，不生成超大形状上界。其余开关仅排除不适用的场景，例如不支持标量时设 `has_scalar: false`。

**非有限值**　每种模式补齐 4 个不同 shape。全 NaN、全正无穷、全负无穷分别用 `"nan"`、`"inf"`、`"-inf"`。平铺的 `["-inf", "inf"]` 会按区间造数。混合正负无穷可在生成器中对末轴长度为 2 的普通浮点张量设置 `x.range_values = [("-inf", "inf")]` 和 `x.outlier_values = None`，核对实际张量同时含两种无穷。单独补的特殊用例标记 `case.is_boundary = True`。

## 2. 选择生成器

**不得为了使用默认生成器而固定 Step 1 要求泛化的参数、缩小取值范围或删掉场景。** 单条用例可以固定边界值，整批仍须覆盖计划中的变化。内置生成器无法保证的联动、精确取值或组合，必须复用或自写生成器定向补齐。生成阶段能够解决的问题不得列为工具能力缺口。

| 参数关系 | 如何填写 `generate` |
|---|---|
| 独立抽样或按计划固定的取值已满足场景要求 | 填 `default`，直接使用 ATK 内置生成器 |
| 参数联动，已有生成器能处理 | 在[已有生成器](../assets/generators/constraints.py)中核对输入顺序、维数和约束，填入 `@GENERATOR_REGISTRY.register(...)` 中的注册名 |
| 需要新的联动规则 | 继承 `CaseGenerator`，在 `after_case_config` 中按实际输入修改关联参数并返回 `case`。将新注册名填入 YAML 的 `generate` |

离群用例复用 ATK 原生 `outlier_values = [0.001, 1000]`，各数值张量可保留不同的基础分布。ATK 26.9.8 的整数均匀分布不会放大元素，不能仅凭配置计入离群组。放大后须满足 API 的有效输入值域。

## 3. 生成 JSON

在工作目录按所选方式执行一条命令。使用已有或自写生成器时，将 `generator.py` 换成实际文件路径。

```bash
# 内置生成器
python -m atk case -f case.yaml -s 1234

# 复用或自写生成器
python -m atk case -f case.yaml -p generator.py -s 1234
```

`-s` 固定抽样种子。ATK 按 YAML 文件名创建结果目录，`case.yaml` 对应 `result/case/json/all_case.json`。

筛选正常用例时，只有输入超出 Step 0 确认的合法值域才重新造数或调整倍率，并注明原因。不得因输出或梯度出现 NaN、Inf，或设备执行失败而丢弃、重抽合法输入。GPU 调用报错时保留原记录，按[测试失败处理](../references/failure-handling.md)调整比对清单。

生成失败或抽样卡住时，由 AI 重试。若同一问题反复出现，保留目标 shape 和覆盖要求，调整冲突的生成配置（如 `max_length`）后再试。仍未解决时按[测试失败处理](../references/failure-handling.md)定位并记录。

## 4. 核对覆盖并交付

1. 按实际调用去重，区分省略和显式默认值。保留旧 ID 和种子，新增 ID 唯一。独立正向默认按 ID 造数。正反向配对时，两条 ID 不同，`default_seed` 和造数配置相同，核对实际输入一致。此时全文件逐条填种子，其他记录含内存用例可沿用各自的 ID，已有显式种子保留。
2. 由执行 Skill 的 AI 对照 Step 1 场景表核对实际用例。对特殊输入，按 JSON 中最终的 ID 和种子造数，检查目标 dtype 下正负零的符号位、极小值是否仍非零、边界点与邻值是否可区分。除按维数单列的通用空张量外，对 Step 1 中的每个特殊场景，核对正向用例。若 PyTorch 支持该场景的反向传播，还须核对反向用例。各方向分别确认实际输入满足触发条件后，才回填对应的用例 ID。漏项通过 YAML 或生成器定向补齐后复核。在 YAML 头部更新覆盖情况，逐条写明仍缺的场景和原因。没有缺口时写「无」。
3. 每个适用方向去重后至少 200 条常规用例。小值域、常规均匀、正态、离群四组分别至少 20、60、80、40 条。按缺口补例，仍不足时在 YAML 头部写明实际条数、缺口和原因。核对项目范围内所有合法 `dtype × rank`、正交组合和单列的特殊场景数量，再生成内存用例。
4. 确定性复用精度用例，不新增记录。内存按 Step 1 的每个目标 `dtype × rank` 生成 6 条。保留必要的输入关联，按广播前各输入的 `元素数 × 每元素字节数` 求和，包含权重和标签。内存用例只测前向，顶层和所有张量输入均设置 `backward: false`。无法构造的组合注明原因，不降级或重复凑数。
5. 内存记录追加到同一 JSON，使用项目预留 ID `900000–999999`，普通记录避开该段。补例时保留已有 ID 和种子，在 YAML 头部列明各内存 ID 的目标张量、dtype、维数、实际输入字节数、对齐情况及执行方向。内存记录不计入常规精度数量。见[三种任务共用一份 JSON](../references/tasks.md)。

异常负例在场景表单列。预期抛错、无法取得张量结果的调用不混入 GPU 导出批次。原地修改、对象身份、写回和预期异常缺少运行时证据时标为「待验证」。

JSON 以 API 全名命名，保留大小写，点改为下划线。YAML 和生成器留在工作目录。按[用例生成输出](../SKILL.md#用例生成输出)处理，本包使用 `gpu_compare=false`，交回双标杆 JSON 后由主会话发起独立检视。

**按需查阅**　[从 YAML 到 JSON](../references/max.md#从模板生成第一批用例) · [复用生成器](../references/atk.md) · [自写生成器](../references/max.md#自写生成器补充负轴场景) · [合并多批用例](../references/max.md#合并两批原生用例)
