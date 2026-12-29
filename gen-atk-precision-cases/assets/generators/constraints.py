"""ATK 26.9.8 用例生成示例，仅由 atk case -p 加载。"""
from atk.case_generator.generator.base_generator import CaseGenerator
from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY


@GENERATOR_REGISTRY.register("mm_inner")
class MmGenerator(CaseGenerator):
    def after_case_config(self, case):
        left, right = case.inputs
        right.shape[0] = left.shape[1]
        return case


@GENERATOR_REGISTRY.register("margin_labels")
class MarginGenerator(CaseGenerator):
    def after_case_config(self, case):
        scores, target = case.inputs
        n, c = scores.shape
        # 本例只生成批量输入，N 和 C 均至少为 2。
        target.shape = [n]
        target.dtype = "int64_fixed"
        target.range_values = [0, c - 1] + [i % c for i in range(2, n)]
        return case


@GENERATOR_REGISTRY.register("huber_boundary")
class HuberBoundary(CaseGenerator):
    def after_case_config(self, case):
        # 与 huber_boundary.yaml 配套。FP32 取阈值两侧相邻的可表示值。
        import numpy as np

        x, target = case.inputs
        d = np.float32(next(a.range_values for a in case.method_inputs if a.name == "delta"))
        if x.dtype != "fp32" or target.dtype != "fp32" or not np.isfinite(d) or d <= 0:
            raise ValueError("Expected FP32 inputs and a finite positive delta")
        lo = float(np.nextafter(d, np.float32(0)))
        hi = float(np.nextafter(d, np.float32(np.inf)))
        if not np.isfinite(hi):
            raise ValueError("No finite FP32 value above delta")
        values = [-hi, -float(d), -lo, 0.0, lo, float(d), hi]
        x.shape, target.shape = [len(values)], [len(values)]
        # ATK 26.9.8 先对候选记录做哈希。内层用元组，写入 JSON 后为数组。
        x.range_values = [tuple(values)]
        target.range_values = [(0.0,) * len(values)]
        return case
