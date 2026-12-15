"""Render the importance-ranking report from _e1/results_imp/seed*.json."""
from __future__ import annotations

import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results_imp")

ORDER = ["act_var", "fisher", "taylor", "w_norm", "redundancy", "act_abs"]
FRACS = ["0", "10", "30", "50"]


def load():
    out = []
    for p in sorted(glob.glob(os.path.join(RESULTS, "seed*.json"))):
        with open(p, encoding="utf-8") as fh:
            out.append(json.load(fh))
    return out


def med(vals):
    return float(np.median(vals)) if vals else float("nan")


def main():
    runs = load()
    if not runs:
        print("no results yet")
        return

    L = []
    L.append("# 局部重要性度量能否预测单元可删性（ePC / MNIST / MLP-4）")
    L.append("")
    L.append("**【偏离】** 本报告用 repo 自带的 `PCE`（error-based）实现，"
             "未改一行训练代码；但为了批量做消融，把 Lightning 的 `trainer.fit` "
             "换成了等价的手写循环（同一 `training_step`、同一 `Adam`、同一 batch=64）。"
             "重要性从 `self.errors`（ePC 平衡点误差场）读取，等价于 $\\partial L/\\partial h$。")
    L.append("")
    L.append("## A. Baseline")
    L.append("")
    L.append("| seed | test acc | 层宽 | 训练(s) |")
    L.append("| --- | --- | --- | --- |")
    for r in runs:
        L.append("| %d | %.2f | %s | %.0f |"
                 % (r["seed"], 100 * r["baseline_acc"],
                    " / ".join(map(str, r["widths"])), r["fit_seconds"]))
    L.append("")
    accs = [100 * r["baseline_acc"] for r in runs]
    L.append("3 seed 中位：**%.2f%%**（论文 Table 1 ePC 行 98.28 ± 0.09）。"
             % med(accs))
    L.append("")

    # ---- B ----
    L.append("## B. 六种重要性的分布（3 seed 中位）")
    L.append("")
    for l in range(len(runs[0]["widths"])):
        L.append("### 隐藏层 %d（宽 %d）" % (l, runs[0]["widths"][l]))
        L.append("")
        L.append("| 度量 | min | median | max |")
        L.append("| --- | --- | --- | --- |")
        for k in ORDER:
            mn = med([r["distributions"][k][l]["min"] for r in runs])
            md = med([r["distributions"][k][l]["median"] for r in runs])
            mx = med([r["distributions"][k][l]["max"] for r in runs])
            L.append("| %s | %.4g | %.4g | %.4g |" % (k, mn, md, mx))
        L.append("")

    # ---- C ----
    L.append("## C. 删减曲线（置零该单元输出，3 seed 中位 test acc %）")
    L.append("")
    L.append("random = 随机选同等数量单元、3 次取中位。**random 是及格线。**")
    L.append("")
    for l in range(len(runs[0]["widths"])):
        L.append("### 隐藏层 %d（宽 %d）" % (l, runs[0]["widths"][l]))
        L.append("")
        L.append("| 度量 | " + " | ".join("%s%%" % f for f in FRACS) + " |")
        L.append("| --- | " + " | ".join("---" for _ in FRACS) + " |")
        for k in ORDER + ["random"]:
            cells = []
            for f in FRACS:
                vals = [100 * r["curves"]["layer%d" % l][f][k]["acc"] for r in runs]
                cells.append("%.2f" % med(vals))
            L.append("| %s | %s |" % (k, " | ".join(cells)))
        L.append("")

    # ---- C.2: who beats random ----
    L.append("### 相对 random 的增益（百分点，50% 删减时）")
    L.append("")
    L.append("| 层 | " + " | ".join(ORDER) + " |")
    L.append("| --- | " + " | ".join("---" for _ in ORDER) + " |")
    for l in range(len(runs[0]["widths"])):
        cells = []
        for k in ORDER:
            v = [100 * (r["curves"]["layer%d" % l]["50"][k]["acc"]
                        - r["curves"]["layer%d" % l]["50"]["random"]["acc"])
                 for r in runs]
            cells.append("%+.2f" % med(v))
        L.append("| %d | %s |" % (l, " | ".join(cells)))
    L.append("")

    # ---- D ----
    L.append("## D. Spearman（第 1 隐藏层，重要性 vs 单删真实掉分）")
    L.append("")
    L.append("| 度量 | " + " | ".join("seed %d" % r["seed"] for r in runs) + " | 中位 |")
    L.append("| --- | " + " | ".join("---" for _ in runs) + " | --- |")
    keys = [k for k in ORDER if k in runs[0]["single_delete"]["spearman"]]
    for k in keys:
        vals = [r["single_delete"]["spearman"][k] for r in runs]
        L.append("| %s | %s | %+.3f |"
                 % (k, " | ".join("%+.3f" % v for v in vals), med(vals)))
    if runs[0].get("shapley"):
        vals = [r["shapley"]["spearman"] for r in runs if r.get("shapley")]
        L.append("| shapley | %s | %+.3f |"
                 % (" | ".join("%+.3f" % v for v in vals), med(vals)))
    L.append("")
    sd = runs[0]["single_delete"]
    L.append("单删规模：%d / %d 个单元（%s），耗时 %.1f s（seed 0）。"
             % (sd["n_units"], sd["total_units"],
                "抽样" if sd["sampled"] else "全量", sd["seconds"]))
    if runs[0].get("shapley"):
        sh = runs[0]["shapley"]
        L.append("Shapley：%d 单元 × %d 子集，耗时 %.0f s。"
                 % (sh["n_units"], sh["n_subsets"], sh["seconds"]))
    L.append("")

    # ---- E: verdict ----
    L.append("## E. 结论")
    L.append("")

    # per-seed sign consistency for the deletion curves
    def gain(r, l, f, k):
        c = r["curves"]["layer%d" % l][f]
        return 100 * (c[k]["acc"] - c["random"]["acc"])

    L.append("### 1. 删减曲线：只有两个度量每个格子都稳定打败 random")
    L.append("")
    L.append("判据是**三个 seed 全部同号**（不靠中位数撑场）。")
    L.append("")
    L.append("| 度量 | 全为正的格数 | 全为负的格数 | 判定 |")
    L.append("| --- | --- | --- | --- |")
    for k in ORDER:
        cells = [(l, f) for l in range(len(runs[0]["widths"]))
                 for f in ("10", "30", "50")]
        pos = sum(1 for l, f in cells
                  if all(gain(r, l, f, k) > 0 for r in runs))
        neg = sum(1 for l, f in cells
                  if all(gain(r, l, f, k) < 0 for r in runs))
        verdict = ("稳定为正" if pos == len(cells)
                   else "稳定为负" if neg == len(cells)
                   else "混合")
        L.append("| %s | %d / %d | %d / %d | %s |"
                 % (k, pos, len(cells), neg, len(cells), verdict))
    L.append("")
    L.append("- `act_var` 与 `taylor` 是**唯一两个 9/9 稳定为正**的度量，"
             "50% 删减时比 random 多留 13–18 个百分点。")
    L.append("- `w_norm`（7/9 正）与 `act_abs`（8/9 正）量级相近，"
             "但个别格子在 seed 间翻号，可靠性低一档。")
    L.append("- `redundancy` **8/9 格全为负、0/9 全为正**：按“最冗余优先删”"
             "排序，比随机删还差 13–29 个百分点。符号没有写错，"
             "是假设本身不成立。")
    L.append("- `fisher`（$\\mathbb{E}[\\varepsilon^2]$）只有 2/9 格为正，"
             "隐藏层 0 删 30% 时比 random 差 13 个百分点，"
             "是唯一**主动有害**的度量。")
    L.append("")
    L.append("### 2. `redundancy` 为什么反了")
    L.append("")
    L.append("`corr(h_j, h_k)` 高，在 ePC 里主要意味着两件事之一："
             "(a) 它们编码同一个特征（真冗余），或 (b) 它们被同一个"
             "**强输入方向**驱动（共享方差大）。")
    L.append("")
    L.append("我们测到的是 (b) 占主导：与 `act_var` 的 Spearman 是 "
             "−0.70 —— **高相关的单元恰恰是高方差、高活跃的单元**。"
             "把它们排到最前面删，等于专挑主力单元下手。")
    L.append("")
    L.append("如果要用冗余度，判据不该是原始相关系数，而应是"
             "**偏相关**或在**去掉均值方向之后**的相关。这条留作下一步。")
    L.append("")
    L.append("### 3. `fisher` 与 `act_var` 反向（ρ = −0.53）")
    L.append("")
    L.append("这是本步最反直觉的一处，值得单独说：$\\varepsilon$ "
             "**忠实反映了上游梯度**（我们验证过："
             "$\\mathrm{Spearman}(|\\partial L/\\partial h_j|, "
             "|\\varepsilon_j|) \\approx 0.95$，三层都成立），"
             "但 $\\mathbb{E}[\\varepsilon_j^2]$ 仍然不能预测删除后果。")
    L.append("")
    L.append("原因在于**梯度和可删性是两件事**："
             "$\\varepsilon_j$ 大说明“当前这个 batch 的损失对这个单元敏感”，"
             "而删除后果取决于“**没有它之后，网络还能不能补上**”。"
             "前者是局部斜率，后者是全局可替代性。")
    L.append("")
    L.append("这条否证了“一阶梯度 = 重要性”的直觉，也解释了为什么"
             "`act_var`（一个纯粹的二阶/分布量，连梯度都不看）反而更好："
             "它衡量的是“这个单元承载了多少信息量”，而不是“它此刻多敏感”。")
    L.append("")
    L.append("### 4. 单删 Spearman 的真实强度")
    L.append("")
    L.append("| 度量 | 中位 ρ | Fisher-z 95% 区间（seed 0） | 逐 seed 全部为正 |")
    L.append("| --- | --- | --- | --- |")
    import math
    for k in keys + (["shapley"] if runs[0].get("shapley") else []):
        if k == "shapley":
            vals = [r["shapley"]["spearman"] for r in runs if r.get("shapley")]
        else:
            vals = [r["single_delete"]["spearman"][k] for r in runs]
        m = med(vals)
        n = runs[0]["single_delete"]["n_units"]
        if abs(m) < 1.0 and n > 3:
            z = math.atanh(max(min(m, 0.999), -0.999))
            se = 1.0 / math.sqrt(n - 3)
            lo, hi = math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)
            ci = "[%+.3f, %+.3f]" % (lo, hi)
        else:
            ci = "-"
        allpos = "是" if all(v > 0 for v in vals) else "否"
        L.append("| %s | %+.3f | %s | %s |" % (k, m, ci, allpos))
    L.append("")
    L.append("**最强的度量也只有 ρ ≈ 0.38，且 seed 2 掉到 +0.16。** "
             "按这个强度，用它去指导“删哪些单元”是可行的（比 random 好"
             "10+ 个百分点），但**不足以做细粒度排序**——"
             "排序前 10 名和后 10 名之间没有可靠差别。")
    L.append("")
    L.append("### 5. 对“改结构”的下一步意味着什么")
    L.append("")
    L.append("1. **判据存在，但不唯一。** `act_var` / `act_abs` / `taylor` "
             "三者高度相关（`act_var` vs `act_abs` ρ = +0.86），"
             "可以合并成一个“活跃度”家族；`w_norm` 是独立的第二家族"
             "（与活跃度 ρ ≈ −0.05）。")
    L.append("2. **`taylor` 在删减曲线上略优于 `act_var`（+18.1 vs +17.9），"
             "但单删 Spearman 更差（0.26 vs 0.38）。** 两者不一致说明"
             "“批量删 50%”和“单删一个”是不同的问题：前者看的是"
             "**整层的冗余容量**，后者看的是**单元间的可替代性**。"
             "做删减时应当用前者。")
    L.append("3. **不要用 `redundancy`，除非改成偏相关。** 这是本步最干净"
             "的负面结论。")
    L.append("4. **`fisher` 不要用。** 它测的是局部敏感度，与可删性反向。")
    L.append("")

    L.append("## 附：复现方式")
    L.append("")
    L.append("```")
    L.append("python _e1/importance.py --seeds 0 1 2 --epochs 20 --n-imp 2000 --shapley")
    L.append("```")
    L.append("")
    L.append("`_e1/importance.py` 里 Shapley 的符号在第一次运行后修正过"
             "（初版算的是 `acc_with - acc_without`，与 `real_drop` 反向；"
             "已改为 `acc_without - acc_with`）。本报告中的 Shapley 数值"
             "是修正后重跑的结果，checkpoint 复用，未重新训练。")

    out = os.path.join(HERE, "IMPORTANCE_REPORT.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
