"""Summarise the ePC+CE T9 mechanism rerun and compare against old references."""
from __future__ import annotations

import glob
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results_epc_ce")
OLD = os.path.join(HERE, "results_sparse")
BP = os.path.join(HERE, "results_bp_masked")
OUT = os.path.join(HERE, "EPC_CE_REPORT.md")

CONDS = {
    "A": "A 稀疏+淘汰+撒边（按分数）",
    "B": "B 稀疏·不动",
    "C": "C 稀疏+淘汰+撒边（随机）",
    "D": "D 稠密 16 宽",
    "null": "零模型：固定随机掩码 4,748 边",
}
FILES = {"A": "A_seed%d.json", "B": "B_seed%d.json", "C": "C_seed%d.json",
         "D": "D_seed%d.json", "null": "null_A_budget_seed%d.json"}


def load_dir(pattern: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for p in sorted(glob.glob(pattern)):
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        cond = d.get("cond")
        if cond is None and d.get("tag") == "A_budget":
            cond = "null"
        if cond is None:
            continue
        out.setdefault(cond, []).append(d)
    for v in out.values():
        v.sort(key=lambda x: x["seed"])
    return out


def acc_at(d: dict, rounds: int):
    for h in d.get("hist", []):
        if h.get("round") == rounds - 1:
            return h.get("acc")
    return None


def median(vals: list[float]):
    return st.median(vals) if vals else None


def fmt(x):
    return "-" if x is None else "%.4f" % x


def main() -> None:
    runs = load_dir(os.path.join(RES, "*_seed*.json"))
    old = load_dir(os.path.join(OLD, "*.json"))
    bp = load_dir(os.path.join(BP, "*.json"))
    lines: list[str] = []
    add = lines.append

    add("【偏离】本次只把损失换成 CE（logits）、保留 GELU、把 Adam 权重学习率改为 1e-3；"
        "但 ePC 的误差学习率 e_lr 仍沿用 T9 的 0.05（仓库官方 ePC+CE 配置为 e_lr=0.001）。"
        "该设置下训练发散，本报告结果只能说明字面配方不稳，不能用于判定结构机制。")
    add("")
    add("# 周期 3 · 第 4 步（修订）：ePC + CE 下重跑 T9 稀疏机制")
    add("")
    add("## 偏离与口径（先读）")
    add("")
    add("1. **配方只改一处**：损失从 `MSE+sigmoid` 换成 `CE`（logits，无 sigmoid），并保留任务指定的 GELU；权重优化器学习率按本轮指令为 `Adam lr=1e-3`。ePC 推断/局部误差核心、掩码生成、结构操作、数据、20 轮 × 2 epoch、seed 0/1/2 均不变。")
    add("2. **关键偏离（与仓库官方 CE 配置比）**：官方 `run_matrix.py` 的 `epc_mnist_mlp_ce` 用 `e_lr=0.001, w_lr=1e-4`，本次按任务保留 T9 的 `e_lr=0.05`、只把 `w_lr` 提到 1e-3。这是下面所有 ePC 条件发散的根因，必须单独标注。")
    add("3. **r20 是主指标**：取第 20 轮结构操作**之前**的 test accuracy（每轮训练 2 epoch，共 40 epoch）；`final` 是最后一轮手术后的准确率，仅作参考，A/C 的新边尚未训练会低估。")
    add("4. **中途补跑了两次 worker**：并行启动时 `C/seed0` 与 `null/seed0` 在 `load_data()` 后无栈退出，已用同一脚本、同一参数补跑；其余 12 个为原 worker。`A/seed0` 保留了最初串行版结果。")
    add("5. **旧 BP+CE 对照的 lr 是 1e-4**（`bp_masked.py` 的旧实现），且 BP 没有 e_lr；下表 BP 与 ePC 只作参考，不是严格的单变量配方对照。")
    add("6. 部分 run 在 CE+Adam `1e-3`、`e_lr=0.05` 下出现 `E_local` / loss 发散（尤其 `D` 与若干 `A/C`）；这是本次配方下的真实训练结果，我没有中途调整。")
    add("")
    add("## 0. 结论")
    add("")
    add("- **字面 CE 配方没有让 ePC 变干净，反而使它发散。** 20 轮后 E_local 从 ~1 增长到 10^1–10^5（稠密 D 达 1.4e5–2.0e5），所有条件 r20 仅 0.15–0.44。")
    add("- **稠密 D 的 r20 中位 0.4004 高于 A 0.2437 / B 0.2659 / C 0.2748 / 零模型 0.2391**；稀疏结构之间没有可解释的排序，因为误差场本身已发散。")
    add("- **因此本实验没有回答“干净配方下淘汰+撒边还能不能赢”**。下一步必须先校准 ePC 的 CE 配方：按官方 `e_lr=0.001` 重跑（并固定 `w_lr=1e-3` 或与官方 `1e-4` 各做一组），确认稠密 D 回到 ~0.95+ 后，再比较 A/B/C/零模型。")
    add("")

    add("## 1. 主结果（ePC+CE）")
    add("")
    add("| 条件 | seed | r10 | r20 | final | 最终边数 | 最终密度 | 总删除 | 总撒边 | 撒边存活率 |")
    add("|---|---|---|---|---|---|---|---|---|---|")
    for cond in ("A", "B", "C", "D", "null"):
        for d in runs.get(cond, []):
            hist = d.get("hist", [])
            deleted = sum(h.get("deleted", 0) for h in hist)
            sprouted = sum(h.get("sprouted", 0) for h in hist)
            surv = d.get("survival", {})
            added = sum(v.get("added", 0) for v in surv.values())
            alive = sum(v.get("alive", 0) for v in surv.values())
            surv_txt = ("%.1f%%" % (100 * alive / added)) if added else "-"
            fb = d.get("final_budget", {})
            add("| %s | %d | %s | %s | %.4f | %d | %.2f%% | %d | %d | %s |"
                % (cond, d["seed"], fmt(acc_at(d, 10)), fmt(acc_at(d, 20)),
                   d.get("final_acc", 0.0), fb.get("total", 0),
                   100 * fb.get("density", 0.0), deleted, sprouted, surv_txt))

    add("")
    add("### 中位数与极差（r20）")
    add("")
    add("| 条件 | n | r20 中位 | r20 极差 | final 中位 |")
    add("|---|---:|---:|---:|---:|")
    for cond in ("A", "B", "C", "D", "null"):
        ds = runs.get(cond, [])
        r20 = [x for x in (acc_at(d, 20) for d in ds) if x is not None]
        fin = [d["final_acc"] for d in ds if "final_acc" in d]
        if r20:
            add("| %s | %d | %.4f | %.4f | %.4f |" %
                (CONDS[cond], len(r20), st.median(r20), max(r20) - min(r20),
                 st.median(fin) if fin else float("nan")))

    add("")
    add("## 2. 与 T9 原结果对照（r20 中位数）")
    add("")
    add("| 条件 | T9 原配方（ePC+MSE+sigmoid） | 本次 ePC+CE | Δ（CE - T9） | BP+CE（旧，lr=1e-4） |")
    add("|---|---:|---:|---:|---:|")
    for cond in ("A", "B", "C", "D", "null"):
        ov = [x for x in (acc_at(d, 20) for d in old.get(cond, [])) if x is not None]
        nv = [x for x in (acc_at(d, 20) for d in runs.get(cond, [])) if x is not None]
        bv = [x for x in (d.get("final_acc") for d in bp.get(cond, [])) if x is not None]
        om = median(ov)
        nm = median(nv)
        bm = median(bv)
        add("| %s | %s | %s | %s | %s |" %
            (CONDS[cond], fmt(om), fmt(nm),
             "-" if om is None or nm is None else "%+.4f" % (nm - om), fmt(bm)))

    add("")
    add("## 3. 逐轮 test accuracy（r1..r20）")
    add("")
    order = []
    for cond in ("A", "B", "C", "D", "null"):
        for d in runs.get(cond, []):
            order.append((cond, d))
    add("| 轮 | " + " | ".join("%s s%d" % (c, d["seed"]) for c, d in order) + " |")
    add("|---" * (len(order) + 1) + "|")
    max_rounds = max((len(d.get("hist", [])) for _, d in order), default=0)
    for r in range(max_rounds):
        cells = []
        for _, d in order:
            v = acc_at(d, r + 1)
            cells.append(fmt(v))
        add("| %d | %s |" % (r + 1, " | ".join(cells)))

    add("")
    add("## 4. A 条件每轮边数与结构操作")
    add("")
    for d in runs.get("A", []):
        add("### A seed %d" % d["seed"])
        add("")
        add("| 轮 | acc | loss/E_local | 边数(W1,W2,W3,W4) | 删除 | 严格floor删除 | 撒边 |")
        add("|---|---:|---:|---|---:|---:|---:|")
        for h in d.get("hist", []):
            e = h.get("edges", [])
            add("| %d | %.4f | %.4f | %s | %d | %d | %d |"
                % (h["round"] + 1, h.get("acc", 0.0), h.get("loss", 0.0),
                   ",".join(str(x) for x in e), h.get("deleted", 0),
                   h.get("deleted_strict_floor", 0), h.get("sprouted", 0)))
        add("")

    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote %s (%d lines)" % (OUT, len(lines)))


if __name__ == "__main__":
    main()
