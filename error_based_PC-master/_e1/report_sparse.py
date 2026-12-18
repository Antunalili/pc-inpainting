"""Summarise the prune-and-sprout experiment into a markdown report.

Two accuracy readings exist and they are NOT interchangeable:

    r20         accuracy logged in the final round *before* that round's surgery,
                            so it comes from weights that trained for a full round.  This is
                            the primary metric and the only fair way to compare A/B/C/D and
                            the null model.

    final_acc   measured right after the last surgery.  For A and C that leaves
                            up to 10% of each unit's in-edges freshly reset to 1e-2 and never
                            trained, so it under-reads them badly.  Reported for completeness
                            only.
"""
from __future__ import annotations

import glob
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results_sparse")
OUT = os.path.join(HERE, "SPARSE_REPORT.md")

CONDS = {"A": "A 稀疏+淘汰+撒边(按分数)",
         "B": "B 稀疏·不动",
         "C": "C 稀疏+淘汰+撒边(随机)",
         "D": "D 稠密 16 宽（上限对照）"}


def load_ceiling() -> dict:
    out = {}
    for p in sorted(glob.glob(os.path.join(RES, "ceiling_seed*.json"))):
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        for tag, curve in d["curve"].items():
            out.setdefault(tag, []).append(curve)
    return out


def load_runs() -> dict:
    runs = {}
    for p in sorted(glob.glob(os.path.join(RES, "[ABCD]_seed*.json"))):
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        runs.setdefault(d["cond"], []).append(d)
    return runs


def load_nulls() -> list[dict]:
    out = []
    for p in sorted(glob.glob(os.path.join(RES, "null_*_seed*.json"))):
        with open(p, encoding="utf-8") as fh:
            out.append(json.load(fh))
    return out


def acc_at(d: dict, rounds: int) -> float | None:
    """Test accuracy after `rounds` rounds (1-based), from the per-round log."""
    for h in d["hist"]:
        if h["round"] == rounds - 1:
            return h["acc"]
    return d["final_acc"] if len(d["hist"]) < rounds else None


def edge_epochs(d: dict) -> int:
    """Cumulative capacity: sum of live edges over every trained epoch."""
    return 2 * sum(sum(h["edges"]) for h in d["hist"])


def main() -> None:
    ceil = load_ceiling()
    runs = load_runs()
    lines: list[str] = []
    add = lines.append

    add("# 稀疏起点 · 淘汰+撒边：实验报告")
    add("")
    add("## 0. 偏离（先读这一节）")
    add("")
    from sparse_grow import DEVIATIONS  # noqa: E402
    for i, d in enumerate(DEVIATIONS, 1):
        add("%d. %s" % (i, d))
    add("")

    add("## 1. 上限：16 宽网络到底能到多少")
    add("")
    if ceil:
        tag_name = {"dense16": "稠密 784-16-16-16-10（4,136 参数）",
                    "sparse12.5": "稀疏 12.5%（1,648 边）"}
        for tag, curves in ceil.items():
            add("### %s" % tag_name.get(tag, tag))
            add("")
            add("| epoch | acc | E_local |")
            add("|---|---|---|")
            for c in curves:
                for pt in c:
                    add("| %d | %.4f | %.4f |"
                        % (pt["epoch"], pt["acc"], pt["e_local"]))
            pts = [c[-1]["acc"] for c in curves]
            add("")
            add("最终：%s（中位数 %.4f）"
                % (", ".join("%.4f" % a for a in pts), st.median(pts)))
            add("")
    else:
        add("_未找到 ceiling_*.json，上限探针还没跑完。_")
        add("")

    add("## 2. 主结果")
    add("")
    add("每一轮训 2 个 epoch，所以 20 轮 = 40 epoch。")
    add("主口径 `r20` = 第 20 轮**结构操作之前**测的准确率（权重训练满一轮）。")
    add("`final` = 最后一轮操作之后立刻测的，A/C 的新边未训练，偏低，仅供参考。")
    add("")
    head = "| 条件 | seed | r10 | r20 | final | 最终边数 | 密度 | 删除 | 撒边 | 存活率 |"
    add(head)
    add("|---|---|---|---|---|---|---|---|---|")

    summary = {}
    summary20 = {}
    for cond in ("A", "B", "C", "D"):
        if cond not in runs:
            continue
        for d in sorted(runs[cond], key=lambda x: x["seed"]):
            tot_del = sum(h["deleted"] for h in d["hist"])
            tot_spr = sum(h["sprouted"] for h in d["hist"])
            alive = sum(v["alive"] for v in d["survival"].values())
            added = sum(v["added"] for v in d["survival"].values())
            surv = ("%.1f%%" % (100 * alive / added)) if added else "-"
            r10 = acc_at(d, 10)
            r20 = acc_at(d, 20)
            add("| %s | %d | %s | %s | %.4f | %d | %.2f%% | %d | %d | %s |"
                % (cond, d["seed"],
                   "-" if r10 is None else "%.4f" % r10,
                   "-" if r20 is None else "%.4f" % r20,
                   d["final_acc"], d["final_budget"]["total"],
                   100 * d["final_budget"]["density"],
                   tot_del, tot_spr, surv))
            summary.setdefault(cond, []).append(d["final_acc"])
            if r20 is not None:
                summary20.setdefault(cond, []).append(r20)

    add("")
    add("### 中位数")
    add("")
    add("| 条件 | n | r20 中位数 | r20 极差 | final 中位数 |")
    add("|---|---|---|---|---|")
    for cond in ("A", "B", "C", "D"):
        v = summary20.get(cond)
        if not v:
            continue
        add("| %s | %d | %.4f | %.4f | %.4f |"
            % (CONDS[cond], len(v), st.median(v), max(v) - min(v),
               st.median(summary[cond])))
    add("")

    # ---- null model -------------------------------------------------
    nulls = load_nulls()
    add("## 2b. 等边数零模型（随机连边，不做结构操作）")
    add("")
    add("固定随机掩码，每层边数 = A 结束时的中位数（4,748 边，35.9%），")
    add("训练同样的 40 epoch，**不做任何结构操作**。")
    add("问的是：A 的成绩来自“选边选得好”，还是“边多本来就该这样”？")
    add("")
    if nulls:
        add("| seed | r10 | r20 | final | 边数 |")
        add("|---|---|---|---|---|")
        nv: list[float] = []
        for d in sorted(nulls, key=lambda x: x["seed"]):
            r10 = acc_at(d, 10)
            r20 = acc_at(d, 20)
            add("| %d | %s | %s | %.4f | %d |"
                % (d["seed"],
                   "-" if r10 is None else "%.4f" % r10,
                   "-" if r20 is None else "%.4f" % r20,
                   d["final_acc"], d["budget"]["total"]))
            if r20 is not None:
                nv.append(r20)
        add("")
        if nv and summary20.get("A"):
            a_best = max(summary20["A"])
            add("零模型中位数 **%.4f**（n=%d，范围 %.4f–%.4f）；A 最好的一次 **%.4f**。"
                % (st.median(nv), len(nv), min(nv), max(nv), a_best))
            add("")
            if min(nv) > a_best:
                add("> 零模型**最差**的一次也高于 A **最好**的一次。")
                add("> 同等边数下，随机连边 + 正常训练全面优于按分数淘汰 + 随机撒边。")
                add("")
    else:
        add("_null_*.json 还没跑完。_")
        add("")

    # ---- equal compute ----------------------------------------------
    add("## 2c. 这个对照公平吗：两次训练的累计算力")
    add("")
    add("“边数相同”只在终点成立。A 是**逐渐**长到 4,748 条的，")
    add("而零模型从第一个 epoch 起就有 4,748 条边。累计容量（边 × epoch）差得很多：")
    add("")
    add("| 条件 | 累计边-epoch（中位） | 相当于零模型的 |")
    add("|---|---|---|")
    base = None
    for c in ("A", "B", "C", "D"):
        if c not in runs:
            continue
        v = [edge_epochs(d) for d in runs[c]]
        m = st.median(v)
        if c == "A":
            base = m
        add("| %s | %d | - |" % (c, m))
    nulls_ee = [edge_epochs(d) for d in nulls] if nulls else []
    if nulls_ee and base:
        mnull = st.median(nulls_ee)
        add("| 零模型 | %d | %.2f× |" % (mnull, mnull / base))
        add("")
        add("零模型在**每个 epoch 都更宽**，累计算力是 A 的 %.2f 倍。"
            % (mnull / base))
        add("所以“零模型赢”里有一部分是容量差，不全是“随机选边更好”。")
        add("")

        # matched-compute read-out
        per_round = 2 * sum(nulls[0]["budget"]["per_layer"])
        # round whose cumulative edge-epochs is closest to A's total
        n_eq = 1
        best = None
        for r in range(1, len(nulls[0]["hist"]) + 1):
            cum = r * per_round
            gap = abs(cum - base)
            if best is None or gap < best:
                best, n_eq = gap, r
        add("### 等算力读法")
        add("")
        add("零模型每一轮都在 4,748 条边上训练，每轮消耗 %d 边-epoch。" % per_round)
        add("A 全程累计 %d 边-epoch，最接近零模型的**第 %d 轮**（累 %d）。"
            % (int(base), n_eq, n_eq * per_round))
        add("")
        add("| 口径 | A（中位） | 零模型（中位） | 差 |")
        add("|---|---|---|---|")
        a_fin = st.median(summary20.get("A", [0]))
        null_at = [acc_at(d, n_eq) for d in nulls]
        null_at = [x for x in null_at if x is not None]
        if null_at:
            m_at = st.median(null_at)
            add("| 同算力（A 的全程 vs 零模型 r%d） | %.4f | %.4f | %+.4f |"
                % (n_eq, a_fin, m_at, a_fin - m_at))
        if nv:
            add("| 同边数终点（零模型多练 1.82×） | %.4f | %.4f | %+.4f |"
                % (a_fin, st.median(nv), a_fin - st.median(nv)))
        add("")
        if null_at and st.median(null_at) > a_fin:
            add("**两种口径下零模型都赢。**")
            add("")
            add("把零模型的算力砍到和 A 一样（只训练 %d 轮），它仍然拿到 %.4f，"
                % (n_eq, st.median(null_at)))
            add("比 A 的 %.4f 高 %.1f 个百分点。"
                % (a_fin, 100 * (st.median(null_at) - a_fin)))
            add("所以 A 的落后不能归因于“长边过程中算力浪费”—— 这是 A 机制的实质问题。")
            add("")

    # per-round curves
    add("## 3. 逐轮曲线（acc）")
    add("")
    rounds = max((len(d["hist"]) for c in runs.values() for d in c), default=0)
    add("| 轮 | " + " | ".join("%s s%d" % (c, s)
                              for c in ("A", "B", "C", "D") if c in runs
                              for s in sorted(x["seed"] for x in runs[c])) + " |")
    ncol = sum(len(runs[c]) for c in ("A", "B", "C", "D") if c in runs)
    add("|---" * (ncol + 1) + "|")
    order = [(c, s, d) for c in ("A", "B", "C", "D") if c in runs
             for d in sorted(runs[c], key=lambda x: x["seed"])
             for s in [d["seed"]]]
    for r in range(rounds):
        cells = []
        for _, _, d in order:
            cells.append("%.4f" % d["hist"][r]["acc"]
                         if r < len(d["hist"]) else "-")
        add("| %d | %s |" % (r + 1, " | ".join(cells)))
    add("")

    # ---- how A's edges grew -----------------------------------------
    if "A" in runs:
        a0 = sorted(runs["A"], key=lambda x: x["seed"])[0]
        add("## 4. A 的边是怎么长出来的")
        add("")
        add("撒边条数 ∝ 该单元当前入度（`max(1, round(0.1 * indeg))`），")
        add("所以入度高的单元每轮撒得更多 —— 富者愈富。")
        add("起点每层 `[1568, 32, 32, 16]`，稠密上限 `[12544, 256, 256, 160]`。")
        add("")
        add("`A_seed%d` 每层边数：" % a0["seed"])
        add("")
        add("| 轮 | W1 | W2 | W3 | W4 | acc |")
        add("|---|---|---|---|---|---|")
        for h in a0["hist"]:
            e = h["edges"]
            add("| %d | %d | %d | %d | %d | %.4f |"
                % (h["round"] + 1, e[0], e[1], e[2], e[3], h["acc"]))
        add("")

    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nwrote %s" % OUT)


if __name__ == "__main__":
    main()
