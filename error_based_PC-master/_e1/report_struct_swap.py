"""Report for cycle-3 step-7: swap (prune 1 + sprout 1, net 0), seed 0.

Numbers and tables only (no analysis/advice). Reads
``results_struct_swap/S_seed0.json``.
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "results_struct_swap", "S_seed0.json")
OUT = os.path.join(HERE, "STRUCT_SWAP_REPORT.md")


def main():
    with open(SRC, encoding="utf-8") as fh:
        d = json.load(fh)
    hist = d["hist"]
    lines = []
    lines.append("【偏离】① 起点 mask 与数据/网络/ePC 配方完全沿用 S1 与上轮；"
                 "② 每轮收敛判定同上轮（pooled 20k val R²，min_epochs=2 后计 P=5，"
                 "改善 >1e-3 才重置，连续 5 不达标即停，单轮上限 40）；"
                 "③ 换边的随机源：numpy default_rng(9000+101*seed+ord('S'))；"
                 "④ 首轮若删边/撒边无合法候选会在 swap_info 记 abort；"
                 "⑤ 仅 seed 0。")
    lines.append("")
    lines.append("# 周期 3 · 第 7 步：ρ=0.20 换边（删 1 撒 1，净 0）")
    lines.append("")
    lines.append("## A. 逐轮表（40 行）")
    lines.append("")
    lines.append("| 轮 | ep | 收敛? | val R² | test 前 | test 后 | 边数(W1/W2/W3) | 删(层/源→目标) | 撒(层/源→目标) | 回收率 |")
    lines.append("|---:|---:|:--:|---:|---:|---:|---|---|---|---:|")
    for h in hist:
        de = h.get("deleted_edge")
        se = h.get("sprouted_edge")
        de_s = ("W%d/%d→%d" % (de["layer"] + 1, de["src"], de["dst"])
                if de else "abort")
        se_s = ("W%d/%d→%d" % (se["layer"] + 1, se["src"], se["dst"])
                if se else "abort")
        lines.append("| %02d | %d | %s | %.4f | %.4f | %.4f | %s | %s | %s | %.3f |" % (
            h["round"], h["epochs"], "是" if h["converged"] else "否",
            h["val_r2_before_ops"], h["test_r2_before_ops"],
            h["test_r2_after_ops"],
            "/".join(str(x) for x in h["edges"]), de_s, se_s,
            h["w1_recovery"]))
    lines.append("")

    # B. summary
    lines.append("## B. 汇总")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("|---|---:|")
    lines.append("| 总 epoch | %d |" % d["total_epochs"])
    lines.append("| 轮数 | %d |" % d["rounds"])
    lines.append("| 最终 val R² | %.4f |" % d["final_val_r2"])
    lines.append("| 最终 test R² | %.4f |" % d["final_test_r2"])
    lines.append("| 末轮 test R²（操作前，主指标） | %.4f |" % d["headline_r2"])
    lines.append("| 起点边数 | %s |" % "/".join(map(str, d["start_edges"])))
    lines.append("| 终点边数 | %s |" % "/".join(map(str, d["final_edges"])))
    lines.append("| 总耗时 (s) | %.1f |" % d["seconds"])
    lines.append("| 收敛轮数 / 40 | %d |" % sum(1 for h in hist if h["converged"]))
    lines.append("| 撞 40 轮次 | %s |" % (
        ",".join("r%02d" % h["round"] for h in hist
                 if not h["converged"]) or "-"))
    lines.append("")

    # C. comparison with B
    lines.append("## C. 对照 B（不动，135 条）")
    lines.append("")
    lines.append("| 条件 | test R² |")
    lines.append("|---|---:|")
    lines.append("| 换边(seed 0, r39 前) | %.4f |" % d["headline_r2"])
    lines.append("| B（不动，135 条；S3 中位） | 0.7764 |")
    lines.append("")

    # D. protection stats
    prot0 = [h["protected_frac"][0] for h in hist]
    prot1 = [h["protected_frac"][1] for h in hist]
    skip_prot = sum(h.get("swap_info", {}).get("skip_protected", 0)
                    for h in hist)
    skip_out = sum(h.get("swap_info", {}).get("skip_low_out", 0)
                   for h in hist)
    skip_in = sum(h.get("swap_info", {}).get("skip_low_in", 0)
                  for h in hist)
    del_abort = sum(1 for h in hist
                    if h.get("swap_info", {}).get("delete_aborted"))
    spr_abort = sum(1 for h in hist
                    if h.get("swap_info", {}).get("sprout_aborted"))
    lines.append("## D. 保护期与保底")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("|---|---:|")
    lines.append("| W1 保护期占比（均值） | %.4f |" % (
        sum(prot0) / len(prot0)))
    lines.append("| W2 保护期占比（均值） | %.4f |" % (
        sum(prot1) / len(prot1)))
    lines.append("| W1 保护期占比（首→末） | %.3f → %.3f |" % (prot0[0], prot0[-1]))
    lines.append("| W2 保护期占比（首→末） | %.3f → %.3f |" % (prot1[0], prot1[-1]))
    lines.append("| 因保护期被跳过（边数） | %d |" % skip_prot)
    lines.append("| 因输入保底被跳过（边数） | %d |" % skip_out)
    lines.append("| 因单元保底被跳过（边数） | %d |" % skip_in)
    lines.append("| 删除 abort 轮数 | %d |" % del_abort)
    lines.append("| 撒边 abort 轮数 | %d |" % spr_abort)
    lines.append("")

    text = "\n".join(lines) + "\n"
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
