# forget project: 主动遗忘 / 预测编码实验

在 MNIST、合成任务与回归任务上检验**预测编码（Predictive Coding, PC）**能否用局部预测误差
完成推理与学习、替代反向传播（BP），以及它能否随**深度**扩展。项目包含四条实验线：遮挡补全、
表征迁移 / 窄瓶颈坍缩、逐单元删除信号、隐层深度扩展；另有一个独立的**结构生长网络（SMGrNN）**
复现子项目。

> **三份报告，按需读**
> - `HANDOFF.md` —— ★ 当前状态、核心机理、已知坑与下一步（周期 3 入口）。**接手先读这份。**
> - `pc/PC_EXPERIMENTS.md` —— 遮挡补全 + 表征迁移的完整报告（周期 1）。
> - `pc/STEP6_RESULTS.md` —— 下游依赖度否证的完整记录（周期 2 第 6 步）。
>
> 所有数字都能在对应目录的 `.log` / `.json` / `.csv` 里核对。

## 目录结构

```
forget project/
├── README.md                  本文件：总览 + 结论摘要 + 复现入口
├── HANDOFF.md                 ★ 交接文件：现状 / 机理 / 坑 / 周期 3 计划
├── requirements.txt
├── forgetting/                主动遗忘线（项目原始主题）
│   ├── feasibility.py           核心可行性实验
│   ├── sweep.py                 多种子鲁棒性检查
│   └── sweep_result.txt         结果
├── pc/                        预测编码 vs 反传线（周期 1 + 周期 2 前段）
│   ├── PC_EXPERIMENTS.md        总报告：遮挡补全 / 表征迁移
│   ├── STEP6_RESULTS.md         周期 2 第 6 步：下游依赖度（否证）
│   ├── pc_gen.py                共享模型：PC 自编码器 + MNIST 加载
│   ├── pc_inpaint.py            遮挡补全推断 infer_masked + demo
│   ├── check_inpaint*.py        像素 / 整块遮挡对比（含三读图器复核）
│   ├── t_sweep.py               测试时 settle 步数 T 的扫描
│   ├── pc_transfer3.py          表征迁移主线（H2 ∈ {4,8,32}）
│   ├── pc_adam.py / pc_tune_narrow.py  同优化器公平版 / 窄瓶颈调参
│   ├── reg_*.py                 回归任务：T 扫描、Bayes 上限、四种删除信号
│   ├── analytic_deletion.py     删除效应的解析验证
│   ├── seed_robustness.py       多种子鲁棒性
│   ├── grad_point_diagnostic.py 梯度点偏差诊断
│   ├── step6_dependence.py      周期 2 第 6 步：下游依赖度（仅观测）
│   ├── step7_width.py           ★ K 宽度扫描（回归）
│   ├── step7_probe.py           ★ 沉降 / 稳定性探针
│   ├── step8_grow_ls.py         ★ build_split / Net / Adam / vr2：所有回归实验的地基
│   ├── _probe*.py               开发期临时探针（.gitignore 忽略）
│   └── results/                 全部日志、CSV、图片（reg/ 下是回归线）
├── pc2l/                      ★ 周期 2 第 11 步：两层 PC（20-16-16-1）
│   ├── two_layer_pc.py          基线：ReLU，625 参数，T=400，lr=3e-3
│   ├── spectral_clip.py         同配置 + 每层 σmax 硬上限 2.0（唯一变量）
│   ├── settle_probe.py          沉降轨迹探针（能量 vs T）
│   ├── replay_7000.py           从 step 7000 检查点确定性回放
│   ├── _report_svg.py           报告用 SVG 曲线
│   ├── README.md                该线的结果与判定
│   └── results/                 log / json / csv / svg / 检查点
├── pc5l/                      ★ 周期 2 尾（指令 14）：五层 PC 的 A/B 消融
│   ├── net5.py                  Net5 + meta_parts + infer(meta=?) + normalise()
│   ├── run5.py                 训练 / 评估 / 沉降记录（argparse 入口）
│   ├── compare5.py             并排报告（A/B 消融 + 两个预注册问题）
│   ├── README.md                该线的结果与判定
│   └── results/                 deep5_{A,B}_T400_s0.* + deep5_report.txt
├── pcx_mre/                   ★ 用 pcx 库复现同一组实验（独立子项目，自带 README）
│   ├── mre_regression.py        pcx 端到端最小验证（20-16-1）
│   ├── repro_five_layer.py      五层 PC 的 pcx 版（指令 14）
│   ├── compare_five_layer.py    torch pc5l vs pcx 并排表
│   ├── pc_*.py                  Meta-PCN / 导数冻结 / T 扫描实验
│   ├── REPORT_*.md              每个实验一份报告，数字可由 JSON 重算
│   ├── _p8_audit.py             重算 364 个数字的审计脚本
│   ├── results/                 运行产物（log / json / csv）
│   └── attic/                   开发期探针，仅存档
├── smgrnn-repro/              SMGrNN 复现（独立子项目，自带 README）
└── archive/                   已废弃设计，仅存档
```

## 环境与安装

- Python 3.12（Windows PowerShell，CPU-only）
- 依赖见 `requirements.txt`（torch + torchvision，无 scikit-learn）

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

MNIST 首次运行会自动下载到 `data/`（已在 `.gitignore` 中忽略）。

## 运行

所有脚本都从**仓库根目录**运行；脚本自己把 `pc/` 加进 `sys.path`：

```powershell
.\.venv\Scripts\python.exe pc\pc_gen.py
.\.venv\Scripts\python.exe pc\check_inpaint_bp.py
.\.venv\Scripts\python.exe pc\reg_pc_sweep.py
```

日志、CSV 与图片写入各自的 `results/`。**终端回显不稳定时以 `.log` / `.json` 文件为准**，
不要相信终端里滚过去的内容。

## 实验线

1. **遮挡补全**：PC 自编码器只在干净图像上训练，测试时 clamp 可见像素、让缺失像素自行 settle；
   与留黑（`bp_zero`）、在 mask 上重训（`bp_masked`）、测试时熵最小化（`bp_tta`）对比。
2. **表征迁移**：合成任务 A（`y=a+c`）上冻结特征后探测未训练任务；H2=32 时 PC≈BP，
   H2=4/8 时该实现的 PC 表征坍缩。
3. **删除信号**：在回归与合成任务上测量单单元删除代价，比较 R²、unique_var、U_flux、
   U_saliency 四种信号与解析预测，并做多种子与容量扫描。
4. **深度扩展**：回归任务上把 PC 从两层推到五层，检验「推理目标」与「学习目标」能否一致
   （`pc2l/`、`pc5l/`）。

## 关键结论（摘要）

- 随机像素遮挡：缺失 50–70% 时补全像素 MSE 比留黑低 43–71%；分类准确率在 keep=0.50 时
  PC3000 `.932` vs 留黑 `.906`，keep=0.30 时 PC 需训练 3000 步（`.680→.842`）才追平 mask 重训 BP。
- 整块遮挡：PC600 在 MLP / kNN / CNN 三个读图器上一致优于留黑（MLP 半图缺失除外），
  但仍低于在该 mask 上重训的 BP（`.896/.801/.909`）。
- 表征迁移：宽瓶颈无差异；窄瓶颈（H2=4/8）下 PC 坍缩，手工 GD / RMS 归一化 / Adam 均未修复。
- 容量-恢复：K=5 时恢复率中位数 BP `.296±.047`、PC+Adam `.242±.181`，随 K 增大回升。
- 删除信号：`U_flux` 是最稳的单元重要性代理（跨种子 Spearman `.92–.95`），
  解析预测 `P_rms`/`P_flux_sq` 与真实删除代价 `R²≈.95–.99`；容量 K 越大，单单元删除代价越可分。
- 下游依赖度（周期 2 第 6 步）：单隐藏层标量输出下 `dep_i ≡ |w_out_i|·mean|y|`，与 `U_flux`
  无关；ρ(dep, ΔR²)=`.048/.383/.307` vs ρ(`U_flux`)=`.907/.952/.974`，判据 ①② 均不通过，
  不进入周期 3。详见 `pc/STEP6_RESULTS.md`。
- **深度扩展（周期 2 第 11 步 + 指令 14）：两层 PC 能到 0.8696 但会崩；五层两种推理目标都失败。
  失败原因不是「深度调不好」，而是「推理目标与学习目标不是同一个泛函」。** 见下一节。

## 深度扩展：两层与五层的结果

### 四个 run 的并排

| run | 结构 / 目标 | test R² 尾段中位 | 收敛 | σmax 乘积 | 判定 |
|---|---|---|---|---|---|
| 两层基线 | 20-16-16-1，ReLU，推理降 E | **0.8532**（best 0.8696 @6700） | 否，**step 7100 崩溃**（R²<-1） | 93.3 | 学得会，但不稳 |
| 两层 + 谱裁剪 2.0 | 同上，每层 σmax≤2 | **0.7266** | 否（-0.0348） | 8.0 | 稳住了，掉 0.13 |
| 五层 A | 20-16-16-16-16-1，tanh，推理降 E | **0.4652** | 否（+0.1412） | 375.1 | 不成立 |
| 五层 B | 同上，推理降 J（meta-PE）+ 方差归一化 | **0.1519** | 是（-0.0018） | 14.2 | 收敛到错误目标 |

五层参数 1169（权重 1104 + 偏置 65），T=400，ilr=0.02，Adam lr=3e-3，batch 128，seed 0，
8000 步；尾段 = 最后 2000 步；崩溃判据 = 非有限 / R²<-1 / max|w|>1e3。A 组 879 s，B 组 607 s。

两层基线的 **0.8532** 是去掉 step 7100 崩溃点后的尾段中位数；JSON 里含崩溃点为 **0.8544**
（中位数对单个异常点不敏感，两者差 0.0012）。`pc5l/compare5.py` 统一用 0.8532 作参照。

### 五条机理（比任何单个 R² 都重要）

1. **沉降后的能量不是泛化指标。** 五层 A 把沉降能量 E 从 0.558 压到 **9.47e-6**（约 5.9e4 倍），
   同一网络的前向 test R² 仍只有 **0.4652**。两层上更极端：同一 batch 上前向 R² 0.8454、
   沉降后读出 R² **0.9999995**。沉降是「钳住 y、让隐状态去凑 y」，不是预测。
   因此**验收只看 `net.forward` 的前向 R²**（`vr2()` 已是纯前向，这一点已核对）。
2. **最小化 J 不等于最小化预测误差。** 五层 B 的 J 从 0.324 单调降到 **3.69e-9**，
   2000 步零次上升，‖r‖/‖δ‖=**7.55e-5**；但同一次沉降里真实能量 E 从 1.005 只降到
   **0.6235 就冻住**，逐层 e 基本不动，前向 R² 停在 0.1519。J=0 是 meta 目标的零流形。
3. **两个目标的驻点方向相反。** 在五层 A 的收敛状态上，E 单调下降（469 次微小上升，
   最坏 6.9e-7），而 J 从 **1.666 涨到 2.481**（1374 次上升，‖r‖/‖δ‖ 从 0 到 7.10）。
   `dE<0` 与 `dJ<0` 在驻点不能同时成立 —— 这正是 B 学不动的根因：
   推理走 J 的方向、权重更新走 E 的规则，两者不一致。
4. **e1 独占误差是驻点条件，不是 bug。** 两层沉降收敛到 `e1=(e2⊙m2)W2` 的驻点，
   e1 占 96%；而 σmax(W2)=8.4、三层 σ 乘积 93.3，使 h1 里 **0.0175 的 RMS 偏移在输出端变成
   O(1)**。五层 A 同形：e1 占 0.916，σ 乘积 375。加深度没有把误差摊开，反而更集中在第一隐层。
5. **归一化只买数值稳定，不买性能。** B 的 σ 乘积 375→14.2、max|w| 1.202→0.614、全程无爆，
   但 R² 只有 0.1519；两层谱裁剪把 σ 压到 2/2/2，R² 却从 0.853 掉到 0.727 且仍不收敛。

### 判定与归因风险

- **指令 14 不成立**：B-A = **-0.3133**（test）、**-0.2941**（train），B 明显更差；
  A 组不收敛且 σ 单调膨胀，B 组精确收敛到错误目标。两条分支都不成立。
- 误差分布：A **单调、最大在第 1 层**（0.916），与两层（e1 占 96%）同形；B 自身目标下形似
  U 形（max 在第 4 层 0.374），但在**同权重的 plain-E 探针**下变成单调、max 在第 5 层（0.425）
  —— U 形是 meta 目标造出来的，不是网络本身的误差结构。
- **归因风险（必须先在周期 3 排除）**：两层用 **ReLU + He（sqrt(2/n)）**，五层用
  **tanh + sqrt(1/n)**。所以「五层崩了」不能直接归因于深度。先跑两个对照：
  两层+tanh+He、五层+ReLU+He。详见 `HANDOFF.md` §8 P0。

## 删除信号实验（周期 1 尾 / 周期 2 前段）

这一线回答：**不看真实删除结果，能否用廉价信号预测「删掉哪个隐藏单元最伤」？**
设置：回归任务（K 个隐藏单元），σ=0.20，K=20，推断 T=200、inf_lr=0.02；
Bayes 误差上限 `R²=0.9575`；3 个种子。真实目标为逐单元删除后的 `ΔR²` / `ΔMSE`。

### 网络与四种信号

- BP 最终 `test R²=0.9274`（3 种子均值 `0.9225±0.0047`）
- PC+Adam `test R²=0.9150`（3 种子均值 `0.9042±0.0044`）
- 四个待比较信号：`R²`（去掉该单元后的线性可解释度）、`unique_var`（独有方差）、
  `U_flux`（流出权重平方×活动）、`U_saliency`（显著性）

### 信号对真实删除代价的预测力（3 种子，Spearman / AUC）

| 信号 | BP | PC+Adam |
|---|---|---|
| `R²` | .408 / .684 | .530 / .791 |
| `unique_var` | .565 / .747 | .069 / .431 |
| `U_flux` | **.922 / .969** | **.954 / .978** |
| `U_saliency` | .928 / .973 | .819 / .893 |

### 解析验证（与真实 ΔMSE 对比，Pearson R²）

| 预测器 | BP | PC+Adam |
|---|---|---|
| `P_exact`（精确二次型） | 1.000 | 1.000 |
| `P_rms` | .9919 | .9927 |
| `P_flux_sq` | .9511 | .9735 |
| `P_sal` | .4344 | .1563 |

结论：`U_flux` 与解析的 `P_flux_sq` 同源，是最便宜且最稳的代理；
`R²` 中等、`unique_var` 在 PC 上几乎失效、`saliency` 最差。

### 容量与恢复

K∈{5,10,20,40}，每档 3 种子：

- K=5：恢复率中位数 BP `.296±.047`、PC+Adam `.242±.181`（PC 出现整组全删的种子，方差极大）
- K=20：BP `.834/.861/.827`、PC+Adam `1.01/.90/.99`
- K=40：BP 中位数≈`.98–1.05`，几乎全部单元都重要
- 重新拟合完整模型（`refit_full_mse`）带来的下降很小（`delta_full≈-0.001…-0.02`），
  说明删除代价主要来自**丢信息**，不是优化不到。

### 冗余与结构删除

- 隐藏层线性冗余度：`R²` 中位数 `.9841`，85.94% 单元 `R²>0.9`；随机高斯对照中位数 `.1266`
- 结构删除测试（高/低/随机三组）：高组 `Δmse=+0.00070`、低组 `+0.000006`、随机 `+0.00033`；
  但三读图器（MLP/kNN/CNN）的准确率变化都在 ±0.001 内 → 单单元删除对分类几乎无影响

### 负结果与限制

- 合成 PC 信号实验**未通过收敛门**（σ=0.4 时 train/test acc≈0.44，活动坍缩），
  因此那部分没有计算四信号，不能当作证据。
- 跨种子的**单元身份**不稳定（按索引的 Spearman≈0，top-5 重叠 0.1–0.4）；
  稳定的是「信号—重要性」的排序关系，不是具体哪个单元。
- 梯度点诊断：BP 收敛后 `C_W1=1.000`、`C_W2≈0.943–0.969`，梯度点偏差 `D≈0.035`，
  说明该实现下 BP 的梯度与 PC 能量梯度在收敛点基本一致。

### 周期 2 · 第 6 步：下游依赖度（否证）

问题：单元重要性的判据是否应是「下游有多依赖它」，而不是「它自己有多活跃」？
计算 `dep_i = Σ_j |w_ij| · mean_activity_j`；对照 `U_flux`、`contrib`、`cost` 与随机置换；
真值为逐单元删除后的 `ΔR²_i`。设置与主回归实验一致（K=20、T=200、ilr=0.02、σ=0.20），
PC+Adam，seed 2026 / 2027 / 2028。

- test R²（3 seed）：`.9150 / .9052 / .9013`，Bayes 上限 `.9573`；无死单元（0/20 低于 1e-3）。
- ρ(dep, ΔR²)：`+.048 / +.383 / +.307`；ρ(`U_flux`, ΔR²)：`+.907 / +.952 / +.974`。
- 结构退化：单隐藏层标量输出下 `dep_i = |w_out_i| · mean|y|`（mean|y| 与 i 无关），
  与 `cost` 排序完全相同（3 seed 残差为 0），`contrib` 也退化成同一排序。
- 判定：①（ρ>0.7）不通过；②（dep > U_flux）不通过，每个 seed 低 0.59 以上；
  ③随机对照通过（`+.002 / +.015 / -0.003`）。

结论：**「下游依赖」这条通道在本设定下未兑现**，不进入周期 3 的判据替换，也不做
`dep + flux` 加权补救。60 行逐单元表、相关矩阵与复现命令见 `pc/STEP6_RESULTS.md`。

## 复现命令

```powershell
cd 'c:/Users/86134/Desktop/code/forget project'

# 周期 1：遮挡补全 / 表征迁移
.\.venv\Scripts\python.exe pc\pc_gen.py
.\.venv\Scripts\python.exe pc\check_inpaint_bp.py
.\.venv\Scripts\python.exe pc\pc_transfer3.py

# 周期 2 前段：删除信号（3 seed）
.\.venv\Scripts\python.exe pc\reg_four_signals.py
.\.venv\Scripts\python.exe pc\analytic_deletion.py

# 周期 2 第 6 步：下游依赖度
.\.venv\Scripts\python.exe pc\step6_dependence.py

# 周期 2 第 11 步：两层基线（约 290 s，可能在 7100 步崩）
.\.venv\Scripts\python.exe pc2l\two_layer_pc.py train
# 同配置 + 谱范数裁剪 2.0（约 320 s）
.\.venv\Scripts\python.exe pc2l\spectral_clip.py

# 指令 14：五层 A / B（A 约 880 s，B 约 610 s）
.\.venv\Scripts\python.exe pc5l\run5.py --group A --seed 0
.\.venv\Scripts\python.exe pc5l\run5.py --group B --seed 0
.\.venv\Scripts\python.exe pc5l\compare5.py
```

产物：`pc2l/results/two_layer_T400_s0.{json,log,csv}`、`pc2l/results/spectral_s0.*`、
`pc5l/results/deep5_<group>_T400_s0.*`，以及两份 `*_report.txt`。

## 说明

- `pc/results/acts.npy`、`pc_ae.pt`、`corr_layer0.npy` 等为可再生成的大文件，已在
  `.gitignore` 中忽略；`data/`（MNIST）与 `.venv/` 同样忽略。
- 开发期临时产物 `pc/_probe*.py`、`pc/_*.txt`、`pc/results/reg/_*.txt`、
  `pc/results/synth/_probe*.log`、`final_out.txt` / `pc_result.txt` 不参与复现，已被忽略。
- 代码与结论仅针对当前实现与超参，不外推到所有 PC 变体。
- 已知坑（`compare5.py` 的三层误标已修、`run5.py` 的收敛窗口已改为相对、meta-PE 梯度尚未做
  有限差分校验等）集中在 `HANDOFF.md` §9，改动相关代码前请先读。

## 上传到 GitHub

```powershell
git add -A
git commit -m "Predictive coding experiments: inpainting, transfer, deletion signals, depth"
git branch -M main
git push -u origin main
```

`smgrnn-repro/` 为独立子项目，自带约 2.5 MB 的日志与专家权重，可单独复现。

## License

未指定。上传前请按需补充 LICENSE。
