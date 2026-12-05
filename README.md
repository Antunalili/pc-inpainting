# forget project: 主动遗忘 / 预测编码实验

在 MNIST 与合成任务上检验**预测编码（Predictive Coding, PC）**能否在推断与学习上替代
反向传播（BP）。主项目包含三条实验线：遮挡补全、表征迁移 / 窄瓶颈坍缩、逐单元删除信号；
另有一个独立的**结构生长网络（SMGrNN）**复现子项目，见 `smgrnn-repro/`。

> 详细报告见 `pc/PC_EXPERIMENTS.md`；所有数字都可在 `pc/results/` 的日志与 CSV 中核对。

## 目录结构

```
forget project/
├── README.md
├── requirements.txt
├── forgetting/                主动遗忘线（项目原始主题）
│   ├── feasibility.py           核心可行性实验
│   ├── sweep.py                 多种子鲁棒性检查
│   └── sweep_result.txt         结果
├── pc/                        预测编码 vs 反传线
│   ├── PC_EXPERIMENTS.md        总报告：文件说明 / 流程 / 结论
│   ├── pc_gen.py                共享模型：PC 自编码器 + MNIST 加载
│   ├── pc_inpaint.py            遮挡补全推断 infer_masked + demo
│   ├── show_ascii.py            重建图转 ASCII
│   ├── check_inpaint.py         首个随机像素遮挡实验
│   ├── check_inpaint_bp.py      公平对比主脚本（bp_zero/masked/tta/pc）
│   ├── check_inpaint_long.py    PC 训练步数 600→3000 对照
│   ├── check_inpaint_block.py   整块遮挡（center10/14/right_half）
│   ├── check_inpaint_block_readers.py  MLP / kNN / CNN 三读图器复核
│   ├── t_sweep.py               测试时 settle 步数 T 的扫描
│   ├── pc_transfer3.py          表征迁移主线（H2 ∈ {4,8,32}）
│   ├── pc_adam.py               与 BP 同优化器的公平训练版 PC
│   ├── pc_tune_narrow.py        窄瓶颈调参
│   ├── reg_pc_sweep.py          回归任务：T_train 扫描 + BP 参照
│   ├── reg_pc_t_sweep.py        PC 推理步数 T 的回归扫描
│   ├── reg_bayes_ceiling.py     回归任务的 Bayes 误差上限
│   ├── reg_four_signals.py      四种逐单元删除信号
│   ├── analytic_deletion.py     删除效应的解析验证
│   ├── seed_robustness.py       多种子鲁棒性
│   ├── grad_point_diagnostic.py 梯度点偏差诊断
│   ├── synth_pc_signals.py      合成数据上的信号基准
│   ├── redundancy_step1.py      单元冗余度测量
│   ├── redundancy_test_a.py     结构删除 vs 冗余度
│   ├── capacity_sweep.py        隐藏单元数 K 的容量扫描
│   ├── recovery_analysis.py     容量-恢复曲线分析
│   ├── recovery_hist.py         恢复率分布图
│   ├── pc_adam_probe.py         探索性：PC+Adam 小实验
│   ├── reg_pc_lr_probe.py       探索性：PC 学习率小实验
│   ├── step6_dependence.py      周期 2 第 6 步：下游依赖度 vs 删除代价（仅观测）
│   ├── _probe*.py               开发期临时探针（已被 .gitignore 忽略）
│   └── results/                 全部日志、CSV、图片
├── smgrnn-repro/               SMGrNN 复现：代码、结果、结论（见其 README）
└── archive/                   已废弃设计，仅存档
```

## 环境与安装

- Python 3.12（Windows PowerShell，CPU-only）
- 依赖见 `requirements.txt`

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

MNIST 首次运行会自动下载到 `data/`（已在 `.gitignore` 中忽略）。

## 运行

所有脚本都从**仓库根目录**按 `pc\xxx.py` 运行，Python 会自动把 `pc/` 加入 `sys.path`：

```powershell
.\.venv\Scripts\python.exe pc\pc_gen.py
.\.venv\Scripts\python.exe pc\check_inpaint_bp.py
.\.venv\Scripts\python.exe pc\reg_pc_sweep.py
```

日志、CSV 与图片写入 `pc/results/`。终端回显不稳定时直接读对应 `.log`。

## 实验线

1. **遮挡补全**：PC 自编码器只在干净图像上训练，测试时 clamp 可见像素、让缺失像素自行 settle；
    与留黑（`bp_zero`）、在 mask 上重训（`bp_masked`）、测试时熵最小化（`bp_tta`）对比。
2. **表征迁移**：合成任务 A（`y=a+c`）上冻结特征后探测未训练任务；H2=32 时 PC≈BP，
    H2=4/8 时该实现的 PC 表征坍缩。
3. **删除信号**：在回归与合成任务上测量单单元删除代价，比较 R²、unique_var、U_flux、
    U_saliency 四种信号与解析预测，并做多种子与容量扫描。

## 关键结论（摘要）

- 随机像素遮挡：缺失 50–70% 时补全像素 MSE 比留黑低 43–71%；分类准确率在 keep=0.50 时
  PC3000 `.932` vs 留黑 `.906`，keep=0.30 时 PC 需训练 3000 步（`.680→.842`）才追平 mask 重训 BP。
- 整块遮挡：PC600 在 MLP / kNN / CNN 三个读图器上一致优于留黑（MLP 半图缺失除外），
  但仍低于在该 mask 上重训的 BP（`.896/.801/.909`）。
- 表征迁移：宽瓶颈无差异；窄瓶颈（H2=4/8）下 PC 坍缩，手工 GD / RMS 归一化 / Adam 均未修复。
- 容量-恢复：K=5 时恢复率中位数 BP `.296±.047`、PC+Adam `.242±.181`，随 K 增大回升。
- 删除信号（后续回归实验）：`U_flux` 是最稳的单元重要性代理（跨种子 Spearman `.92–.95`），
  解析预测 `P_rms`/`P_flux_sq` 与真实删除代价 `R²≈.95–.99`；容量 K 越大，单单元删除代价越可分。
- 下游依赖度（周期 2 第 6 步）：单隐藏层标量输出下 `dep_i ≡ |w_out_i|·mean|y|`，与 `U_flux`
  无关；ρ(dep, ΔR²)=`.048/.383/.307` vs ρ(`U_flux`)=`.907/.952/.974`，判据 ①② 均不通过，
  不进入周期 3。详见 `pc/STEP6_RESULTS.md`。

## 删除信号实验（后续补充）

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

### 一句话给 README

> 在回归任务上，「删哪个单元最伤」可以由 `U_flux`/`P_flux_sq` 这类廉价信号可靠排序
> （Spearman≈.95），但单单元删除对分类准确率几乎无影响（高冗余）；低容量时个体差异
> 噪声大，必须 K 足够大才可分。合成 PC 信号实验因未收敛，暂不作为结论。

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

## 说明

- `pc/results/acts.npy`、`pc_ae.pt`、`corr_layer0.npy` 等为可再生成的大文件，已在 `.gitignore` 中忽略。
- `pc/_probe*.py`、`pc/_nl_probe.txt`、`pc/results/synth/_probe*.log` 与 `final_out.txt` / `pc_result.txt` 是开发期临时产物，不参与复现。
- 代码与结论仅针对当前实现与超参，不外推到所有 PC 变体。

## 上传到 GitHub

```powershell
git add -A
git commit -m "Predictive coding experiments: inpainting, transfer, deletion signals"
git branch -M main
git remote add origin https://github.com/<your-name>/<your-repo>.git
git push -u origin main
```

仓库已有提交；大文件与临时探针已被忽略。`smgrnn-repro/` 为独立子项目，自带
约 2.5 MB 的日志与专家权重，可单独复现。

## License

未指定。上传前请按需补充 LICENSE。
