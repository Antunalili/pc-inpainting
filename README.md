# forget project: 主动遗忘 / 预测编码实验

在 MNIST 与合成任务上检验**预测编码（Predictive Coding, PC）**能否在推断与学习上替代
反向传播（BP）。项目包含三条实验线：遮挡补全、表征迁移 / 窄瓶颈坍缩、逐单元删除信号。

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
│   ├── _probe*.py               开发期临时探针（已被 .gitignore 忽略）
│   └── results/                 全部日志、CSV、图片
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

仓库已初始化但尚未提交；大文件与临时探针已被忽略，首次提交约 100 余个文本/小图片文件。

## License

未指定。上传前请按需补充 LICENSE。
