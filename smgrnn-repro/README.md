# SMGrNN 复现

对 *arXiv:2512.12713v2*（Sec. III）的独立重写：DQN 专家 → 蒸馏进一个**会自己长节点**的
脉冲式网络（Structure-Modulated GNN, SMGrNN）。没有官方仓库，所有实现细节都来自论文正文
与 Table S3；论文没写的地方在本文件第 5 节逐条列出。

**结论先看 [`RESULTS.md`](RESULTS.md)。** 一句话：机制跑通了，统计行为不对——
插入判据在 `theta_var=0.1` 下约 90% 概率为真，结构停在"高频插-剪"而不是稀疏累积。

## 1. 安装

Python 3.12，CPU 即可。依赖在仓库根的 `requirements.txt`（`torch`、`gymnasium`、
`numpy`、`pandas`、`matplotlib`）。

```powershell
# 在仓库根目录
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. 运行

所有命令都在 `smgrnn-repro/code` 下执行（`smgrnn` 包会被自动找到）。

```powershell
cd smgrnn-repro\code

# 单次运行：训练(或加载)专家 → 蒸馏 → 写 logs/<out>/<Env>_seed<N>/summary.json
..\..\.venv\Scripts\python.exe -m smgrnn.run --env CartPole-v1 --seed 0 `
    --episodes 1000 --out logs/run1 --update-unit step --spm-unit episode

# 只看某一组结果
..\..\.venv\Scripts\python.exe summarize.py --root logs/cycle2/formal

# 力学单测（插入 / 剪枝 / 成熟度门 / 前向形状）
..\..\.venv\Scripts\python.exe test_spm.py

# 验证缓存的专家质量
..\..\.venv\Scripts\python.exe eval_expert.py logs/cycle2/formal/experts/CartPole-v1_seed0.pt
```

批量驱动：`phase_a2.py`（θ × seed，可并行），`run_formal.ps1`（3 环境 × 3 seed 的正式跑）。

专家按 `<out>/experts/<Env>_seed<N>.pt` 缓存；删掉它才会重训。

## 3. 输出

每次运行为一个目录，含三个文件：

| 文件 | 内容 |
|---|---|
| `episodes.csv` | 每集：return、loss、隐节点数、边数 |
| `insertions.csv` | 每次插入：episode、step、src、dst、crit_ratio、寿命 |
| `summary.json` | 配置快照 + 收敛/末段回报 + `insertion_stats`（分散度、churn、存活率、边寿命…） |

`summary.json` 里 `config` 是**运行时真实生效**的超参，重跑前请先核对它。

## 4. 已保留的数据

| 目录 | 内容 |
|---|---|
| `logs/cycle2/formal/` | Acrobot/CartPole × 3 seeds，1000 集，`w_init=0.01`，`spm_unit=episode` |
| `logs/cycle2/step5_pilot_w01/` | CartPole seed0，100 集，`w_init=0.1`，θ∈{0.01,0.05,0.1,0.2,0.5} |
| `logs/cycle2/*_summary.csv` | `summarize.py` 生成的汇总表 |

专家权重 (`*.pt`, 共约 1 MB) 一并保留，避免重跑时重新训练 DQN。

## 5. 论文没写、由本实现假设的量

| 量 | 取值 | 位置 | 风险 |
|---|---|---|---|
| `w_init`（新 relay 边初值） | 0.1 | `config.py` | **高**：0.01 会让边出生即低于剪枝阈值，中位寿命只有 20 步 |
| SPM 编辑口径 | `s=30`，`spm_unit=episode|step` | `config.py` | 中：论文的"30 步"没有明确是 step 还是 episode |
| 专家训练 | DQN MLP[64,64]，150k 步 | `expert.py` | 中：论文未给步数与 ε 衰减 |
| 蒸馏损失 | 线性输出 + MSE | `train.py` | 中：论文未给输出激活与损失 |
| `p_rand` / `rho_rand` / `init_density` | 0.25 / 0.01 / 0.8 | `config.py` | 低 |

## 6. 与论文一致的部分

`T=100`、`lam=0.5`、`theta_var=0.1`、`eta_prune=0.8`、`s=30`、`tau_w=0.1`、
`tau_delta=1e-4`、`K=1`、`max_nodes=256`、Adam `lr=0.01`，与 Table S3 对齐。

## 7. 注意

- 结论只针对**当前实现**与当前超参，不外推到所有 SMGrNN 变体。
- CartPole 在隐藏节点出现前就能打满 500 分，只适合做冒烟测试；
  真正的区分环境是 Acrobot（及此前的 LunarLander，其日志本轮未保留）。
