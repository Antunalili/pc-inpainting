# 预测编码（PC）自动编码器：遮挡补全与表征学习实验报告

> 本文件把 `pc/` 目录下的全部脚本、日志和结论整理成一份可独立阅读、可直接贴到 GitHub 的报告。
> 所有数字均来自 `pc/results/` 下的日志，复现命令见文末。
> 最后更新：2026-12-02

---

## 0. 一句话结论

在 MNIST 上，一个**只用干净图像训练、测试时靠能量下降填补缺失像素**的 PC 自编码器（Predictive Coding Autoencoder）：

1. **随机像素遮挡**：50–70% 像素缺失时，补全像素 MSE 比留黑低 43–71%，但分类准确率只在 keep=0.50 时略高于留黑（PC3000 .932 vs .906）；要追上「在该 mask 上重训的 BP」需要把训练步数从 600 提到 3000（keep=0.30 即缺失70%：0.680→0.842；keep=0.50 即缺失50%：0.916→0.932）。
2. **整块遮挡**：在 3 个独立读图器（MLP / 零训练 kNN / CNN）上，PC600 **一致优于留黑**（唯一例外是 MLP 在半图缺失时）；但远低于在该 mask 上重训的 BP（0.896/0.801/0.909）。
3. **表征学习**：宽瓶颈（H2=32）下 PC 与 BP 无差异；**窄瓶颈（H2=4/8）下 PC 表征坍缩**，手工 GD、RMS 归一化、Adam、增大步数/推理步数都未能修复。
4. 早前「PC 补全不如留黑」的结论**不成立**，它只是单个 MLP 读图器在半图缺失下的异常值，已被 kNN/CNN 推翻。

---

## 1. 项目背景与问题

预测编码（PC）的核心主张是：神经网络可以用**局部预测误差**驱动学习与推断，而不必通过全局反向传播（BP）。本项目一共检验三条主张：

| 序号 | 主张 | 对应实验 |
|---|---|---|
| Q1 | PC 能像自编码器一样重建输入 | `pc_gen.py` |
| Q2 | 测试时 clamp 可见像素、让缺失像素「自己 settle」，能否补全遮挡 | `pc_inpaint.py`、`check_inpaint*.py` |
| Q3 | PC 学到的表征能否迁移到没被训练过的任务 | `pc_transfer3.py`、`pc_adam.py`、`pc_tune_narrow.py` |

关键设计原则：**PC 自编码器只在干净图像上训练一次，测试时不做任何梯度更新、不做 masked 重训**。所有「补全」都是推断（inference），不是学习。

---

## 2. 环境与数据

- Python + PyTorch（实测 `torch 2.15.0+cpu`、`torchvision 0.29.2+cpu`）
- 无 `scikit-learn`；kNN/CNN 读图器均用纯 PyTorch 实现
- 数据：MNIST，已放在项目根目录 `data/`，`download=False`
- 平台：Windows PowerShell；终端回显不稳定时以日志文件为准
- 所有脚本依赖同目录模块（`from pc_gen import ...`），**请在 `pc/` 目录下运行**

---

## 3. 文件清单

### 3.1 核心模型与入口

| 文件 | 作用 |
|---|---|
| `pc_gen.py` | 定义 `PCAutoencoder`（784→256→784，sigmoid 输出）与 MNIST 加载。训练 600 步，记录重建 MSE，输出 `mnist_recon.png`。**所有其他脚本的模型与超参都从这里来。** |
| `pc_inpaint.py` | 遮挡补全的核心推断函数 `infer_masked`：clamp 可见像素，对隐藏层做 T 步能量下降，缺失像素取网络预测。同时含 demo（随机像素 keep=0.30/0.50）与可视化。 |
| `show_ascii.py` | 把 `mnist_recon.png` 转成 ASCII，便于终端查看。 |

### 3.2 遮挡补全实验（Q2）

| 文件 | 作用 |
|---|---|
| `check_inpaint.py` | 第一个定量实验：普通 BP 分类器读「留黑」vs「PC 补全」，随机像素 keep=0.30/0.50（缺失 70%/50%）。 |
| `check_inpaint_bp.py` | **公平对比主脚本**：同一分类器架构下比较 `bp_zero / bp_masked / bp_tta / pc600 / pc3000`。定义了 `train_clf`、`acc_of`、`tta_fill`，被后续脚本复用。 |
| `check_inpaint_long.py` | 把 PC 训练步数从 600 提到 3000，单独验证「是不是欠训练」。 |
| `t_sweep.py` | 固定网络与 mask，只改测试时 settle 步数 T=30/60/120/240，验证「是不是没收敛」。 |
| `check_inpaint_block.py` | **整块遮挡**：center10 / center14 / right_half，3 折 × 500 图，比较 5 种方案。 |
| `check_inpaint_block_readers.py` | **独立读图器复核**：用 MLP / 零训练 kNN / 新种子 CNN 重新给同一批补全图打分，检验「结论是否只是读图器的偏好」。 |
| `results/check_inpaint_conv.log` | 卷积 AE 基线日志（`conv_clean / conv_rand / conv_kind`）。**对应脚本不在仓库中**，见「已知问题」。 |

### 3.3 表征迁移实验（Q3）

| 文件 | 作用 |
|---|---|
| `pc_transfer3.py` | **表征迁移主脚本**：合成任务 A（y=a+c，7 类），冻结特征后探测 A 未确定的任务（`cmp` 大小关系、`prod3` 乘积模 3、`sum` 作为天花板）。瓶颈宽度 H2∈{4,8,32}，线性与 MLP 两种探测头。 |
| `pc_adam.py` | 用与 BP 相同的 Adam 优化器训练 PC（唯一区别是梯度来源：局部误差 vs 全局反传），排除「手工 GD 拖后腿」。 |
| `pc_tune_narrow.py` | 对窄瓶颈 H2=4/8 做超参网格（lr_w、inf_lr、T、clip、steps），尝试把 PC 的 A 任务准确率调上来。 |

### 3.4 结果文件

`results/` 下按实验分日志与图片：

- 日志：`pc_gen.log`、`pc_inpaint.log`、`check_inpaint.log`、`check_inpaint_bp.log`、`check_inpaint_long.log`、`t_sweep.log`、`check_inpaint_block.log`、`check_inpaint_block_readers.log`、`check_inpaint_conv.log`、`pc3.log`、`pc_tune_narrow.log`、`pc_adam_test*.log`、`pc_diag_narrow.log`、`pc_fix_narrow.log`
- 图：`mnist_recon.png`、`inpaint_*.png`、`compare_bp_pc_*.png`、`block_*.png`、`conv_*.png`
- `final_out.txt`、`pc_result.txt` 是终端重定向产生的 UTF-16 残片，**不含有效结果，可忽略/删除**。

---

## 4. 机制说明（看懂表格需要）

### 4.1 PC 自编码器

- 结构：输入 784 → 隐藏 256（ReLU）→ 重建 784（sigmoid）
- 推断：固定输入 `x`，反复更新隐藏活动 `r1`，使能量（各层预测误差平方和）下降：
  `r1 ← r1 − 2·lr·(e1 − (e2 ⊙ r2(1−r2)) W2)`
- 学习：权重只沿局部预测误差方向更新，不反传穿过整个图：
  `W1 ← W1 + 2·(d1ᵀx)/N`，`W2 ← W2 + 2·(d2ᵀr1)/N`

### 4.2 遮挡推断 `infer_masked`

- `mask=1` 可见，`mask=0` 缺失
- 可见像素被 clamp 在输入层；缺失像素**不参与误差**（`e2 = (x−r2)·mask`）
- 推断结束后，缺失位置取 `r2` 的预测：`completion = visible + r2·(1−mask)`
- **没有测试时梯度、没有 masked 重训**

### 4.3 四种对比方案

| 名称 | 做法 | 额外代价 |
|---|---|---|
| `bp_zero` / `visible` | 普通 BP 分类器，缺失像素留 0 | 0 |
| `bp_masked` | 在该种 mask 上**重训**的 BP 分类器 | 额外训练 |
| `bp_tta` | 普通 BP + 测试时对缺失像素做**熵最小化**梯度下降（无标签） | 每图约 2 ms |
| `pc600` / `pc3000` | PC 自编码器 clamp 可见像素后 settle | 0（训练一次性） |

### 4.4 三个读图器

| 列名 | 是什么 | 训练 | 干净准确率 |
|---|---|---|---|
| `mlp` | 784→256→10 全连接 | 自训 | 0.968（500 张） |
| `knn5` | 5-近邻，像素欧氏距离投票 | **零训练** | 0.922（500 张） |
| `cnn` | 2 层卷积 + 全连接 | 自训（新种子） | 0.986（500 张） |

三个读图器用来区分「补全真的有用」和「某个读图器偏爱某种模糊」。

---

## 5. 详细实验流程

### 5.1 基础重建（Q1）

命令：`python pc_gen.py`

- 600 步、batch 64、Adam lr=1e-3、T=12、inf_lr=0.10
- 结果：`train_mse=0.0060`，`test_mse=0.0059`，8 张测试图重建见 `mnist_recon.png`
- 结论：PC 自编码器能稳定重建 MNIST，作为后续补全的生成器是合格的。

### 5.2 随机像素遮挡（初版）

命令：`python pc_inpaint.py` / `python check_inpaint.py`

- 随机保留 30% / 50% 像素（即缺失 70% / 50%），洞是散点
- `pc_inpaint.log`（8 张示例）：缺失像素 MSE 0.0448 vs 留黑 0.1006（keep=0.30），0.0296 vs 0.0970（keep=0.50）
- `check_inpaint.log`（300 张）：

| keep | acc_visible | acc_completion | miss_mse | zero_mse |
|---|---|---|---|---|
| 0.30 | 0.8400 | 0.6667 | 0.0435 | 0.1025 |
| 0.50 | 0.9300 | 0.9300 | 0.0297 | 0.1027 |

- 初步信号：keep=0.30（缺失 70%）时补全反而**掉点**（0.84→0.67）；keep=0.50（缺失 50%）时持平。

### 5.3 公平 BP 对比（含 3000 步与 TTA）

命令：`python check_inpaint_bp.py`

- 分类器：784→256→10，2 epochs，Adam 1e-3，干净准确率 **0.9455（2000 张）**
- round-trip 控制（0% 缺失）：`pc600` 与 `pc3000` 均为 **0.9680**、MSE≈0
- 结果（500 张）：

| keep | bp_zero | bp_masked | bp_tta | pc600 | pc3000 | mse_zero | mse_tta | mse_pc600 | mse_pc3000 |
|---|---|---|---|---|---|---|---|---|---|
| 0.30 | 0.8280 | **0.8620** | 0.7960 | 0.6800 | 0.8420 | 0.1028 | 0.1768 | 0.0435 | 0.0588 |
| 0.50 | 0.9060 | 0.9240 | 0.9080 | 0.9160 | **0.9320** | 0.1029 | 0.1802 | 0.0300 | 0.0440 |

- `bp_tta` 约 1.7–1.8 ms/图；PC 额外代价为 0
- 要点：PC 的 MSE 明显更低，但准确率并不总是更高；`bp_tta` 把 MSE 弄得更差却基本不掉点，说明「MSE 低」不等于「更可识别」。

### 5.4 是欠训练还是没收敛？

- `check_inpaint_long.py`：3000 步 → round-trip 0.9680；keep=0.30 补全 0.8420（MSE 0.0588），keep=0.50 补全 0.9320（MSE 0.0440）
- `t_sweep.py`：T=30/60/120/240 的结果**完全相同**（keep=0.30：0.6800/MSE 0.0435；keep=0.50：0.9160/MSE 0.0300）

结论：T=30 已收敛，加 settle 步数无用；**keep=0.30（缺失 70%）的短板是训练步数（600→3000 有明显提升），不是推断步数**。

### 5.5 整块遮挡（关键实验）

命令：`python check_inpaint_block.py`

三种 mask（每张图同一位置）：

| 名称 | 挖掉 | 缺失比例 |
|---|---|---|
| `center10` | 正中 10×10 | 100/784 = 12.8% |
| `center14` | 正中 14×14 | 196/784 = 25.0% |
| `right_half` | 第 14–27 列 | 392/784 = 50.0% |

先各训练一个 `bp_masked`（知道精确 mask 形状），再在 3 折 × 500 图上评估（mean±std）：

| 遮挡 | bp_zero | bp_masked | bp_tta | pc600 | pc3000 |
|---|---|---|---|---|---|
| center10 | .387±.027 | **.896±.005** | .391±.024 | .489±.038 | .422±.026 |
| center14 | .287±.019 | **.801±.016** | .285±.017 | .347±.022 | .301±.020 |
| right_half | .599±.035 | **.909±.003** | .593±.034 | .532±.050 | .573±.041 |

缺失像素 MSE：

| 遮挡 | 零填充 | bp_tta | pc600 | pc3000 |
|---|---|---|---|---|
| center10 | .3190 | .3394 | .2475 | .2898 |
| center14 | .2824 | .3160 | .2162 | .2579 |
| right_half | .1151 | .2106 | .0856 | .1052 |

> 注意：`bp_zero`/`bp_tta` 在中块遮挡只有 0.39/0.29，不是「BP 没信息」，而是单隐层 MLP 看到中央黑块属于分布外，结构被读错。这两列度量的是读图器脆弱性。

### 5.6 换读图器复核（关键修正）

命令：`python check_inpaint_block_readers.py`

**先做偏袒检验**：同一批 500 张，比较「干净图」与「0% 缺失 round-trip」的准确率：

| reader | clean(500) | roundtrip(500) | delta |
|---|---|---|---|
| mlp | 0.9680 | 0.9680 | +0.0000 |
| knn5 | 0.9220 | 0.9220 | +0.0000 |
| cnn | 0.9860 | 0.9860 | +0.0000 |

> 早前写的「0.968 > 0.9455，说明读图器偏袒 PC」是**错的**：那是拿 500 张的 round-trip 比 2000 张的 clean，样本量不同。同批 500 张上偏袒为 **0**。

三个读图器重评（同折同种子；`visible` 即零填充）：

| 遮挡 | 候选 | mlp | knn5（零训练） | cnn（新种子） |
|---|---|---|---|---|
| center10 12.8% | visible | .387 | .628 | .610 |
| | bp_tta | .391 | .633 | .498 |
| | pc600 | **.489** | **.699** | **.709** |
| | pc3000 | .422 | .653 | .647 |
| center14 25.0% | visible | .287 | .245 | .283 |
| | bp_tta | .285 | .358 | .285 |
| | pc600 | **.347** | **.307** | **.349** |
| | pc3000 | .301 | .255 | .303 |
| right_half 50.0% | visible | .599 | .499 | .775 |
| | bp_tta | .593 | .692 | .593 |
| | pc600 | .532 | **.684** | **.813** |
| | pc3000 | .573 | .549 | .794 |

要点：

- `pc600 − visible` 在 center10 与 center14 上三个读图器**一致为正**。
- right_half 上只有 MLP 为负（−6.7），kNN +18.5、CNN +3.8 → **「PC 补全不如留黑」只在 MLP 上成立**。
- `bp_tta` 对 CNN 在 center10 掉 11 点、right_half 掉 18 点：TTA 的目标函数就是拿 MLP 当分类器优化的，换读图器即暴露过拟合。
- `bp_masked` 仍是 .896/.801/.909，但它是在该 mask 上重训的 MLP，第三方读图器无法重评。

### 5.7 卷积 AE 基线（日志存在，脚本缺失）

`results/check_inpaint_conv.log` 记录了同架构卷积自编码器在三种训练条件下的补全：

| 遮挡 | zero | conv_clean | conv_rand | conv_kind | pc600 | pc3000 |
|---|---|---|---|---|---|---|
| center10 | .387 | .404 | .471 | **.881** | .489 | .422 |
| center14 | .287 | .289 | .284 | **.783** | .347 | .301 |
| right_half | .599 | .623 | .673 | **.891** | .532 | .573 |

缺失像素 MSE：`conv_kind` 为 .0780 / .0859 / .0366，远低于 PC 的 .2475 / .2162 / .0856。

- `conv_clean`：只在干净图上训练；`conv_rand`：随机 50% 像素洞；`conv_kind`：在**该种精确 mask** 上训练
- 结论：**真正的条件生成基线（conv_kind）在整块遮挡上大幅领先 PC**，与 `bp_masked` 量级相当。
- ⚠️ 该实验的脚本未保存在仓库中（`grep conv_kind` 无结果），只有日志。日志里的读图器也未注明；按列名推测与 MLP 同一套评估。若要把这条写进论文，必须补回脚本并明确读图器。

### 5.8 表征迁移（Q3）

命令：`python pc_transfer3.py`

合成任务：输入 = one-hot(a) ⊕ one-hot(b) ⊕ one-hot(c)，12 维 + 噪声；任务 A：`y = a + c`（7 类）。冻结倒数第二层后探测：

- `cmp = (a > c)`：A 未确定的顺序信息（2 类）
- `prod3 = (a·c) % 3`：A 未确定的乘法结构（3 类）
- `sum = a + c`：与 A 相同，作天花板检验

结果（`pc3.log`，3 种子均值）：

| H2 | 模型 | A_acc | cmp lin/mlp | prod3 lin/mlp | sum lin/mlp |
|---|---|---|---|---|---|
| 4 | bp | 0.999 | 0.610/0.715 | 0.864/0.944 | 0.998/0.999 |
| 4 | pc | 0.314 | 0.749/0.764 | 0.761/0.785 | 0.365/0.398 |
| 8 | bp | 1.000 | 0.691/0.953 | 0.996/1.000 | 1.000/1.000 |
| 8 | pc | 0.471 | 0.663/0.719 | 0.757/0.798 | 0.566/0.586 |
| 32 | bp | 1.000 | 0.996/1.000 | 1.000/1.000 | 1.000/1.000 |
| 32 | pc | 0.998 | 0.990/1.000 | 0.996/1.000 | 1.000/1.000 |

- 宽瓶颈 H2=32：PC 与 BP 全面持平，**无差异**。
- 窄瓶颈 H2=4/8：PC 的 A 任务本身就没学会（0.31/0.47），表征坍缩（`pc_diag_narrow.log`：r2 激活率 0.59→0.20、norm→0）
- 修复尝试全部失败：
  - `pc_adam.py`（同 Adam）：H2=4 最好 0.255，H2=8 最好 0.643
  - `pc_tune_narrow.py`（网格搜索）：H2=4 最好 0.377，H2=8 最好 0.513，远低于 BP 的 ~1.0
  - `pc_fix_narrow.log`（RMS 归一化）：H2=4/8 直接全死（active=0，A≈0.255 即多数类）
- 早期 `pc_transfer2.result.txt`：任务 B 与 A 同源 + 32 维宽瓶颈 → BP 0.982±0.015 vs PC 0.983±0.011，**无有意义差异**（该结论仍是「全顶天花板」）

---

## 6. 结论汇总

### 6.1 站得住的结论

1. **PC 自编码器可以零额外训练补全遮挡**，且缺失像素 MSE 稳定低于零填充（随机 keep=0.30：0.0435 vs 0.1028；整块 center10：0.2475 vs 0.3190）。
2. **MSE 与可识别性脱钩**：PC 把洞「抹平」而非「补出笔画」，MSE 明显下降（整块遮挡 9–26%，随机像素 43–71%）但准确率提升有限；`bp_tta` 则相反（MSE 变差、准确率不掉）。
3. **整块遮挡下，PC600 在 center10/center14 上三个读图器一致优于留黑；在 right_half 上 3 个中有 2 个（kNN、CNN）优于留黑**。早前的「不如留黑」只是 MLP 异常值。
4. **但 PC 远不如在该 mask 上重训的模型**：`bp_masked` 0.896/0.801/0.909，卷积 AE `conv_kind` 0.881/0.783/0.891。
5. **PC3000 对随机像素遮挡有效**（keep=0.30：0.680→0.842；keep=0.50：0.916→0.932），但对整块遮挡无稳定收益，甚至常不如 PC600。
6. **settle 步数 T 在 30 已饱和**，加 T 无用；短板在训练，不在推断。
7. **宽瓶颈下 PC 表征与 BP 等价**；**窄瓶颈下 PC 表征坍缩**，且现有调参/优化器改动都修不好——结论限定于「该实现 + 该容量约束」。

### 6.2 被推翻/作废的结论

| 旧说法 | 为什么错 | 更正 |
|---|---|---|
| 「PC 补全连留黑都不如」 | 只在 MLP 读图器的 right_half 上成立 | kNN +18.5、CNN +3.8，均判 PC 胜 |
| 「0.968 > 0.9455 说明读图器偏袒 PC」 | 500 张 vs 2000 张，样本不同 | 同批 500 张偏袒 delta = 0 |
| 「PC3000 全面优于 PC600」 | 只在随机像素遮挡成立 | 整块遮挡下 PC600 常更好 |
| 「窄瓶颈 PC 只是没调好」 | Adam / 网格 / RMS 全试过 | 该实现下是结构性坍缩 |

### 6.3 一句话给 README

> PC 自编码器能在**零额外训练**下把遮挡补到「比留黑好」，但补不到「能骗过重训模型」的程度；它的价值在 MSE/重建，不在分类可识别性。整块遮挡与窄瓶颈是两个明确的失败边界。

---

## 7. 局限与已知问题

1. **`bp_masked` 只有 MLP 视角**：它是在 mask 上重训的分类器，第三方读图器无法重评，所以「重训更强」目前是单源证据。
2. **卷积 AE 基线脚本缺失**：`check_inpaint_conv.log` 有结果但无源码，且未注明读图器，暂不能作为可复现证据。
3. **读图器与数据规模**：主表用 3 折 × 500 张；round-trip 控制只用前 500 张。跨数据集（Fashion-MNIST / CIFAR）未验证。
4. **PC 实现限制**：单隐层 256、sigmoid 输出、无卷积；结论不能外推到卷积 PC 或更深网络。
5. **`final_out.txt` / `pc_result.txt` 是 UTF-16 终端残片**，无有效内容，建议删除。
6. **复现目录**：脚本互相 import，必须从 `pc/` 运行，否则 `ModuleNotFoundError`。

---

## 8. 下一步（按优先级）

1. **补回卷积 AE 脚本并统一读图器**：用同一个 `conv_kind` 生成补全图，再用 mlp/knn5/cnn 三读图器同时打分，把「重训更强」从单源变成三方证据。
2. **给 `bp_masked` 换可重评的基线**：用「在 mask 上重训的卷积 AE」替代「重训 MLP」，让第三方读图器也能评。
3. **测 PC 的生成质量而非分类**：FID / 像素 MSE / 结构相似度，避免用分类准确率评价生成器。
4. **窄瓶颈深挖**：确认是「PC 动力学」还是「该实现的初始化/激活」导致坍缩（换 leaky ReLU、layernorm、卷积 PC）。

---

## 9. 复现命令

```powershell
cd 'c:\Users\86134\Desktop\code\forget project\pc'

# Q1 基础重建
..\.venv\Scripts\python.exe pc_gen.py

# Q2 随机像素遮挡 demo 与定量
..\.venv\Scripts\python.exe pc_inpaint.py
..\.venv\Scripts\python.exe check_inpaint.py
..\.venv\Scripts\python.exe check_inpaint_bp.py
..\.venv\Scripts\python.exe check_inpaint_long.py
..\.venv\Scripts\python.exe t_sweep.py

# Q2 整块遮挡 + 独立读图器
..\.venv\Scripts\python.exe check_inpaint_block.py
..\.venv\Scripts\python.exe check_inpaint_block_readers.py

# Q3 表征迁移
..\.venv\Scripts\python.exe pc_transfer3.py
..\.venv\Scripts\python.exe pc_adam.py
..\.venv\Scripts\python.exe pc_tune_narrow.py
```

所有日志写入 `pc/results/`；终端回显不稳定时直接读对应 `.log`。

---

## 10. 结果速查

| 实验 | 日志 | 关键数字 |
|---|---|---|
| 重建 | `pc_gen.log` | test_mse 0.0059 |
| 随机遮挡 | `check_inpaint_bp.log` | keep=0.30: zero .828 / masked .862 / pc600 .680 / pc3000 .842 |
| 训练步数 | `check_inpaint_long.log` | pc3000 keep=0.30 .842，keep=0.50 .932 |
| settle 步数 | `t_sweep.log` | T=30..240 完全相同 |
| 整块遮挡 | `check_inpaint_block.log` | masked .896/.801/.909 |
| 独立读图器 | `check_inpaint_block_readers.log` | pc600 三读图器多数胜 zero |
| 卷积 AE | `check_inpaint_conv.log` | conv_kind .881/.783/.891 |
| 表征迁移 | `pc3.log` | H2=32 持平；H2=4/8 坍缩 |
| 窄瓶颈调参 | `pc_tune_narrow.log` | H2=4 .377 / H2=8 .513 |
