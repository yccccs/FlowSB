# FlowSB V3 验收与短试验

> 本文记录 `flowsb-v3.0.0` 历史试验。原始体数据存在模态间缩放偏移，旧分数不可用于配准 PNG 的阈值标定。当前结果见[配准数据复测](V3_REGISTERED.md)。

2026-12-16。代码检查点 `7cfd2dab`，真实预训练复测 `91488650`。本地未启动真实数据上的完整 V3 训练。合成数据指标只检查接口，单张真实路径只检查保存，均不用于评价生成质量。

## 检查结果

| 项目 | 实际执行结果 |
|---|---|
| 原 V2 | 改造前 33 项通过。最终全套回归中这 33 项仍通过，包含 V2 构造的检查点推理和续训。没有本地 V2 正式实验权重重放。 |
| 全套 | 55 项通过，含新增 22 项，退出码 0，[完整日志](v3/unittest.log)。语法编译和 Git diff 空白检查通过。 |
| CPU 双进程 Gloo | 线性 VJP + 普通反传的梯度和一次 Adam 更新相对逐 rank 参考最大绝对差均为 0。局部 E 与其平均梯度对照通过。微型真实模块完成镜像迭代、预训练、冻结和解冻、存取、验证及空分片。 |
| 单卡 RTX 4050 Laptop 6 GB | 缩小网络 FP32 成功更新 G/D/E 各 9 次、DC 4 次，无跳步。固定噪声主反重放最大误差 0。连续 9 步与 6+3 恢复的模型参数最大差 0，优化器、FIFO、RNG、游标、best 一致。[逐步证据](v3/gpu.json) |
| 同机 FP16 | 9 次尝试，G 成功 6 次、D 7 次、E 5 次、DC 4 次。G 溢出跳过 3 次，最终 scale 8192。机制能运行，稳定性验收未通过。 |
| 默认宽度单 G | 11,868,289 参数。真实 val A 单张 256²、未训练随机初始化、5 次调用，潜噪声 [1,256,64,64]，每次输出 [1,1,256,256]，单向推理峰值已分配 219.15 MiB。仅检查状态导出。 |
| 多卡硬件 | 本机只有一块 GPU，Windows wheel 无 NCCL。双 GPU、4/8 GPU、V100、多节点、BF16、跨卡数迁移均未在对应硬件实测。 |

环境为 Windows，Python 3.8.20，PyTorch 1.9.0+cu111，cuDNN 8005，驱动 560.94，SM 8.9。wheel 列出的最高 sm 为 86，未列 89，实际卷积、生成器和反传可执行。NumPy 1.24.4，SciPy 1.10.1，scikit-image 0.21.0，Pillow 10.4.0，matplotlib 3.7.5。导出原始卷另用已有 syndiff 环境的 nibabel 5.2.1。未安装新包。不能据此推定其他 RTX wheel 或 V100 已兼容。

### 验收项与证据

- A 类见 [test_v3_math](../tests/test_v3_math.py) 和 [test_v3_stages](../tests/test_v3_stages.py)。覆盖两个参数组、时间和 ε 响应、固定 z 切断输入、空间头梯度、均匀网格 N=2/4/5、反向置换、末步无额外预测、历史无梯度、共享噪声、满队列事务和在线负值。实现阶段用缩小网络逐步启用 B2–B6 目标。B0/B1 原 UNSB 的完整复现及质量消融留待远端，未在 V3 恢复旧模型工厂。
- GPU 单独抽取 200,000 个桥样本，X=1、端点=3、N=5、i=1、τ=.2。理论均值/方差为 1.5/.03，实测 1.500277/.029949。对 9 份历史及 10 份先验、d=1,048,576 的同一组随机张量，在线梯度与 10 倍完整 U 对当前样本的梯度相对 L2 误差 2.78×10⁻⁷。在线值 .00012213，完整值 −.00007385。见 [gpu.json](v3/gpu.json)。
- B 类见 [test_v3_gradients](../tests/test_v3_gradients.py)。逐项检查内部点与末步的梯度归属、双侧不同权重和补偿、方向符号、循环双参数 VJP、E 和辅助端点、DC 冻结/解冻与非法负例、两组各一半的独立参考和反序累积。NCE、Sobel、MIND 的启用路径均做了真实反传。禁用时无投影器或对应损失模块。
- C 类见 [test_v3_distributed](../tests/test_v3_distributed.py) 和 [test_v3_runtime](../tests/test_v3_runtime.py)。检查全局未使用参数保持 None、局部缺梯度补零、参数与优化状态摘要、独立样本和随机数、时间同步、队列历史及命中次数、单 rank 故意注入 inf 时两个 G 和队列均不变。双进程按 rank 保存 RNG，恢复后继续一步与不中断结果对照。两进程预训练用的是合成数据，主流程明确设定正 margin，不用合成评分作为物理参照。
- D 类见 [test_v3_runtime](../tests/test_v3_runtime.py) 和 [旧指标回归](../tests/test_evaluation.py)。已知噪声和确定性 toy G 逐值核对首个后继与末帧，检查超范围原始值、独立目标、两方向、两种子、batch=2 的末尾单张、换 batch 一致、患者等权、精确匹配与 RNG/模式/优化器隔离。Gloo 在 1 与 3 个样本上分别覆盖空分片和不等长分片。RTX 合成测试实际重读 12 份 NPZ。
- 数据见 [test_v3_data](../tests/test_v3_data.py)。测试重复患者被拒、四流排列独立、分片不重复、患者和层面负对、Siamese 对称性和冻结后输入梯度。患者身份依赖上游清单，未对所有图像进行跨身份内容去重。

### 性能与问题定位

FP32 缩小配置含诊断开销。排除启动及恢复步 1、7 后，其余 7 步的平均瞬时吞吐约 12.37 张主源图/秒，每步每域 3 张。G 阶段事件计时平均前向及诊断 178 ms、反向与累积 124 ms，归约和有限检查 9.73 ms，队列提交 0.13 ms。峰值 8.52 MiB 是缩小模型的 PyTorch 已分配内存，FP16 为 7.35 MiB。未测完整网络训练显存、多卡加速比或端到端收敛。这些短测不用于性能外推。

初始 GPU 对照在第 2 步、早于断点就产生偏差，9 步后最大参数差约 .00270。严格模式定位到 reflection_pad2d、replication_pad2d 和 adaptive_avg_pool2d 的旧 CUDA 反向实现。等价调整后再测得到逐位一致。沙箱临时目录原子替换和 Gloo 文件会合曾失败，最终全套在本机正常进程权限下执行。早期 DC 误用了两类均值，已按式 22 恢复两类之和并复测。早期 IXI 导出存在评价 T2 视野之外的全零切片，已仅在评价构造时排除并重新导出，失败版本已清理。

## 复测命令

本机入口为 `F:/Environment/UNSB/python.exe -B`，以下用 python 表示该解释器。合成 fixture 的小图和主训练检查点保存在忽略目录。请用没有同名实验的目录复测。默认完整配置与集群入口见 [README](../README.md)。

```bash
python -m compileall -q flowsb tests models data util options train.py test.py
python -m unittest discover -s tests -v
git diff --check 11c58708 HEAD
python -c "from pathlib import Path; from tests.test_v3_data import fixture; Path('tmp/synth').mkdir(parents=True,exist_ok=True); fixture('tmp/synth')"
python -m flowsb.pretrain dt --device cpu --size 32 --epochs 1 --width 4 --depth 2 --batch_size 2 --name v3_synthetic --dataroot tmp/synth
python -m flowsb.pretrain dc --device cpu --size 32 --epochs 1 --width 4 --depth 2 --batch_size 2 --name v3_synthetic --dataroot tmp/synth
smoke=(--dataroot tmp/synth --dt_pretrain_checkpoint checkpoints/v3_synthetic/dt/latest.pt --dc_pretrain_checkpoint checkpoints/v3_synthetic/dc/latest.pt --size 32 --ngf 4 --ndf 4 --enc_resblocks 1 --dec_resblocks 1 --num_timesteps 2 --latent_queue_size 1 --dc_freeze_epochs 1 --batch_size 3 --epochs 2 --decay_epochs 0 --diagnostics_freq 1)
python -m flowsb.train --name v3_release "${smoke[@]}" --max_steps 6 --print_freq 1
python -m flowsb.train --resume checkpoints/v3_release/latest.pt --max_steps 9
python -m flowsb.train --name v3_release_ref "${smoke[@]}" --max_steps 9
python -m flowsb.test --checkpoint checkpoints/v3_release/latest.pt --dataroot tmp/synth --batch_size 2 --name v3_release --eval_seeds 0 19
python -m flowsb.train --name v3_release_half "${smoke[@]}" --max_steps 9 --amp_mode fp16 --print_freq 1
```

上述本机命令在 PowerShell 中展开参数执行，退出码均为 0。日志 [gpu.json](v3/gpu.json) 比较了除路径、运行名等选项外的所有检查点字段。以下为 Linux 远端补充验收，尚未执行。合成分数在别的版本上可能反向，以下仅为测试显式设定正阈值。

```bash
torchrun --standalone --nproc_per_node=2 -m tests.test_v3_distributed
torchrun --standalone --nproc_per_node=2 -m flowsb.train --name v3_nccl "${smoke[@]}" --progress_margin 0.01 --max_steps 3
torchrun --standalone --nproc_per_node=2 -m flowsb.train --resume checkpoints/v3_nccl/latest.pt --max_steps 4
torchrun --standalone --nproc_per_node=2 -m flowsb.test --checkpoint checkpoints/v3_nccl/latest.pt --name v3_nccl --dataroot tmp/synth --eval_seeds 0 19
torchrun --standalone --nproc_per_node=4 -m tests.test_v3_distributed
torchrun --standalone --nproc_per_node=8 -m tests.test_v3_distributed
```

在 V100 和实际 RTX 上分别先跑单 GPU、双 GPU 的 FP32，再选测 FP16。检查各组更新/跳步数、全局队列、逐 rank 峰值及恢复后记录，验证每方向每种子均为 3 个样本。跨 world_size 复测可用上面 v3_nccl 的 latest 通过单进程恢复至第 5 步并换新实验名，分别保留队列及设置 `--reset_queue`，预期重新分片，无逐位一致要求。

## 独立真实样本试验

### 数据与运行

沿用已有 IXI 患者分组。各域独立抽 40 个训练患者，每人 12 张原始轴位图。训练患者内部再按统一患者 ID 划分，两域允许自然重叠，不建立同源跨域标签。拟合集 T1 为 31 人 372 张，T2 为 33 人 396 张。留出 T1 为 9 人 108 张，T2 为 7 人 84 张。数量按域统计。两个预训练都没有读取配准 val/test 图像。训练每轮按较短域取整，各域实际 368 张，4 轮各 184 次优化，零跳步。留出按真实样本数统计，DT 的平衡准确率对两类等权。

```powershell
& F:/Environment/syndiff/python.exe -W error::RuntimeWarning -B -m flowsb.prepare_ixi F:/AI/SynDiff/dataset/IXI dataset/ixi_v3_native --subjects 40 --slices 12 --eval_subjects 2
$env:OMP_NUM_THREADS=2
foreach ($s in 'dt','dc') { & F:/Environment/UNSB/python.exe -B -m flowsb.pretrain $s --device cuda --name flowsb_v3_pilot_1216 --dataroot dataset/ixi_v3_native --epochs 4 --batch_size 8 --size 128 --width 16 --depth 4 --holdout 0.2 --split_seed 0 }
& F:/Environment/UNSB/python.exe -B -m flowsb.diagnose checkpoints/flowsb_v3_pilot_1216 dataset/ixi_v3_native results/flowsb_v3_pilot_1216
```

以上最终复测退出码为 0。配置、权重和全部评分分布在本机 `checkpoints/flowsb_v3_pilot_1216/{dt,dc}/`。真实切片和代表性梯度图不提交，图在本机 `results/flowsb_v3_pilot_1216/`。下图只含汇总曲线与直方图。

![两种评分器训练与留出损失及末轮评分分布](v3/scores.png)

| 指标 | DT | DC |
|---|---:|---:|
| 第 1 → 4 轮拟合损失 | .51359 → .04946 | .18849 → .00205 |
| 第 1 → 4 轮留出损失 | .24445 → .03244 | .01232 → .00151 |
| 末轮训练准确率 | 99.46% | 100% |
| 末轮留出平衡准确率 | 99.54% | 100% |
| 四轮日志耗时之和，含每轮留出 | 12.13 s | 20.82 s |

[DT 逐轮日志](v3/dt.jsonl) 与 [DC 逐轮日志](v3/dc.jsonl) 使用各自的损失定义，数值不宜直接横比。下列诊断取自 [diagnostics.json](v3/diagnostics.json)。图像背景用 x < −0.90 粗分，仅供排查。空间梯度图按每幅图的第 99 百分位显示，跨图强弱比较使用数值范数。

### DT

T1、T2 的留出 logit 均值 ± 总体标准差为 −3.931 ± .917、3.721 ± .162。T1 有 1 张错判，T2 全对。差值 7.651864，N=5 且 η=.1 时初始 margin 约 .15304。该值只适用于本次数据和标定条件，不能推出随机中间状态可线性计时。

在 [-1,1] 上，σ=.04/.12 的高斯噪声使 T1 平均分变为 −3.82/−3.39，T2 变为 3.76/3.81。T1 在亮度 +.16 或对比度 ×.75 时正确率为 96.30%，Gamma=1.4 时降至 89.81%。将背景填为 −1 后两域平均分变化较小，抹去前景仅留背景时两类都判成 T2。平均输入梯度 L2 为 1.011/.491，背景绝对梯度占 42.0%/59.5%，背景面积占 49.1%/63.4%。梯度全部有限，T2 示例在上缘有较强响应。不能排除视野、扫描仪、重采样和全局亮度捷径，应在不同站点、强度窗和路径噪声水平复查。

### DC

留出 192 个同图增强正例，logit 为 7.832 ± 1.156。92 个同模态不同患者相近位置负例为 −7.711 ± .574，100 个同患者不同层面负例为 −7.683 ± .886。相近位置按原生切片索引近似，未跨患者配准。增强分布对两类相同，分类从第一轮即满分，需要警惕局部纹理匹配捷径。

固定一侧为 Gamma=.8 的同图视图，另一侧用原图时 T1/T2 均分 9.54/10.13。另一侧加 σ=.12 噪声后为 4.75/5.73，亮度、对比度与 Gamma 探针下同源判别均保持为正。沿水平方向平移 1 像素后均分 4.41/4.19，移 3 像素后降到 −3.74/−3.71，所有同图对均被拒绝。两域平均 logit 输入梯度 L2 为 1.642/1.600，背景绝对梯度占 16.3%/27.2%，代表图主要响应前景和轮廓。已高置信同图对的 softplus 正类损失输入梯度平均仅 1.31×10⁻⁴/6.99×10⁻⁵，存在饱和风险。

**同模态自监督只验证了这一构造任务。** 它不能证明跨模态个体保持、生成状态上的可靠性或临床有效性。正式训练应分别检查真实与生成留出、模态变化对同源 logit 的影响、生成水印和隐写、患者分层差异以及与域梯度的冲突。未因小试结果增加损失或变更监督。

### 仍待验证

正式配置的 GPU 峰值与速度、同步通信成本、长程稳定性、潜变量高维核集中与陈旧历史、各时间步采样响应、解冻后 DC 生成捷径、进度单调违例和重建是否损伤结构均待测。验证集参与 best 选择，测试集不得回流调参。合成图像和评分均不能代替医学结构评价。
