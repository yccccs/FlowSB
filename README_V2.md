# FlowSB V2：随机插值修正

非配对 T1 ↔ T2 医学影像转换：一个共享随机位移生成器、确定性噪声分支、双向随机桥、SelfFM、Cycle Closure 和 MIND。
当前规格见 [V2 修改方案](FlowSB_V2_Stochastic_Interpolant_Implementation_Plan.md)；工程基线见 [V1 规格](UNSB_Bidirectional_Shared_Flow_v1.md)。
本目录仅服务 FlowSB；原始对照保留在相邻的 UNSB 目录和本仓库初始提交 `73da53b0`。

V2 已完成代码接入，检查范围见 [V2 实施报告](reports/V2_IMPLEMENTATION.md)。本轮未启动训练；[V1 验证报告](reports/V1_VERIFICATION.md)仅记录历史基线。

## 使用

在本目录运行，使用已有 UNSB 环境，无需安装其他模型、Visdom 或编译 CUDA 扩展：

```powershell
& F:\Environment\UNSB\python.exe -B train.py --name flowsb_v2_si --dataroot ./dataset/IXI_png_cut
```

默认单卡、单通道、256×256、batch=1、G/D 宽度64、9个条件残差块、5步随机桥。
前200个 epoch 固定学习率，随后200个 epoch 线性衰减。
完整数据换成 `--dataroot ./dataset/IXI_png`。
验证依赖同名且解剖对齐的 A/B 图像；同名检查不能替代患者级划分核查。

后续获准训练时的验证性试运行命令（本轮未执行）：

```powershell
& F:\Environment\UNSB\python.exe -B train.py --name flowsb_v2_si_verify --dataroot ./dataset/IXI_png_cut --max_steps 300 --print_freq 20 --val_freq 100 --save_freq 100 --val_limit 20
```

`max_steps` 是累计优化步数，达到后做最终验证并保存，然后正常退出。
`val_limit=0` 验证完整验证集。训练损失每步写入 `train.jsonl`，控制台按 `print_freq` 输出。
`validation.jsonl` 分别记录两个方向裁剪后的 PSNR、SSIM，以及裁剪前的平均/最大越界幅度；`metric_prediction_range=[-1,1]` 标记指标口径。
验证图片包含真实积分状态；最终未裁剪预测另存 `prediction.npy`。

恢复 V2 完整训练状态（检查点 `format_version=2`）：

```powershell
& F:\Environment\UNSB\python.exe -B train.py --resume ./checkpoints/flowsb_v2_si_verify/latest.pt --max_steps 600
```

恢复沿用检查点的数据、网络、损失和学习率配置；可覆盖设备、最大步数及日志/保存/验证频率。
保存 G、D、E、可选 NCE 投影器、三个优化器、epoch/batch 游标、best 分数、指标范围标记和随机状态。
旧检查点没有裁剪指标标记，其历史 best 分数在续训时重置，首个新口径验证结果重新建立 `best.pt`；带标记的检查点继续沿用已保存的 best 分数。
两个数据流的采样和图像增强由 epoch/stream/index 决定，因此跳过已处理批次不改变后续随机样本。
跨硬件/CUDA 版本不承诺逐位复现。V1 检查点不能作为 V2 续训或测试输入；本轮不提供权重迁移，V2 从头训练。

双向测试：

```powershell
& F:\Environment\UNSB\python.exe -B test.py --checkpoint ./checkpoints/flowsb_v2_si_verify/latest.pt --name flowsb_v2_si_verify --dataroot ./dataset/IXI_png_cut
```

`--direction AtoB` / `BtoA` 可单向运行，默认两个方向。
`--deterministic` 固定同一个 z、关闭桥增量噪声，仍使用修正终点；这是确定性诊断，不是概率流 ODE，也不关闭噪声修正。
模型结构、图像尺寸、桥步数和 tau 从检查点读取；输出按实验、数据划分、训练步数、采样模式和方向分目录。
默认评估完整 test 集，`--num_test` 可限制图片数。训练验证和测试统一使用与 PNG 保存相同的 `[-1,1]` 裁剪，再计算 PSNR/SSIM；
指标保留量化前的浮点精度，映射到 `[0,1]` 后使用 `data_range=1`。`metrics.json` 以 `metric_prediction_range` 标明范围。
越界幅度由裁剪前的预测计算，`prediction.npy` 保存原始预测，PNG 按有效范围显示。

```powershell
& F:\Environment\UNSB\python.exe -B -m unittest discover -s tests -v
```

## 实现位置

| 文件 | 职责 |
|---|---|
| `models/bridge.py` | 真实时间网格、干净/修正终点、以目标终点为输入的条件桥转移 |
| `models/networks.py` | 共享编码器、随机位移/确定性噪声分支、条件 PatchGAN、可选 NCE 投影器 |
| `models/flow_sb_model.py` | 双向训练、伪端点统计回归、分段反传后一次 G 更新、统一采样 |
| `models/losses_sesim.py` | 继承的二维 MIND-SSC/MSE 和归一化 Sobel |
| `data/ixi_dataset.py` | 独立非配对训练流、固定配对验证和灰度归一化 |
| `options/flow_options.py` | 该模型的专用参数 |
| `util/evaluation.py` | 双向 PSNR/SSIM、状态图和未裁剪预测输出 |
| `util/runtime.py` | 随机状态、V2 检查点版本读取/原子保存和 JSON 日志 |
| `train.py` / `test.py` | 专用训练调度 / 检查点推理 |

## 数学与实现约定

- A=T1、t=0；B=T2、t=1。`G(x,t,z)` 预测规范 A→B 随机位移 A，其 Z 均值拟合 a=E[X1-X0|Xt=x]，不直接预测概率流速度 b。
- `G.forward_fields(x,t,z)` 返回 `(displacement, noise_prediction)`；`G.predict_noise(x,t)` 只计算确定性噪声预测 η。
- 噪声分支共享 Z 注入前的 stem/down 和时间嵌入，默认两个时间残差块及两级上采样；输出卷积零初始化。新增参数全在 `G.noise_head.*`，由原 G 优化器管理。
- γ(t)=sqrt(τt(1−t))；正向终点 `x+(1-t)*A-γ*η`，反向终点 `x-t*A-γ*η`。两端点之差为 A，加权平均为 `x-γ*η`。
- 令 h=|t_next−t|，正向 r=1−t、反向 r=t，α=h/r；桥转移为 `x+α*(target_endpoint-x)+sqrt(τh(1-α))*bridge_noise`。
- score s=−η/γ，平均规范漂移 uF=a+τts、uB=a−τ(1−t)s，概率流速度 b=a−τ(1−2t)s/2。主执行路径直接计算终点，不做 score 除法。
- 时间网格使用余弦映射 `t_i=(1-cos(pi*i/N))/2`（`i=0,...,N`，`N=num_timesteps`），关于 `t=0.5` 对称，两端密集、中间稀疏。
  五步网格约为 `[0, .095492, .345492, .654508, .904508, 1]`；反向使用其逆序，两方向的步长序列相同。单步自然得到 `[0,1]`。
  此映射按 2026-10-23 的修改要求替代原 V2 方案中的非对称网格，训练节点、统计回归内部节点和推理采样均共用 `self.times`。
  网格由代码初始化，未作为检查点字段保存；旧检查点在此版本代码中恢复或测试也会使用新网格，重现旧实验需使用旧网格版本。
- G/D/E 均使用连续真实时间，不将索引比例当成 t。
- 随机桥每步独立抽 z 和 epsilon；末步桥噪声方差为零。前缀采样停止梯度。
- 每个方向独立选择训练节点，熵估计第二组样本使用同一节点的另一条独立轨迹。
- 两个独立 E 保留原 UNSB 的 `positive - logsumexp(negative)` 熵代理，以及 E 的平方正则。
  logsumexp 不除样本数；此统计量依赖 patch 数量，不能解释为精确的连续微分熵。
- SB 明确采用 `pixel_MSE - 2*tau*remaining_time*entropy_proxy`。
  MSE 是逐像素平均，非逐图像平方和；与原代码的额外 tau 乘传输代价、索引权重有所不同。
- 方向内 GAN 对随机节点终点和源边界终点各取一半权重，使边界映射每步获得目标域约束。
  D 对真实图也使用相应节点和边界时间；不判别任意含噪中间状态。
- SelfFM 的边界速度和插值状态停止梯度，学生预测保留梯度；反向伪速度不取负号。
- Cycle 两次调用都保留梯度，同次往返共用 z，不添加桥噪声。
- MIND 比较预测终点与其原始源图，不与独立真实目标图比较。
- 两方向使用本次 G 更新前的干净边界伪端点，统一按 `(x0,x1)` 排序并停止梯度，构成等权共同耦合。
- 统计回归在内部网格均匀抽取每样本时间，构造 `xt=(1-t)*x0+t*x1+γ*xi`，标签 `D=x1-x0`。单桥步调试固定辅助时间 0.5。
- 独立学生潜变量 z1/z2 与教师潜变量分开抽取；`mean=mean((A1-D)*(A2-D))`，两项均反传，单次值允许为负，不裁剪或改为普通 MSE。
- `noise=MSE(η,xi)`；伪端点、插值和标签全部停止梯度。xi、生成潜变量 z、桥增量 bridge_noise 分别抽取。
- 总损失为两方向原损失之和，加 `lambda_mean*(mean_F+mean_B)/2 + lambda_noise*(noise_F+noise_B)/2`。
- 每方向先反传原损失，再单独构造并反传统计回归；所有梯度累积后仅调用一次 G optimizer.step，不保留整条前缀计算图。
- SelfFM 仍在干净直线上连续抽时，Cycle 仍走干净边界映射；二者不改成含噪多步循环。

默认权重：GAN=1、SB=0.1、MIND=0.1、FM=1、cyc=1、mean=1、noise=1；这些是验证用初始配置，未经过最优搜索。
`--lambda_FM 0 --lambda_cyc 0 --lambda_MIND 0` 关闭对应辅助损失。`--lambda_noise 0` 仅关闭噪声回归，不关闭终点修正；噪声分支仍可收到生成损失梯度。`--lambda_mean 0` 仅关闭均值回归。
Sobel/NCE 默认关闭，以 `--lambda_edge`、`--lambda_NCE` 独立启用。
可选 NCE 使用 stem、两个下采样输出和最后残差特征，共享投影器，权重仅乘一次；不添加旧单向 identity 分支。

## 相对基线的必要修正

原条件残差块遍历 `conv_block` 时每层使用 `layer(x)`，覆盖前面的卷积与时间注入结果。
此处恢复正确的顺序计算，并在归一化之后注入时间，避免空间常量时间偏置被 InstanceNorm 消除。
条件判别器也在归一化后注入时间；潜变量调制从单位缩放初始化；移除未使用参数和重复实现。
其余主干层级保持两次抗混叠下采样、条件残差块、两次抗混叠上采样，最终为线性速度头。
旧终点生成器权重不能直接当作 FlowSB 速度模型继续训练。

输入仍为 `[-1,1]` 灰度图。训练损失和桥中间状态使用原始值；验证和测试在计算 PSNR/SSIM 前裁剪最终预测。
越界幅度定义为 `e=max(abs(x)-1,0)`，使用原始 `[-1,1]` 强度单位：`out_of_range_mean` 为所有像素的平均幅度（范围内像素计零），`out_of_range_max` 为最大幅度。
训练日志按当前随机节点预测终点统计；验证/测试按最终采样结果统计，均值逐图平均，最大值取该方向整个评估集的最大值。两者均在裁剪前计算。
日志保留 `velocity_rms` 字段名，其值实际为位移输出 RMS；继续记录预测范围和 G 梯度范数。
新增方向 `mean`、`noise`、`correction_rms`，以及双向平均 `SI/mean`、`SI/noise`、`SI/displacement_variance` 和辅助时间均值 `SI/time`。
位移方差诊断为两方向的 `0.5*mean((A1-A2)^2)` 再平均；日志 `G` 包含所有加权生成损失。
best 按两个方向裁剪后 `PSNR + 20*SSIM` 的平均分选择，分数及指标口径随检查点持久化。
`monitor.ipynb` 显示平均越界幅度曲线及验证平均/最大幅度；旧日志缺少幅度时留空或显示 `nan`，不将旧比例解释为幅度。原始/裁剪验证曲线分别标注为 raw/clipped。

## 来源与范围

网络沿用本项目 UNSB 的条件 ResNet、抗混叠滤波和 PatchGAN 设计，原网络注明来源为
[UNSB](https://github.com/cyclomon/UNSB)、[CUT](https://github.com/taesungp/contrastive-unpaired-translation)
及 [CycleGAN](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix)。
MIND 保留原项目的二维适配版本，不依赖额外分割网络。

共享速度与确定性 Cycle 不保证非零噪声随机路径互逆；试训练通过也不代表医学效果已优于基线。
后续按规格完成相同划分上的充分训练与消融。

噪声回归学习的是伪耦合随机插值的统计场；有限步滚动分布未必与之相同。保留的 SelfFM/Cycle、GAN/SB 联合目标不保证共同最优，原熵代理不是精确 KL；生成质量与显存/速度需后续训练和消融验证。
