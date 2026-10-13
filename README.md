# FlowSB V1

非配对 T1 ↔ T2 医学影像转换：一个共享速度生成器、双向随机桥、SelfFM、Cycle Closure 和 MIND。
研究规格见 [UNSB_Bidirectional_Shared_Flow_v1.md](UNSB_Bidirectional_Shared_Flow_v1.md)。
本目录仅服务 FlowSB；原始对照保留在相邻的 UNSB 目录和本仓库初始提交 `73da53b0`。

本轮实现、试训练结果及已知问题见 [V1 验证报告](reports/V1_VERIFICATION.md)。

## 使用

在本目录运行，使用已有 UNSB 环境，无需安装其他模型、Visdom 或编译 CUDA 扩展：

```powershell
& F:\Environment\UNSB\python.exe -B train.py --name flowsb_v1 --dataroot ./dataset/IXI_png_cut
```

默认单卡、单通道、256×256、batch=1、G/D 宽度64、9个条件残差块、5步随机桥。
前200个 epoch 固定学习率，随后200个 epoch 线性衰减。
完整数据换成 `--dataroot ./dataset/IXI_png`。
验证依赖同名且解剖对齐的 A/B 图像；同名检查不能替代患者级划分核查。

验证性试运行：

```powershell
& F:\Environment\UNSB\python.exe -B train.py --name flowsb_v1_verify --max_steps 300 --print_freq 20 --val_freq 100 --save_freq 100 --val_limit 20
```

`max_steps` 是累计优化步数，达到后做最终验证并保存，然后正常退出。
`val_limit=0` 验证完整验证集。训练损失每步写入 `train.jsonl`，控制台按 `print_freq` 输出。
`validation.jsonl` 分别记录两个方向的 PSNR、SSIM 和越界像素比例。
验证图片包含真实积分状态；最终未裁剪预测另存 `prediction.npy`。

恢复完整训练状态：

```powershell
& F:\Environment\UNSB\python.exe -B train.py --resume ./checkpoints/flowsb_v1_verify/latest.pt --max_steps 600
```

恢复沿用检查点的数据、网络、损失和学习率配置；可覆盖设备、最大步数及日志/保存/验证频率。
保存 G、D、E、可选 NCE 投影器、三个优化器、epoch/batch 游标、best 分数和随机状态。
两个数据流的采样和图像增强由 epoch/stream/index 决定，因此跳过已处理批次不改变后续随机样本。
跨硬件/CUDA 版本不承诺逐位复现。

双向测试：

```powershell
& F:\Environment\UNSB\python.exe -B test.py --checkpoint ./checkpoints/flowsb_v1_verify/latest.pt --name flowsb_v1_verify --dataroot ./dataset/IXI_png_cut
```

`--direction AtoB` / `BtoA` 可单向运行，默认两个方向。
`--deterministic` 改为固定同一个 z、不加桥噪声的积分分析模式。
模型结构、图像尺寸、桥步数和 tau 从检查点读取；输出按实验、数据划分、训练步数、采样模式和方向分目录。
默认评估完整 test 集，`--num_test` 可限制图片数。PNG 仅展示时裁剪，PSNR/SSIM 使用原始预测。

```powershell
& F:\Environment\UNSB\python.exe -B -m unittest discover -s tests -v
```

## 实现位置

| 文件 | 职责 |
|---|---|
| `models/bridge.py` | 真实时间网格、双向终点公式、条件桥转移 |
| `models/networks.py` | 条件 ResNet 速度生成器、条件 PatchGAN、可选 NCE 投影器 |
| `models/flow_sb_model.py` | 双向训练、D/E 更新、一次共享 G 更新、统一采样 |
| `models/losses_sesim.py` | 继承的二维 MIND-SSC/MSE 和归一化 Sobel |
| `data/ixi_dataset.py` | 独立非配对训练流、固定配对验证和灰度归一化 |
| `options/flow_options.py` | 该模型的专用参数 |
| `util/evaluation.py` | 双向 PSNR/SSIM、状态图和未裁剪预测输出 |
| `util/runtime.py` | 随机状态、完整检查点和 JSON 日志 |
| `train.py` / `test.py` | 专用训练调度 / 检查点推理 |

## 数学与实现约定

- A=T1、t=0；B=T2、t=1。G 始终预测规范 A→B 强度速度，反向仅改变时间符号。
- 正向终点 `x + (1-t)*v`，反向终点 `x - t*v`。
- 五步真实网格为 `[0, .5, .74, .86, .94, 1]`；反向使用其逆序。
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
- 两方向损失相加，通过两次 backward 累积，最终只调用一次 G optimizer.step。

默认权重：GAN=1、SB=0.1、MIND=0.1、FM=1、cyc=1；这些是验证用初始配置，未经过最优搜索。
`--lambda_FM 0 --lambda_cyc 0 --lambda_MIND 0` 可运行共享速度基础消融。
Sobel/NCE 默认关闭，以 `--lambda_edge`、`--lambda_NCE` 独立启用。
可选 NCE 使用 stem、两个下采样输出和最后残差特征，共享投影器，权重仅乘一次；不添加旧单向 identity 分支。

## 相对基线的必要修正

原条件残差块遍历 `conv_block` 时每层使用 `layer(x)`，覆盖前面的卷积与时间注入结果。
此处恢复正确的顺序计算，并在归一化之后注入时间，避免空间常量时间偏置被 InstanceNorm 消除。
条件判别器也在归一化后注入时间；潜变量调制从单位缩放初始化；移除未使用参数和重复实现。
其余主干层级保持两次抗混叠下采样、条件残差块、两次抗混叠上采样，最终为线性速度头。
旧终点生成器权重不能直接当作 FlowSB 速度模型继续训练。

输入仍为 `[-1,1]` 灰度图。无界速度和含噪状态可能产生越界预测，训练/指标不裁剪；
日志记录速度 RMS、预测范围、越界比例和 G 梯度范数。
best 按两个方向的 `PSNR + 20*SSIM` 平均分选择，分数随检查点持久化。

## 来源与范围

网络沿用本项目 UNSB 的条件 ResNet、抗混叠滤波和 PatchGAN 设计，原网络注明来源为
[UNSB](https://github.com/cyclomon/UNSB)、[CUT](https://github.com/taesungp/contrastive-unpaired-translation)
及 [CycleGAN](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix)。
MIND 保留原项目的二维适配版本，不依赖额外分割网络。

共享速度与确定性 Cycle 不保证非零噪声随机路径互逆；试训练通过也不代表医学效果已优于基线。
后续按规格完成相同划分上的充分训练与消融。
