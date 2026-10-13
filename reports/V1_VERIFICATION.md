# FlowSB V1 实现与验证记录

日期：2026-10-14。范围：仅 `F:\AI\FlowSB`；未修改相邻 UNSB 基线。

## 结果

已完成共享速度场 V1、单模型目录清理、专用 train/test、18 项正确性测试和本地 GPU 验证性试训练。
完整配置连续训练 300 步后正常退出，再从完整检查点恢复到第 301 步。
运行过程中未出现 NaN、Inf、CUDA OOM 或持续梯度爆炸。

**本轮确认的是实现正确性和短程数值可运行性，并未确认生成质量收敛。**
最新检查点的 A→B SSIM 为负，约一半预测像素越出归一化范围；输出仍有噪声和强度偏移。
不能用这轮试运行声称优于 UNSB，亦不能排除更长训练中的模式坍塌。
没有为改善展示而裁剪训练输出或指标输入，没有改动规格中的桥方差。

## 实现范围

- 一个时间与潜变量条件化 G，输出无界强度速度；两个目标域 D、两个方向独立 E。
- 真实时间的正反向桥、独立前缀状态与熵估计样本，训练/验证/测试共用采样器。
- 双向 GAN/SB/MIND、SelfFM、Cycle；每轮一次共享 G 参数更新。
- 边界终点每步获得 GAN 监督；SelfFM 伪目标停止梯度，Cycle 两次调用保留梯度且共用 z。
- 保留独立可选的 NCE/Sobel，默认关闭；移除单向 identity 分支。
- 修复原条件残差块覆盖上层输出的问题；时间注入放在 InstanceNorm 之后，验证梯度连通。
- 保留输入灰度、`[-1,1]` 归一化及抗混叠 ResNet 主干层级。
- SB 使用像素 MSE 和 `-2*tau*remaining_time*entropy_proxy`；保留 UNSB E 的 logsumexp 代理及平方正则。
- 删除旧 SB/CycleGAN/SinCUT/StyleGAN/score_sde 等后端及多模型配置、数据工厂和辅助代码。
- 数据图片保留。缓存退出版本控制；IDE 配置只取消跟踪，保留本地文件。
- 日志为逐步 JSONL；验证按方向保存指标、积分状态和未裁剪 NPY。
- 检查点包含网络、优化器、随机状态、epoch/batch 位置和 best 分数；best 为双向加权指标的平均。

代码和数学对应的完整说明见 [README](../README.md)。

## 环境与配置

| 项目 | 值 |
|---|---|
| Python | `F:\Environment\UNSB\python.exe`，3.8.20 |
| PyTorch / torchvision | 1.9.0+cu111 / 0.10.0+cu111 |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU，6 GB |
| 数据 | `dataset/IXI_png_cut`，每域 train=1000、val=200、test=200 |
| 主干 | ngf=64，ndf=64，9个条件残差块，G参数 13,487,617 |
| 图像 / batch / 步数 | 256×256 / 1 / 5 |
| 优化器 | Adam，lr=0.0002，betas=(0.5,0.999) |
| tau / seed | 0.01 / 0 |
| 损失权重 | GAN=1、SB=0.1、MIND=0.1、FM=1、cyc=1、NCE=0、edge=0 |
| 环境安装 | 所需包已具备，未执行 pip 安装 |

首次3步冒烟训练使用相同完整主干，另存 `checkpoints/flowsb_v1_smoke`。
正式短程检查覆盖300个 batch，约0.3个 epoch，不是充分训练实验。

## 执行命令

均在 FlowSB 根目录运行：

```powershell
& F:\Environment\UNSB\python.exe -B -m unittest discover -s tests -v
& F:\Environment\UNSB\python.exe -B train.py --name flowsb_v1_verify --max_steps 300 --print_freq 20 --val_limit 20 --save_freq 100 --val_freq 100
& F:\Environment\UNSB\python.exe -B train.py --resume checkpoints/flowsb_v1_verify/latest.pt --max_steps 301 --print_freq 1 --val_limit 20 --save_freq 100 --val_freq 100
& F:\Environment\UNSB\python.exe -B test.py --checkpoint checkpoints/flowsb_v1_verify/latest.pt --name flowsb_v1_verify --phase val
& F:\Environment\UNSB\python.exe -B test.py --checkpoint checkpoints/flowsb_v1_verify/latest.pt --name flowsb_v1_verify --phase val --num_test 5 --deterministic
```

独立 test 入口在本轮使用 val 划分验证，不使用 test 划分调参。

## 正确性检查

18项 unittest 全部通过，最终测试输出在 `runs/unit_tests.log`。

- 双端点插值恒等式、非均匀时间网格、两个方向的均值和方差公式。
- 正反最后一步方差为零；单步桥与 batch=2 工作正常。
- 无界速度头，时间嵌入、残差卷积获得有效梯度。
- 前缀状态和伪目标不带梯度；五项核心损失分别在两个方向对共享 G 产生非零梯度。
- SelfFM 插值无梯度、潜变量复用；Cycle 的两次调用均有梯度且不抽桥噪声。
- 可选 NCE/Sobel 与关闭 SelfFM/Cycle/MIND 的组合正常。
- 损失权重仅按定义作用，SB 熵项采用实际时间。
- 固定 z 的确定性积分可重现，随机桥按步重新抽 z。
- CPU 完整检查点恢复后的下一次优化，所有日志值和模型张量逐位一致。
- GPU 检查点实际恢复到301步并完成验证；未宣称跨设备逐位一致。
- 验证恢复训练模式和 RNG；两个训练数据流及中途重放可复现。
- MIND 常量输入不产生非有限值，非平凡输入有有效梯度。
- 301步训练验证与独立 test 入口的首张原始预测，在两个方向均逐位一致。
- UNSB 的55个原始源码/脚本文件与改动前版本逐项比对，无差异。

一个额外的训练后单样本检查表明：改变 z 时速度输出存在差异，平均绝对差约0.000272，
最大绝对差约0.004107。这仅确认该样本的潜变量分支仍影响输出，不证明生成多样性充分。

## 数值与性能

- 301条训练记录全部数值有限。
- PyTorch 峰值已分配显存：4373.51 MiB，约4.27 GiB；系统显示的总GPU占用还包含缓存及其他开销。
- 排除初次与恢复启动的预热，平均约1.69秒/优化步，不包含验证和保存时间。
- 第201–300步 G 总损失：最小0.522、平均0.746、最大1.119。
- 同区间 G 梯度范数：最小3.53、平均16.80、最大62.74。
- 两方向速度 RMS 的最大值分别约0.766、0.801，未观察到数值发散。

![训练诊断](training_diagnostics.png)

完整机器可读统计见 [verification_summary.json](verification_summary.json)。

## 验证结果与限制

最新第301步检查点，完整200对 val 图像，随机桥，seed=0，固定范围指标且不裁剪预测：

| 方向 | PSNR | SSIM | 越界像素比例 |
|---|---:|---:|---:|
| A→B | 13.5687 | -0.035379 | 50.1158% |
| B→A | 14.3857 | 0.043469 | 0.1071% |

完整结果：`results/flowsb_v1_verify/val_step_301_bridge/metrics.json`。
另外固定 z、无桥噪声模式在前5对 val 图像上完成双向推理；样本数不同，不能直接与上表比较。
其结果保存在 `val_step_301_deterministic`。

best 检查点在第100步选出，依据训练期间固定前20对 val 样本的双向平均分16.0613；
这不是完整200对验证集上的最优模型结论。latest 为301步。

![验证样例，PNG仅展示时裁剪](validation_preview.png)

样例保留源图主要轮廓，但模态外观转换尚未学好，存在显著噪声与强度偏移。
不能由低 Cycle 损失推断单程解剖正确；患者级划分与完整配对语义也未在本轮重新核实。
下一阶段应先在相同数据划分上完成基础共享流、+SelfFM、+Cycle、+MIND 的受控消融，
观察原始预测范围、前景/背景偏差、双向指标和潜变量敏感度；本轮未擅自增加裁剪或新的方差惩罚。

## 保存位置与 Git

- `checkpoints/flowsb_v1_verify/latest.pt`：301步完整状态。
- `checkpoints/flowsb_v1_verify/best.pt`：100步完整状态。
- `checkpoints/flowsb_v1_verify/train.jsonl`、`validation.jsonl`：逐步和验证日志。
- `runs/flowsb_v1_verify.log`、`flowsb_v1_resume.log`：训练与恢复控制台记录。
- `results/flowsb_v1_verify/`：独立推理图片、原始 NPY 与指标。
- 权重和大量运行输出由 `.gitignore` 排除，保留本地；本报告、统计和诊断图进入 Git。

版本管理分支：`codex/flowsb-v1`。实现提交 `2043ae23`，单模型清理 `2d2a805c`，
测试与文档 `6c362124`，补充边界/批处理测试和参数整理 `caa70998`。
本轮没有推送远端或改动 main；旧版本可从初始提交恢复。
最后只读进程核查未发现 FlowSB 训练/推理 Python 进程，GPU报告0 MiB训练显存占用、0%利用率。
