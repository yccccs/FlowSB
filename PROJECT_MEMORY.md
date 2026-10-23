# FlowSB 项目记忆

快照日期：2026-10-18。以当前代码、日志和用户最新要求为准。

## 时间网格更新（2026-10-23）

- 按用户最新要求，`models/bridge.py:time_grid` 改为余弦映射 `t_i=(1-cos(pi*i/N))/2`，关于 0.5 对称，两端密集、中间稀疏。
- 五步节点约为 `[0, .095492, .345492, .654508, .904508, 1]`；双向采样、训练节点和 SI 内部节点共用此网格。单步保持 `[0,1]`。
- 原 V2 修改方案中的非对称网格作为历史规格保留，以本次用户要求和当前实现为准。检查点不保存网格，旧权重在新代码中恢复或测试也会采用新网格。
- 11 项 CPU 单元检查通过，覆盖网格对称性/密度/端点、双向末步零噪声及既有桥公式、前缀采样和损失时间权重；未执行优化器更新或数据集训练验证。

## V2 实施状态（2026-10-18）

- 当前按 `FlowSB_V2_Stochastic_Interpolant_Implementation_Plan.md` 实施；以下 V1 记录保留为历史快照。
- 新增不接收 Z 的噪声分支、修正终点及共同伪耦合的位移均值/噪声回归；保留干净 SelfFM/Cycle 和原 D/E、数据与评估职责。
- 三个新参数：noise_blocks=2、lambda_mean=1、lambda_noise=1；默认实验名 flowsb_v2_si。
- 检查点 format_version=2，train/test 共用版本读取入口；V1 不作为 V2 续训或测试输入，不做静默迁移。
- 7 项纯数学测试、12 项无优化器更新的模型/梯度/检查点单元检查通过，语法和 diff 检查通过。
- 用户明确本轮不启动本地训练验证。未运行训练更新、GPU 试训练、完整恢复重放或质量评估；详细范围见 `reports/V2_IMPLEMENTATION.md`。
- V2 分支为 `codex/flowsb-v2-si`，远端为 `git@github.com:yccccs/FlowSB.git`；以 Git 实际提交和远端状态为准。
- 保留本地用户的 dataroot 修改、monitor.ipynb 和 train command.txt，不纳入 V2 提交；不改相邻 UNSB 和理论目录。

## 范围

- 本项目是 `F:\AI\FlowSB`，相邻 `F:\AI\UNSB` 是保留的原始基线，不修改。
- 规格：`UNSB_Bidirectional_Shared_Flow_v1.md`。使用说明与数学约定：`README.md`。
- 单模型专用目录，无模型工厂；只维护共享速度场 FlowSB。
- 用户要求代码清晰简洁，避免冗余的防御性判断和无关重构，所有改动通过 Git 管理。

## 已实现

- 一个 G，两个方向 D/E；速度线性输出，真实时间条件化，正反桥共享采样器。
- 双向 GAN/SB/MIND，确定性 SelfFM/Cycle，可选 NCE/Sobel。
- 源边界终点每步参与 GAN，SelfFM 停止梯度、Cycle 保留两段梯度，同次确定性分支固定 z。
- SB 数值形式为像素 MSE − 2*tau*剩余真实时间*原UNSB熵代理；不是旧索引权重。
- 修复原条件残差块逐层重新读取 x、覆盖计算结果的问题；归一化后注入时间。
- 输入仍为灰度 [-1,1]，G 默认64宽、9块、5桥步；具体默认损失权重见 README。
- 专用 train/test，双向评估、完整训练检查点、可复现的两个非配对数据流。
- 多模型后端、配套工厂和旧数据示例已由 Git 删除；IXI 数据未删除。

## 验证快照

- 环境 `F:\Environment\UNSB\python.exe`：Python3.8.20、PyTorch1.9.0+cu111。
- GPU RTX4050 Laptop，6GB；未安装新包。
- 18项正确性测试通过，包含CPU检查点下一步逐位重放、各方向各核心损失梯度。
- 完整256×256配置在 IXI_png_cut 上训练300步，再GPU恢复至301步，均正常退出。
- 全程日志数值有限，无OOM；峰值已分配显存4373.51MiB，平均约1.69秒/步（不含预热与验证）。
- 最新301步在完整200对 val：A→B PSNR13.5687、SSIM−0.035379，B→A PSNR14.3857、SSIM0.043469。
- **只能确认短程数值稳定，生成质量未收敛。** A→B越界像素约50.12%，有噪声和强度偏移。
- latest=301步；best=100步，best依据固定前20对val的双向PSNR+20*SSIM均值选择。
- 完整报告：`reports/V1_VERIFICATION.md`。日志和权重在 `checkpoints/flowsb_v1_verify`，独立推理在 `results/flowsb_v1_verify`。
- 试训练已经结束；不因本记忆自动恢复训练或监控。

## Git

本轮工作在 `codex/flowsb-v1`；实现与清理分阶段提交。没有推送远端或修改 main。
数据原本已跟踪并保持；权重、结果、缓存和IDE配置被忽略，验证报告和小型图表纳入Git。
后续读取 `git status` 和最新日志确定实时状态，不将快照视为新执行授权。
