# FlowSB 项目记忆

## 2026-12-18 · 采用 R2 与 rich_log

- 按用户决定，预训练默认 DC 用 R2、DT 用 rich_log，参数见 [README 第 3 节](README.md#3-一条命令预训练-dt-和-dc)。云端运行只需同步 `flowsb/data.py`、`flowsb/scorers.py`、`flowsb/pretrain.py`。正式训练与留出评测保持原策略。建议新实验名从头预训练。
- 80 项测试通过。单卡 CUDA 合成数据两轮对比断点恢复一致，256×256 增强结果与实验实现一致。四套 IXI 清单均已核对，75% 是存在邻层且有其他类别可选时的抽样概率。未启动全量训练。

## 2026-12-18 · DC 位移分离实验与 DT 模态不对称性

- [研究报告](reports/V3_FACTORIAL.md)和[复现方法](reports/V3_FACTORIAL_METHODS.md)。IXI_APPEND 原 train 排除前两轮 162 人，另取 96 人，48 人拟合、16 人筛选、32 人独立复核。两模态患者互斥。以后抽取新患者可从 `experiments.factorial.split_people` 获取本次分组和历史排除集合。本轮复核组不要用于调参。
- 主实验 39 次短训练，切片、网络、非目标增强和种子配对控制。R1 在零阈值下较能拒绝相邻层，R2 在训练 288 步后对 1、2 px 错位同图的相对排序较好。rich_log 减轻不对称，但原图 T2、种子和虚假进度仍有风险。追加种子交叉仅用拟合组和筛选组。未修改正式预训练或训练默认值，未训练生成器。研究权重位于 `results/v3_factorial`，不能直接替代完整预训练检查点。
- Windows Gloo 测试改用本机 TCP 回环，与启动器一致。双进程测试和两次 78 项回归通过。历史命令不代表授权重跑。

## 2026-12-17 · V3 单命令预训练、PNG 训练与 SEU 启动

- `python -m flowsb.pretrain` 顺序执行 DT 和 DC。两者共用 train 划分，按域独立打乱切片，保留预训练索引、相邻层负例、增强及独立优化器和检查点。单项续训仍指定 `dt` 或 `dc`。新建生成器 logvar 头零初始化。
- 正式训练、验证、测试直接读取各自的 PNG 目录。正式 DC 负例按同域不同切片选取，评价按同名切片计算。旧主模型的 CSV 摘要无法核验当前文件，需保持原数据划分。新主模型校验相对文件名与少量 PNG 内容摘要。日志仍为 JSONL。
- [启动示例](README.md#单节点与东南大学-slurm-容器)使用 `python -m flowsb.launch`。学校历史日志完整域名为 `gpu07.seu.hpc`，短名无法确认时指定 `--platform seu`。本机 Python 3.8.20、PyTorch 1.9.0+cu111 执行 `python -m unittest discover -s tests`，73 项通过。四套本地 PNG 的训练文件顺序与旧索引一致，验证和测试同名集合匹配。
- 单 RTX 4050 合成检查及双进程 CPU/Gloo 通过。静态启动实测合成数据预训练、无索引训练、续训、验证、测试和文件名不匹配时的非零退出。外部启动器未二次派生进程，显式 P2P 设置得到保留。未在 SEU 实机、多 GPU NCCL 或 V100 上复验，未启动正式数据训练。

## 2026-12-17 · IXI 目录内训练索引

- NORMAL、CUT、EASY 均可单独上传各自的 PNG 目录和目录内的 `manifest.csv`。清单沿用逐域精确索引，字节与同级 `.slices.csv` 一致。EASY 原始清单留在 `IXI_easy/manifest.original.csv`。原数据压缩包未修改，单独补索引使用 `dataset/flowsb_v3_ixi_manifests.zip`。部署见 [README](README.md#2-直接使用预配准-ixi-png)。
- 34,400 张 PNG 的文件名、大小和 CRC 与原包一致。在临时目录仅解出 PNG 和新清单，三套数据的 `tests.audit_ixi` 结果均与 [原审计](reports/v3_registered/datasets.json) 一致，数据模块 6 项测试通过。未改动训练代码、图像及患者划分。

## 2026-12-16 · 评分器增强小试

- 独立研究入口位于 `experiments/`，见 [报告](reports/V3_PRETRAIN_STUDY.md)。原训练集新取 88 人，排除前次 74 人。19 种配置，29 次短训练，24 人独立复核、三个种子，65 项测试通过。无生成器训练，未变更正式 V3 训练配置。
- DT 组合增强优先复查低 Gamma。DC 较强位移与高相邻比例改善一像素排序，但零阈值下邻层拒绝率低，二像素排序也不可靠。诊断阈值不能直接改入生成器损失。不要用复核患者继续调参。历史命令不自动授权重跑。

## 2026-12-16 · V3 配准 PNG 修订

- 当前使用 `codex/flowsb-v3` 的 `flowsb-v3.0.1`。保留用户预配准、预处理与原患者划分。默认直接读取 IXI_APPEND，NORMAL、CUT、EASY 用同级 `.slices.csv` 恢复精确层号。本机索引包在 `dataset/flowsb_v3_ixi_indices.zip`。原始体导出试验仅保留作历史记录。
- 训练域独立洗牌，保留四路流与多卡分片。预训练仅从 train 留出患者，正式训练恢复完整 train。DC 同模态同患者原始层差 1 为单独负例，保留独立高斯噪声。不得使用跨模态配对作为监督。
- 59 项测试通过。256 像素短测中相邻负例提高了层间区分，DC 单侧横移 1 像素接受 0/192，同移 192/192。仅为同域试验，未正式训练。复现命令与局限见 [配准复测](reports/V3_REGISTERED.md)。旧实验及本文命令不自动授权训练。

## 2026-12-16 · FlowSB V3 初版历史

- 当前分支 `codex/flowsb-v3` 从本地 V2 的 `11c58708` 建立。远端 V2 另有 AutoDL 历史，未改动。用户本次指定 V3 采用两个独立时间条件随机端点 G，覆盖下方和旧 AGENTS 中的共享速度场约定。无多模型工厂。
- V3 运行 `python -m flowsb.pretrain dt`、`python -m flowsb.pretrain dc`、`python -m flowsb.train`、`python -m flowsb.test`。数据用带患者、域、切片位置的独立清单。配准目标仅用于验证测试。根目录 train.py、test.py 和 README_V2.md 属于旧版本。
- 验收代码 `7cfd2dab`，55 项测试通过。单卡 RTX 4050 小网络 FP32 按批次恢复与连续运行一致，CPU 两进程 Gloo 通过。FP16 有溢出跳步，多 GPU/NCCL、V100 和正式训练未验证。
- 判别器 128 像素短试训结果在 checkpoints/flowsb_v3_pilot_1216 和 results/flowsb_v3_pilot_1216。仅限同模态构造，DC 对 3 像素平移非常敏感。验收与风险见 reports/V3_VERIFICATION.md。未正式训练 V3。这些历史命令不自动授权后续训练。

## 历史记录

快照日期：2026-10-18。以当前代码、日志和用户最新要求为准。

## 验证指标与越界监测更新（2026-10-23）

- 按用户要求，训练验证与测试统一在最终预测裁剪到 `[-1,1]` 后计算浮点 PSNR/SSIM，best 使用双向 `PSNR+20*SSIM` 平均分；PNG 的 8 位量化不参与指标计算。
- 日志和检查点增加 `metric_prediction_range=[-1,1]`；旧检查点的原始指标 best 分数不参与新口径比较，续训首个新验证重新建立 best；新检查点恢复时保留其 best 分数。
- 越界比例改为 `out_of_range_mean` / `out_of_range_max`，基于裁剪前 `max(abs(x)-1,0)`，分别统计全像素均值与最大值；验证最大幅度取评估集最大值。原始 NPY、桥状态与训练损失不裁剪。
- 监测笔记本同步幅度字段并纳入版本管理，保留其已有配置和输出；区分历史 raw 和新 clipped 验证曲线，不从旧比例推算幅度。
- 16 项 CPU 单元检查通过，含裁剪前后排序相反时的 best 选择、旧/新检查点评分恢复、幅度聚合和原始 NPY 保留；训练调度检查使用固定输出替身，没有执行真实优化器更新。监测笔记本通过语法及显示替身下的新旧日志检查。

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
