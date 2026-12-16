# FlowSB V3 改造记录

2026-12-16 · 分支 `codex/flowsb-v3` · 发布标签 `flowsb-v3.0.0`

> 下文记录初版实现。后续已恢复原预配准 PNG、正式训练患者池和同患者相邻层负例。当前数据流程以[配准数据修订报告](V3_REGISTERED.md)为准。

## 版本与范围

工程依据为 2026-12-16 的 Codex 实施规格，数学依据为同日的双向变分 UNSB 设计稿。实现前逐页核对 18 页 PDF、TeX 与仓库。项目继续使用 FlowSB 名称。用户对 V3 的明确指令取代早期“共享速度场”约定。新版单独提供一个模型，不恢复多模型注册和旧工厂。历史规格和入口原位保留，V3 的调用图排除速度、噪声回归、SelfFM、SI 伪耦合、额外边界端点和 identity-NCE。

| 历史位置 | 已核对的行为和 V3 处理 |
|---|---|
| `73da53b0` 的 `models/sb_model.py` | UNSB 以随机端点推进传输。沿用 E 的双拼接接口、展平 logsumexp、平方项和源码版 τ 系数。原模型仍可从 main 的该提交获取。 |
| `2043ae23` 至 `d257d049` | V1 的共享速度、干净 Cycle/SelfFM、原训练验证记录和 301 步短验收保留在历史。 |
| `777f94fa`、`cf91d10a`、`39013912` | V2 改为随机位移和确定性噪声回归，随后采用余弦网格、最终预测裁剪评分。V3 保留最后一项。 |
| 本地 V2 `11c58708` 与远端 `556cc8a1` | 两边共同祖先 `3c5f837e`。本地另有 2 个 IXI 构造提交，远端另有 7 个消融、续训、监控、warmup 和数据提交。V3 从本地尖端建立，未合并或移动 V2 分支、main 和 AutoDL 标签。 |
| 实验与日志 | 复核 cut、无熵消融、时间步和 easy 多种子记录。历史 cut 20261018 的 raw 指标与随后裁剪指标不可直接排名。按最近 easy seed4 的 options 继承 N=5、τ=.005、GAN=1.2、SB=.1、LR=.0002。MIND 与 NCE 依新规格关闭。 |

以下旧行号均以 `11c58708` 为准。V2 的 `models/networks.py:123` 为共享 G，`models/bridge.py:6` 为余弦时间；`models/flow_sb_model.py:81,136,206` 独立抽时、干净边界、V2 SB 和 SI 调度与 V3 冲突，故走新模块。旧 `data/ixi_dataset.py:36` 不提供患者身份，`data/build_ixi_append.py:84` 附近会联合两种模态筛选视野，不用于 V3 训练。旧 `util/evaluation.py:29` 已导出真实状态 PNG，但按批取首张且仅保留最终 NPY，故只复用可信的单图指标和固定窗保存。根目录 `train.py:15` 和 `test.py:12` 继续对应 V2。相邻 UNSB 及理论目录未修改。

## 公式与代码

| 设计稿 | 模块 | 实施要点 |
|---|---|---|
| 式 3–11 | [unit.py](../flowsb/unit.py)、[paths.py](../flowsb/paths.py) | 两 G 各自学习 μ、logvar。唯一图像通路是 z。局部整数索引经原时间 MLP，在两侧残差的归一化后注入。任意 eval 调用保持随机。 |
| 式 12–16 | [latent.py](../flowsb/latent.py) | 只匹配聚合分布。完整 CHW 视为一个向量。2N 个 CPU FP32 队列，容量默认各 9 个命中的全局迭代。 |
| 式 17–22 | [scorers.py](../flowsb/scorers.py)、[pretrain.py](../flowsb/pretrain.py)、[objectives.py](../flowsb/objectives.py) | 两个时间条件域 PatchGAN 沿用 LSGAN。DT 二分类取两类期望均值，DC 取两类期望之和。正类依次为 T2 和同图同层。DC 用多尺度共享空间特征的绝对差和乘积。 |
| 式 23–26 | [objectives.py](../flowsb/objectives.py) 的 energy 和 [model.py](../flowsb/model.py) 的 objective | 每个 E 只用于真实起点主路，P 与 P′ 分别为当前状态和预测端点拼接。A=mean E(P,k,P)，C=logsumexp(flatten E(P,k,P′))。优化 E 时为 −A+C+C²。G 阶段取 τ×[mean((Xk−fake)²)−(1−k/N)(A−C)]。只在本 rank 展平。 |
| 式 27–32 | [paths.py](../flowsb/paths.py) 的 prepare_call 与 [model.py](../flowsb/model.py) 的 prepare | 内部 l=N−k−2，末步 l=N−1。反向起点等于本次正式 fake 的截断值。反向重建 L1 只更新本次反向 G。直接循环另抽 ε，在不截断 fake 的情况下调用反向 G 的 0 时刻，仅计算 L1。 |
| 式 33–43 | [objectives.py](../flowsb/objectives.py) 的 path_terms、cycle_vjp 与 [model.py](../flowsb/model.py) 的 accumulate | 主侧 r=k/N，反侧 r=1−l/N，直接循环反侧 r=1。用各自的 w 和 b，实际后继对端点梯度系数为 w×b^(1−α)。直接循环分别给两组参数乘 wC，不串乘，不注册共享 hook。 |
| 工程规格 §9 | [distributed.py](../flowsb/distributed.py)、[train.py](../flowsb/train.py)、[storage.py](../flowsb/storage.py) | rank 0 广播时间，共同初值，独立样本与噪声。VJP 和普通梯度在两组后一起归约。每类对称更新组一套 Adam 和 scaler。 |
| 工程规格 §10 | [evaluation.py](../flowsb/evaluation.py)、[test.py](../flowsb/test.py) | GPU 上逐样本独立噪声流。保存桥采样后状态、单独参考、切片和患者指标，只构造所选 G。完整检查点反序列化到 CPU 后取 G 权重，推理不构建 critic。 |

### 上游和继承边界

核对 [NVIDIA UNIT 官方源码](https://github.com/mingyuliutw/UNIT/blob/28d5982934e9abf4dbdaaa72650bdd3a128b5519/networks.py) 的 VAEGen、ContentEncoder、Decoder、ResBlocks、ResBlock、Conv2dBlock、LayerNorm。按 [上游许可证](https://github.com/mingyuliutw/UNIT/blob/28d5982934e9abf4dbdaaa72650bdd3a128b5519/LICENSE.md) 保留 NVIDIA 2018 版权，改编的 unit.py 采用 CC BY-NC-SA 4.0。固定 MRI 的 7×7 输入、4×4 步长 2、残差组、最近邻上采样及 5×5 卷积、CHW 样本标准差归一化、7×7 Tanh。省去多种未使用的归一化与激活工厂。去掉固定方差、设备绑定和均值推理，两个独立 1×1 头从相同空间特征得到参数，指数与重参数化在 FP32 计算。无 UNIT 自然图像权重和跨域共享潜变量。保留原 UNSB 衍生的时间嵌入、条件 D/E、PatchProjector 和可选 MIND、Sobel。两个方向分别有独立的 NCE 投影器，仅在非零权重时创建。

### 路径和更新顺序

1. [数据清单](../flowsb/data.py) 先审计患者划分，再构建每域的主流与辅助流。按轮次独立排列，等长分片，增强可由游标重建。原始数据导出仅使用各域自己的前景选择训练切片。真实对齐关系仅进入评价。
2. 同一次迭代使用同一 k 和 l。每步 b=1/(N−i)，桥方差 τ(1−b)/N，末步直接取端点。历史全部停止梯度。缓存局部输入、端点及独立 ε/ξ，在同一组 G 参数下重放，日志记录最大误差。共享 ε 开关只对单条路径生效，不固定 z。
3. 两个域判别器各对真实 k、真实 l、主路假端点和另一组反向重建取 1/4。k=l 时复用无随机层的真实判别；数学上等价于同一项权重 1/2。E 更新截断两份拼接。DT 永久冻结。DC 默认冻结 5 轮，随后 10 轮把生成项权重线性升至 0.5，真实项始终保留。比例实现为分层期望的混合权重，避免 batch=1 取整丢失某类。每一层均有等量正负。
4. DC 的真实对只用域内同图增强、同患者其他层或不同患者相近层。生成对用真实锚与两种桥后继，内部点还用两个同全局位置后继。负例替换为同域、同轴、同路径类型、同局部时间的已知不同源辅助状态。无合法负例时按实际全局数量跳过或归一。不同域的真实同患者关系从未充当标签。解冻后独立优化 DC，评分时冻结参数并保留对输入的梯度。验证时固定内部训练留出样本，额外记录真实与生成对，和配准验证分开。
5. 两组依次重放并各累积一半梯度。主/辅端点均可通过 E 向主 G 反传。GAN 及 rec 在端点乘权。prog 与 pi 走域代理，anchor 与 id 走样本代理。pi、id 仅内部点存在，prog 和两个 anchor 保留至末步。直接循环仅作独立参数 VJP。两组之间无 step、清梯度或入队。两 G 共用一个包含独立参数组的 Adam，同步进退。
6. 每个正式 z 对只读历史计算在线 MMD。同一调用批内共享一组独立正态参考，当前样本逐一与相同历史及先验比较再平均。带宽默认为 0.5、1、2，距离除 CHW。历史未满只缓存，满后可按命中数 warm-up。在线式已有 B 倍梯度补偿，两类统计都允许负值。每个键仅在 G 成功后由 rank 0 独立 RNG 按候选数量均匀选一项，owner 广播选中张量。历史、SB 辅助、直接循环均不入队。全局排序一致，rank 0 的代表选择 RNG 随快照保存。
7. 先统一梯度存在掩码，全局未使用参数留 None。AMP 对循环与其他项使用同一尺度，统一 unscale，按设备和类型约 25 MiB 分桶 SUM/world_size，检查归约后有限性并全局同步。未使用 DDP 自动 reducer。G 跳步不提交 FIFO。LR 由各组成功更新计数和保存的预算计算。主快照包含模型、所有优化组、预训练信息、margin、队列、sampler 游标、每 rank 随机状态和源码 commit。模型初始值及恢复状态跨 rank 校验，公共文件由 rank 0 原子替换。

### 工程选择和成本

- 两组顺序构图让同时驻留的可微主路、辅助、反向、循环调用约为单组 4 份；并列保留两组约为 8 份。历史长度只增加前向次数，不保留全程激活。仍有两组截断缓存、判别器激活、参数梯度及优化器状态。实际代价包括 critic-first 重放与额外 VJP，未测得完整训练的显存降幅。
- 正常路径只算在线核，诊断周期才算完整 U 和额外 VJP。Gram 距离避免 B×B×d 差张量。默认 256×64×64 每份 4 MiB，10 个键各 9 份，CPU 历史上限 360 MiB，不含临时样本。每步命中 2 或 4 个键，每个仅广播一份高维 z。全局同步的运行代价待多卡实测。
- 默认每 500 步记录额外的端点损失梯度范数、域/样本余弦及重复采样响应。低频梯度范数的坐标是端点或 z，完整参数梯度范数按 G 分开记录。主路与同时间辅助路给出 μ 的批间方差监测，仅在 SB 开启时计算。数值日志不构造虚假的统一加权标量。计时包含主机阶段时间和 CUDA 事件，梯度归约时间含有限性检查，不能解释为纯网络传输。
- 确定性 CUDA 模式下等价地用切片拼接实现边界反射/复制。等分空间分桶时 DC 的自适应平均池化改为相同核与步长的平均池化。非整除尺寸的自适应池化在部分旧 CUDA 环境下可能报确定性错误。修改原因及逐位恢复结果见[验收报告](V3_VERIFICATION.md)。
- 多种子采用按样本、方向和种子生成的 BLAKE2b 独立随机流。以单样本内核换取与 batch 组合无关的随机结果。跨进程只汇总标量记录以计算患者和切片统计，不全收集图像。超大规模测试需评估结果表和原始状态的存储成本。

### Git 追踪

代码阶段依次为 `19d5597e` 仅从 V3 索引移除旧 PNG、`0e672688` 生成器与概率核心、`211a5099` 数据与预训练、`139a58ec` 镜像优化、`df7498ff` 恢复与评价、`6c828bb4` DC 归一与诊断、`91488650` 确定性与分布式验收、`7cfd2dab` AMP 掩码与消融。到代码验收点，排除 dataset 的 `git diff --stat 11c58708 7cfd2dab -- ':!dataset'` 见 [变更统计](v3/diffstat.txt)。原已跟踪的 31,600 张 PNG 在本地仍保留，V3 索引只保留 dataset/.gitignore，历史未重写。用户未提交的路径偏好、频谱脚本、命令记录和研究原稿未计入改造提交。
