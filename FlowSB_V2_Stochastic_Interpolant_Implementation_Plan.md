# FlowSB V2：随机插值修正的代码改进方案

日期：2026-10-18。状态：**设计稿，尚未实施**。

本方案以 FlowSB1 的现有实现为基础，将新的随机插值推导落实为一次范围明确的模型升级。本轮只新增本文件；下文的代码、测试和训练操作均为后续实施内容。

## 1. 依据、基线与实施边界

- 工作仓库：`F:\AI\FlowSB`。相邻的 `F:\AI\UNSB` 继续保留为原始对照。
- 代码基线：分支 `codex/flowsb-v1`，提交 `d257d049710f2ceaa9927602752bbb18093848e8`。
- 数学依据：[FlowSB_Stochastic_Interpolant_Derivation.pdf](F:/AI/Theory/FlowSB/FlowSB_Stochastic_Interpolant_Derivation.pdf)，14 页，2026-10-18 版本；SHA256：`BBB3358F4C60505A503E754821C17DE38E3DE7FC25D19D65D28A854E689C5BF1`。
- 已有规格：[V1 设计文档](F:/AI/FlowSB/UNSB_Bidirectional_Shared_Flow_v1.md)。与新推导不一致的数学约定由本方案替代，其余工程行为继续保留。
- 检查时已有用户改动：`options/flow_options.py` 将默认数据目录改为 `./dataset/IXI_png`；另有未跟踪的 `monitor.ipynb` 和 `train command.txt`。这些内容不纳入本次文档提交，也不回滚。

本次实现目标是：**保留共享随机位移生成器，通过一个确定的噪声预测分支修正双向条件终点，并增加与共同伪端点耦合对应的均值回归、噪声回归。**

接受以下工程边界：

1. 保证构造中的双向平均漂移关系，不要求有限步随机过程完全时间反演。
2. 保留随机潜变量和原条件桥噪声，不新增条件方差学习、后验分布匹配或独立的正反向生成器。
3. 保留干净直线 SelfFM 和确定性 Cycle，作为辅助约束；不将它们宣称为含噪统计回归的严格等价目标。
4. 保留 UNSB 的对抗与熵代理训练方式，不引入新的 OT 求解器，也不将当前熵代理解释为精确 KL。
5. 保留单模型仓库、单卡训练、现有环境和依赖。多卡、AMP、训练框架迁移、监控重构不属于本轮。

## 2. 必须保持的 V1 工程行为

| 部分 | 保持内容 |
|---|---|
| 位移生成分支 | 原两次下采样、条件残差块、两次上采样、线性输出；原时间条件和潜变量调制；原 NCE 特征接口 |
| 双向约定 | A 为规范时间 0，B 为规范时间 1；同一个 G 预测规范 A→B 位移，不加入方向标签 |
| 时间网格 | 默认 `[0, 0.5, 0.74, 0.86, 0.94, 1]`；反向使用逆序；均使用真实时间值 |
| 随机桥 | 每步重新抽取生成潜变量和桥增量噪声；条件桥方差不变；最后一步桥增量噪声为零 |
| 前缀采样 | `no_grad`，不反向传播整条轨迹；当前生成结果重新前向并保留梯度 |
| D/E | 两个方向各自的 D、E；独立第二数据流；原判别器及熵代理形式 |
| 原损失 | GAN、SB、MIND、SelfFM、Cycle；可选 NCE、Sobel；保留原权重的初始设置 |
| 优化 | 三个优化器 G/D/E；双向累积梯度后仅更新一次 G；不新增第四个优化器 |
| 数据与评估 | 非配对训练、同名验证；归一化、PSNR/SSIM、越界统计及 best 评分规则不变 |
| 保存 | 完整训练状态、原子替换、随机状态、epoch/batch 游标、验证图像和 JSONL 格式继续使用 |

“保留”指维持职责和数值定义。所有依赖随机终点的调用，必须统一使用新终点公式，不能局部更新。

## 3. 数学量与网络输出的唯一对应

为避免与域 A 和判别器 D 混淆，代码将随机位移记作 `displacement`，端点位移标签记作 `target_displacement`。

| 数学量 | 代码含义 | 是否需要直接预测 |
|---|---|---|
| $A_\theta(t,x,Z)$ | `G(x, t, z)`，保留 V1 单图像形状的随机位移输出 | 是 |
| $a(t,x)=\mathbb E[X_1-X_0\mid X_t=x]$ | `G` 对独立潜变量的均值所拟合的统计量 | 用均值损失学习，不新增均值输出头 |
| $\eta(t,x)=\mathbb E[\xi\mid X_t=x]$ | `noise_prediction`，确定的图像形状输出 | 是，新增噪声分支 |
| $s(t,x)=-\eta(t,x)/\gamma(t)$ | 中间密度的 score | 由噪声预测表达；主训练/采样无需显式除法 |
| $b=a-\frac{\tau}{2}(1-2t)s$ | 概率流速度 | 本轮不新增概率流 ODE 采样器 |
| $u_F=a+\tau ts,\ u_B=a-\tau(1-t)s$ | 两方向平均规范漂移 | 通过修正终点实现 |

其中：

$$
\gamma(t)=\sqrt{\tau t(1-t)}.
$$

本版 G 的随机输出对应 PDF 中的 $A$，其均值对应 $a$。**不能把该输出直接当成 $b$，然后使用 $\pm\tau s/2$ 修正。**

区分三种随机量：

- `z`：生成器潜变量，控制随机位移表示。
- `xi`：人工随机插值的标准高斯噪声，是噪声回归标签。
- `bridge_noise`：实际滚动采样中每一步的标准高斯增量。

三者分别抽取。不能用潜变量或最后一步桥增量替代 `xi`。

## 4. 网络改动：保留位移分支，新增不接收 Z 的噪声分支

### 4.1 确定的结构方案

继续使用一个 `VelocityGenerator` 实例，并保留原 `stem`、`down`、`residual`、`up`、`time`、`latent` 的模块名称和位移计算顺序。新增 `noise_head`，仍归属于 `model.G`。

结构为：

```text
x ── 原 stem / down ── 共享图像特征 H(x)
                         ├─ 原 residual(H, time, z) ─ 原 up ─ displacement
                         └─ 新 noise_head(H, time) ────────── noise_prediction
t ── 原 time embedding ──┘
z ── 原 latent embedding ── 仅进入原位移残差分支
```

噪声分支具体采用：

1. 与位移分支共用潜变量注入前的 `stem/down` 和时间嵌入。
2. 新增两个时间条件残差块，通道数为 `4 * ngf`；采用与原块相同的卷积、InstanceNorm、残差连接和归一化后时间注入，省去潜变量 scale/shift。
3. 新增与原两级上采样同规格的解码器，输出单通道、无 Tanh 的噪声预测。
4. 新分支残差块数量由 `noise_blocks` 保存，默认 2。噪声分支不另设一套宽度、归一化或架构选择参数。
5. 维持原初始化方法；通用初始化结束后，仅将噪声分支最后一个输出卷积的权重和偏置置零，使初始修正为零。首步不要求该分支所有深层参数都有非零梯度。

原位移路径的计算不变。可以抽取一个私有解码器构造函数来避免两份上采样定义，但必须保留原 `up` 的层序号及 state_dict 键名。

不能直接在受 Z 调制的原最终特征上增加一个卷积，并把输出当作确定的 $\eta(t,x)$。本方案通过在 Z 注入前分叉，保证固定 $(x,t)$ 下噪声预测不随 Z 改变。

### 4.2 最小接口

保留：

```python
G.forward(x, time, z, encode_only=False)  # 位移或原 NCE 特征
```

新增：

```python
G.forward_fields(x, time, z)  # (displacement, noise_prediction)，共享一次编码
G.predict_noise(x, time)     # 确定的噪声预测，便于测试和诊断
```

三个入口复用相同的编码、时间嵌入及分支计算函数，不复制完整 forward。原 NCE 特征列表的顺序、通道及含义保持不变。

所有新参数位于 `G.noise_head.*` 内，由现有 `optimizer_G` 管理。共享编码器会收到原生成任务和新回归任务的梯度，这是一次联合训练，不承诺各损失的独立最优解能同时达到。

## 5. 修正终点与桥转移

### 5.1 直接计算端点，避免 score 除法

由 PDF 式（69）、（70）、（85）直接得到：

$$
\hat x_1=x+(1-t)A_\theta(t,x,z)-\gamma(t)\hat\eta_\theta(t,x),
$$

$$
\hat x_0=x-tA_\theta(t,x,z)-\gamma(t)\hat\eta_\theta(t,x).
$$

两方向的端点修正都是 $-\gamma\hat\eta$。负号不能随方向翻转。它们满足：

$$
\hat x_1-\hat x_0=A_\theta,
\qquad
(1-t)\hat x_0+t\hat x_1=x-\gamma\hat\eta.
$$

在 $t=0$ 的正向源边界和 $t=1$ 的反向源边界，$\gamma=0$，直接恢复 V1 边界映射。主执行路径不计算 `noise_prediction / gamma`，不需要加入 epsilon 改写数学分母。

`models/bridge.py` 保留原 `endpoint` 作为干净端点公式，新增：

```python
corrected_endpoint(state, time, displacement, noise_prediction, tau, forward)
```

函数只负责 `endpoint(...) - gamma * noise_prediction`。输入时间为每个样本的真实时间，广播规则沿用 V1。

### 5.2 转移改为接收已修正终点

保留 `transition` 名称，将第四个参数从 `velocity` 明确改为 `target_endpoint`。设

$$
h=|t_{next}-t|,\qquad
r=\begin{cases}1-t,&t_{next}>t,\\t,&t_{next}<t,\end{cases}
\qquad \alpha=h/r.
$$

则统一转移为：

$$
x_{next}=x+\alpha(\hat x_{target}-x)
+\sqrt{\tau h(1-\alpha)}\,\epsilon.
$$

这样只改变条件均值来源，保留原时间网格、条件方差和末步零桥噪声。所有调用和测试一并改为新参数语义，不能继续把原位移张量当终点传入。

保留 V1 对方差浮点舍入的 `clamp_min(0)`，不再增加额外裁剪、方差系数或自适应步长。采样只在尚有目标方向剩余时间的节点调用该函数，因此不需要在内部补任意分母常数。

### 5.3 所有随机终点入口同时更新

以下位置统一使用 `forward_fields → corrected_endpoint`：

- `sample` 中每一步的终点，包括用于训练的前缀、验证及测试。
- `prepare_direction` 中用于 D/E 的 `fake`、`fake2`。
- `generator_loss` 中重新计算、保留梯度的 `fake`、`fake2`。
- GAN、SB 传输代价和熵代理、MIND、可选 NCE/Sobel 所使用的随机节点终点。

源边界生成、SelfFM、Cycle 继续使用原 G 位移入口和干净 `endpoint`，无需计算噪声分支。

### 5.4 确定性分析模式

保留现有 `--deterministic` 的含义：固定同一个 Z，关闭桥增量噪声；V2 中仍使用修正后的条件终点。这只是 V2 的确定性采样诊断，不能标成概率流 ODE，也不能与“关闭 score 修正”混为一谈。

SelfFM/Cycle 仍然是单独的干净边界辅助分支，不通过这个多步诊断模式计算。

## 6. 共同伪端点耦合与新增训练数据

### 6.1 复用现有边界生成结果

不增加真实配对数据，不增加 A→B→A 作为伪端点采样的必要步骤。

复用本步 `prepare_direction` 已在 `no_grad` 下计算的 `boundary`：

- 正向：$(x_0,x_1)=(x_A,\operatorname{sg}(T_F(x_A,z_{teacher})))$。
- 反向：$(x_0,x_1)=(\operatorname{sg}(T_B(x_B,z_{teacher})),x_B)$。

两个方向都按规范的 `(x0, x1)` 顺序保存，标签始终为 `x1 - x0`。反向标签不能额外取负号。

共同训练耦合固定取 PDF 的 $\lambda=1/2$：

$$
\nu_{train}=\tfrac12\nu^++\tfrac12\nu^-.
$$

两个方向的伪端点均在当前 G 更新前生成，在本次统计回归中视为常量。D/E 更新不会改变这些端点。下一次训练迭代重新生成，不维护长期伪配对缓存、不新增 EMA 教师。

生成端点早期不必已经精确匹配目标域；这时 $\nu_{train}$ 只是当前训练耦合。不得把理想边缘分布条件当作实际训练中已经满足。

### 6.2 统计回归时间与插值

原 GAN/SB 前缀节点仍按各方向原策略独立抽样。

新增统计回归使用统一的规范时间集合 `self.times[1:-1]`，默认即 `{0.5, 0.74, 0.86, 0.94}`，对其中节点均匀抽样。两个方向使用同分布的时间采样；可在本步共用同一个按样本抽取的 `t_aux`，分别抽取插值噪声。

保留 V1 的单步调试能力：`num_timesteps=1` 时没有内部节点，新回归时间固定使用 `0.5`。这是明确的单步辅助训练约定，不改变该模式的两端点采样网格。此时实际一步生成的修正系数为零，该模式不能验证多步噪声修正的生成效果。

对于每个已停止梯度的端点对，生成：

$$
\xi\sim\mathcal N(0,I),\quad
x_t=(1-t)x_0+tx_1+\gamma(t)\xi,\quad
D=x_1-x_0.
$$

`x_t`、`D` 和 `xi` 均作为固定训练数据。均值回归与噪声回归使用这一批相同的端点和插值，不从实际滚动前缀中直接提取“最后一次噪声”充当监督。

## 7. 新增损失：保持随机位移的均值目标

### 7.1 均值回归

对固定的 `(x0, x1, t, xi)`，独立重采 `z1`、`z2`，两者也独立于产生伪端点的 `z_teacher`。定义

$$
A_1=A_\theta(t,x_t,z_1),\qquad A_2=A_\theta(t,x_t,z_2),
$$

$$
L_{mean}^{dir}=\operatorname{mean}_{batch,pixels}[(A_1-D)(A_2-D)].
$$

这是 PDF 式（82）的像素平均实现。对两个独立 Z 取期望，等于位移均值对 D 的平方风险。与 V1 一样使用逐像素平均，量纲缩放通过损失权重管理。

必须保留以下语义：

- 两次学生输出都反向传播，不 detach 任意一项。
- 不改为单样本 MSE 或有限样本均值的普通 MSE；后两者会额外惩罚潜变量方差。
- 单次交叉乘积可以为负，不能取绝对值或 `clamp_min(0)`。
- 该目标不强制位移随机方差非零，也不确定完整条件端点分布；保留 Z 不等于证明学到了有效多样性。

### 7.2 噪声回归

$$
L_{noise}^{dir}=\operatorname{MSE}(\hat\eta_\theta(t,x_t),\xi).
$$

噪声分支只接收图像和时间；不接收端点、生成标签 D、实际 xi 或潜变量 Z。一次 `forward_fields(x_t, t, z1)` 同时得到 `A1` 和噪声预测，再用原 `G(x_t, t, z2)` 得到 `A2`，避免重复运行噪声分支。

### 7.3 双向总损失与权重

保留原每方向生成损失 `L_old_dir` 的各项形式和权重，只有其中随机终点替换为修正终点。

新增统计损失显式按共同耦合平均：

$$
L_{mean}=\tfrac12(L_{mean}^{AtoB}+L_{mean}^{BtoA}),
\qquad
L_{noise}=\tfrac12(L_{noise}^{AtoB}+L_{noise}^{BtoA}).
$$

总生成器目标：

$$
L_G=L_{old}^{AtoB}+L_{old}^{BtoA}
+\lambda_{mean}L_{mean}+\lambda_{noise}L_{noise}.
$$

新权重默认 `lambda_mean=1.0`、`lambda_noise=1.0`，作为初始验证配置，并非已验证最优值。原 GAN/SB/MIND/FM/cyc/edge/NCE 默认权重保持不变。

统计回归单独返回加权损失和日志，不把未乘 1/2 的两份方向损失直接塞入现有通用损失求和而重复计权。

### 7.4 梯度规则

| 计算 | 梯度处理 |
|---|---|
| 实际轨迹前缀、D/E 使用的生成样本 | 延续 `no_grad` |
| 新回归的伪端点、插值、位移与噪声标签 | 全部停止梯度 |
| 均值交叉损失的两次学生 A | 两项都保留梯度 |
| 噪声回归预测 | 保留噪声分支和共享编码器梯度 |
| 用于 G 更新的修正终点 | A 和噪声预测两条路径都保留梯度 |
| SelfFM | 干净教师位移及插值停止梯度，学生位移保留梯度 |
| Cycle | 两次边界位移调用及中间生成图保留梯度 |

默认不额外冻结噪声分支，也不在 GAN/SB/MIND 的当前修正终点中 detach 噪声预测，维持原“优化当前生成结果”的训练方式。因此噪声分支同时受到噪声回归与生成任务约束；它是受监督的联合优化近似，不承诺始终等于统计最优 score。

## 8. SelfFM、Cycle 与原有其他损失

### 8.1 SelfFM 完整保留

正向边界教师：

$$
D_F=\operatorname{sg}(G(x_0,0,z)),\quad
\bar x_s=x_0+sD_F,\quad
L_{FM}^{F}=\|G(\bar x_s,s,z)-D_F\|_1.
$$

反向边界教师：

$$
D_B=\operatorname{sg}(G(x_1,1,z)),\quad
\bar x_s=x_1-(1-s)D_B,\quad
L_{FM}^{B}=\|G(\bar x_s,s,z)-D_B\|_1.
$$

延续 V1 的连续均匀 `s` 抽样、相同潜变量、教师与插值 detach。这里不预测噪声、不应用 score 修正、不增加噪声监督。

新增统计回归使用内部离散节点；SelfFM 继续连续取时。这两个时间采样用途不同，不必合并为一个通用采样器。

干净端点使 SelfFM 定义合理，但不能证明它与含噪条件均值目标具有共同最优解。主方案保留它，通过后续消融判断权重；不以这一限制为理由提前删掉该分支。

### 8.2 Cycle 完整保留

仍采用边界映射 `TF(x,z)=x+G(x,0,z)`、`TB(x,z)=x-G(x,1,z)`，往返固定同一个 Z、无桥噪声，两次调用都反传。不得把修正后的多步随机循环替换进现有 Cycle。

### 8.3 GAN、SB 与结构损失

- GAN：随机节点修正终点与源边界终点仍各占 1/2；D 的真实/生成图时间条件不变。
- SB：仍为 `pixel_MSE(state, corrected_fake) - 2 * tau * remaining_time * entropy_proxy`。
- E：仍使用原两组独立样本和原 `positive - logsumexp(negative)` 统计；平方正则保留。
- MIND/Sobel：仍将修正终点与该路径的原始源图比较。
- NCE：原特征接口及配置保持，生成图换成修正终点。

第 10 节的精确熵正则耦合目标说明理论联系。本轮继续保留 V1 的实际熵代理，既不增加第三个 E，也不声称该代理精确估计了共同耦合的 KL。

## 9. 一次训练迭代的明确顺序

在 `FlowSBModel` 增加一个职责单一的 `interpolant_loss` 方法，负责固定端点对上的两项回归，不负责实际轨迹生成。

```text
1. 读取原两个独立非配对数据流。
2. prepare_direction(AtoB/BtoA)：
   - 用新采样公式生成停止梯度的前缀；
   - 准备修正 fake/fake2 和原干净 boundary；
   - 保留 boundary 作为本步伪耦合教师。
3. 原顺序更新两方向 D/E，随后冻结 D/E 参数。
4. optimizer_G.zero_grad(set_to_none=True)。
5. 从共同内部节点抽取 t_aux。
6. 逐方向：
   a. 重新计算当前 G 的原生成损失，随机终点采用新修正；
   b. backward 原生成损失，释放这部分计算图；
   c. 从本步冻结的 boundary 构造规范端点对、xi、x_t、D；
   d. 独立抽 z1/z2，计算均值交叉损失和噪声 MSE；
   e. backward 0.5 * (lambda_mean * mean + lambda_noise * noise)；
   f. 日志只保留 detach 后的标量。
7. 计算梯度范数，optimizer_G.step() 一次。
8. 交回原 train.py，按既有频率记录、保存和验证。
```

此顺序使新回归图与该方向原 GAN/SB/FM/Cycle 图不同时驻留，避免为新增两次学生前向而抬高主损失的峰值显存。不使用 `retain_graph=True`，不跨迭代缓存有梯度张量。

两个方向和新旧损失全部反传结束前，不更新 G。新分支共享同一个 G 优化器和学习率调度，保持原恢复训练结构。

## 10. 参数、日志、验证与检查点

### 10.1 参数变更最小化

| 参数 | 默认值 | 用途 |
|---|---|---|
| `--noise_blocks` | 2 | 新噪声分支的时间残差块数量 |
| `--lambda_mean` | 1.0 | 新条件均值回归权重 |
| `--lambda_noise` | 1.0 | 新噪声回归权重 |

新实验默认名称改为 `flowsb_v2_si`，避免写入 V1 的同名目录。其余默认值，包括用户已改过的 `dataroot`，保持当前工作树设置。

不新增方向标签、动态噪声方差、score 系数缩放、网络工厂或多采样后端。数学中的 $\tau$ 继续共用于插值噪声、桥噪声和熵系数。

`lambda_noise=0` 只表示关闭噪声回归，**不表示关闭终点修正**；该分支仍可能受到生成损失训练。`lambda_mean=0` 同样只用于消融，不再具备该均值回归监督。

### 10.2 日志兼容

保留现有字段及 `train.jsonl`、`validation.jsonl` 结构。`G` 变为含新损失的总生成器损失，`grad_norm` 包含 G 内新噪声分支参数。

新增少量标量：

| 字段 | 定义 |
|---|---|
| `AtoB/mean`、`BtoA/mean` | 未乘权重的方向交叉损失；允许负值 |
| `AtoB/noise`、`BtoA/noise` | 对应方向伪端点插值的噪声 MSE |
| `SI/mean`、`SI/noise` | 各自方向均值，用于核对共同耦合总权重 |
| `SI/time` | 本批辅助时间均值；实际按样本时间用于计算 |
| `SI/displacement_variance` | 两方向平均的 `0.5 * mean((A1-A2)^2)`，仅用于观测潜变量影响 |
| `AtoB/correction_rms`、`BtoA/correction_rms` | 当前随机节点终点修正 `gamma * noise_prediction` 的 RMS |

保留 `velocity_rms` 旧字段名以兼容监控，但在文档中明确其统计的是原 G 位移输出。新增统计不保存完整图像张量或历史计算图。

验证仍保存原来的源图、实际逐步状态、目标图和未裁剪预测；默认随机采样、固定验证种子、验证后恢复 RNG/模式等行为不变。无需修改 `monitor.ipynb` 才能运行 V2。

### 10.3 检查点与版本边界

- 新噪声分支属于 `G`，现有 `model.state_dict()` 和 `optimizer_G` 自动包含其参数与优化器状态。
- V2 保存增加 `format_version=2`，新参数进入原 `options`；其余训练状态字段保持不变。
- 在运行时工具内集中 `load_checkpoint(path)`，用于 `train/test`：以 CPU 读取，检查版本并返回原 payload，避免两个脚本复制兼容逻辑。
- V1 无版本标记的检查点不允许通过 `--resume` 当成 V2 完整续训；给出一次明确的版本说明。不得 `strict=False` 静默漏载噪声分支或补默认参数继续跑。
- 本轮实现默认从头训练 V2，不新增 V1 权重迁移选项。后续如明确需要 warm start，再单独实现一次性权重转换；不作为当前主程序的多版本后端。
- `test.py` 原来提取 `G.*` 权重的方式会自然包含 `G.noise_head.*`；保持严格加载。独立测试模型必须在 `training=False` 时也构造噪声分支。
- V2 内部继续支持完整恢复与下一步复现；不能承诺 V1/V2 的随机数消耗或训练轨迹相同。

版本入口检查属于防止误恢复的必要边界，其他正常计算路径不新增重复 shape/finite/None 检查。

## 11. 逐文件改动清单

| 文件 | 计划改动 | 保持内容 |
|---|---|---|
| [models/networks.py](F:/AI/FlowSB/models/networks.py) | 新噪声分支、时间残差块、共享编码的三个入口；新输出层零初始化 | 原位移模块名称、计算路径、Z 调制、NCE 特征、D/E 结构 |
| [models/bridge.py](F:/AI/FlowSB/models/bridge.py) | 新增 gamma 与修正终点计算；transition 接收目标端点 | 干净 endpoint、时间网格、桥方差 |
| [models/flow_sb_model.py](F:/AI/FlowSB/models/flow_sb_model.py) | 全部随机终点统一修正；新增 interpolant_loss；均值/噪声损失、分阶段反传与标量日志 | 单 G、双 D/E、原损失、SelfFM/Cycle、三个优化器 |
| [options/flow_options.py](F:/AI/FlowSB/options/flow_options.py) | 三个新参数与 V2 默认实验名；更新必要帮助文字 | 用户已有数据路径修改、其他参数接口 |
| [util/runtime.py](F:/AI/FlowSB/util/runtime.py) | 写入版本号，集中 V2 检查点读取/版本判断 | 原子保存、RNG、JSONL、状态载荷结构 |
| [train.py](F:/AI/FlowSB/train.py) | 使用检查点读取入口；启动信息表明 V2 及总 G 参数量 | 主循环、调度、保存、验证、恢复游标 |
| [test.py](F:/AI/FlowSB/test.py) | 使用版本读取入口，说明 deterministic 的 V2 含义 | G 权重加载、输出路径、方向与评估接口 |
| [tests/test_flowsb.py](F:/AI/FlowSB/tests/test_flowsb.py) | 更新终点/转移断言；新增数学、梯度与恢复测试 | 仍适用的原回归测试 |
| [README.md](F:/AI/FlowSB/README.md) | 更新公式、模型语义、损失、恢复规则与启动命令 | 原数据、评估和目录说明 |
| [PROJECT_MEMORY.md](F:/AI/FlowSB/PROJECT_MEMORY.md) | 实施结束后记录实际完成与验证结果 | 不提前记录未执行的训练结果 |

不需要改动数据集实现、MIND/Sobel 实现、评估指标或 requirements。`util/evaluation.py` 的接口可直接继续使用。

本次交付仅本方案文件；上表不表示已经实施。

## 12. 后续验证标准

### 12.1 数学及接口测试

1. 修正终点的两条代数恒等式；源边界修正归零；零噪声预测时退化到 V1 端点。
2. 两方向内部节点漂移满足 `uF - uB = tau * score`，使用已知解析噪声预测构造测试，而非只比较两份相同实现。
3. 转移的条件均值和方差、反向符号、末步等于修正终点；噪声预测为零时与 V1 同输入结果一致。
4. 固定 `(x,t)` 改变 Z，位移可以改变而噪声预测严格不变；原 NCE 特征形状保持。
5. 独立高斯端点的解析条件均值和 score 测试，核对 `a/b/uF/uB` 的时间系数。
6. 用可控的独立潜变量或枚举对验证交叉损失的期望；普通 MSE 的额外方差项不可混入。

### 12.2 梯度与状态测试

1. 伪端点、插值与监督标签无梯度；两个均值学生输出均收到梯度。
2. 噪声损失能更新噪声输出层；输出层脱离全零后，梯度能到达噪声深层及共享编码。隔离测试先执行一次噪声更新，或显式设置非零输出权重，不能把零输出初始化造成的首步上游零梯度误判为断图。
3. 使用内部节点检查生成损失经修正终点能更新噪声分支；不能只在系数为零的源边界测试该路径。
4. 原 SelfFM 的同 Z、教师 detach；原 Cycle 的同 Z、两次调用梯度继续成立。测试应按职责捕获调用，避免依赖新增前向后的固定调用序号。
5. 新旧损失加权总和与日志一致，新增项的双向 1/2 不重复或遗漏；负 mean 样本值不触发错误。
6. 检查点包含噪声参数/优化器状态；CPU 下一次更新可复现；V1 检查点被版本入口明确拒绝。
7. 验证仍恢复 RNG 和训练模式；批量 2、默认五步、单步调试、可选 NCE/Sobel 均能运行。

### 12.3 验证性训练与质量对照

后续代码完成后，使用本地 UNSB 环境与 `IXI_png_cut`，显式设置数据目录，不依赖已指向完整数据集的默认值。先运行数学/梯度测试，再进行短程 GPU 训练、保存恢复和验证。

工程通过标准：损失和梯度有限；两项新回归真实参与更新；噪声分支参数被保存和恢复；显存没有随迭代持续增长；验证/恢复/图像保存正常。原 G 峰值约 4.3 GiB 只是历史基线，新增分支的显存与速度必须重新测量。

质量验证至少区分：

- V1 基线与 V2 主方案：相同数据划分、评价方法和明确的训练步数预算。
- V2 保留 SelfFM 与 `lambda_FM=0`：其他设置相同，观察含噪回归与干净直线先验的实际折中。
- 同一个 V2 检查点的正常修正与临时置零修正：在独立诊断代码中控制，使用相同随机种子，不为此增加永久多模型运行分支。

记录双向 PSNR/SSIM、越界比例、噪声 MSE、修正 RMS、位移随机方差及耗时/显存。噪声 MSE 下降不单独作为生成质量通过标准；默认小数据验证结果也不构成完整训练收敛结论。

## 13. 实施顺序与 Git 管理

后续实际编码从该文档所在提交建立 `codex/flowsb-v2-si` 开发分支，保留所有现有未提交用户修改。按以下范围提交，避免一次提交混入监控、数据或训练产物：

1. `feat: add deterministic noise branch and corrected bridge endpoints`：网络、桥公式及对应单元测试。
2. `feat: train shared displacement means and interpolation noise`：伪耦合、统计损失、梯度顺序、原损失接入与日志。
3. `feat: version stochastic-interpolant checkpoints and update entrypoints`：参数、恢复/测试入口、必要帮助文字。
4. `test: verify stochastic-interpolant training and resume behavior`：回归测试、README、实际验证报告及记忆更新。

分阶段提交应保持该阶段可检查，不要求在公式接口已变但调用者尚未更新的状态下创建可运行版本。可将第一、第二阶段的必要调用修改一起提交，以完整性优先。

只对本轮指定文件显式暂存，不使用 `git add .`。不改相邻 UNSB，不把旧训练/SSH 指令当作新的执行授权，也不在设计阶段启动训练。

## 14. 理论与工程结论的边界

本方案精确落实的是 PDF 中的统计场定义、双向修正系数、已知条件桥方差和回归目标。保留的工程近似包括：有限步随机端点仅要求均值关系、共同伪耦合随训练更新、SelfFM/Cycle 与统计回归联合优化、熵使用原代理估计。

噪声预测学习的是所构造随机插值的密度统计。实际少步滚动采样的分布可能与该插值分布不同，需通过实际生成验证衡量；这里不额外加入分布匹配模块改变本轮范围。

参考推导背景：

- [Stochastic Interpolants: A Unifying Framework for Flows and Diffusions](https://arxiv.org/html/2303.08797v3)：条件平均位移、噪声预测、score 与概率流速度的关系。
- [Unpaired Image-to-Image Translation via Neural Schrödinger Bridge](https://arxiv.org/html/2305.15086v2)：条件桥转移与 UNSB 熵正则训练框架。
- [Diffusion Schrödinger Bridge Matching](https://arxiv.org/html/2303.16852v3)：桥混合、平均漂移和 Markov 投影的适用范围。

实施验收以第 12 节的实际检查为准。本文件不声称已经修改网络、验证训练稳定性或改善生成质量。
