# FlowSB V3 评分器预训练研究方法

本研究单独测试 DT 和 DC。原预配准 PNG、正式训练入口、两种网络与损失保持不变。下列文献用于提出候选假设，数值参数来自本次小试设计。没有找到能直接套用于 FlowSB 的统一预训练合格准确率。

## 文献对试验设计的影响

| 问题 | 文献证据及本次取舍 |
|---|---|
| 哪些信息可以变 | [SimCLR](https://proceedings.mlr.press/v119/chen20j.html) 考察增强组合对表征学习的作用。[Tian 等](https://arxiv.org/abs/2005.10243) 强调要保留任务相关信息。DT 需要保留模态对比特征，DC 需要保持患者和层面身份。没有引入大范围裁剪、形变、强度反转或跨模态混合。 |
| 相邻层如何标注 | [PCL](https://arxiv.org/abs/2106.09157) 用层面位置缓解医学分割中的假负例。[Robinson 等](https://arxiv.org/abs/2010.04592) 研究负例难度控制。FlowSB 定义同患者同层面才同源，因此保留相邻层负标签，改变其出现频率。上述研究采用对比学习，本试验保留原二分类 BCE。 |
| 能否容忍极小错位 | [Sedghi 等](https://arxiv.org/abs/1804.01565) 在配准相似度学习中研究扰动与对称处理。[Zhang](https://proceedings.mlr.press/v97/zhang19a.html) 分析步幅采样引起的平移敏感性。这里分别检查单侧位移、双侧同移和相邻层受同样扰动时的判定，不能由此断言失效只来自下采样。 |
| 如何获得结构线索 | [Mok 等的多模态配准研究](https://openaccess.thecvf.com/content/CVPR2024/papers/Mok_Modality-Agnostic_Structural_Image_Representation_Learning_for_Deformable_Multi-Modality_Medical_Image_CVPR_2024_paper.pdf) 通过强度改变和解剖位置约束学习结构表示。[SynthSeg](https://proceedings.mlr.press/v121/billot20a.html) 使用宽范围对比度随机化做分割。这里只选可保留原图身份的增强，不合成模态，不增加编码器。 |
| MRI 扰动覆盖什么 | [TorchIO](https://docs.torchio.org/latest/transforms/augmentation/) 提供偏置场、噪声、Gamma 等变换。[多扫描仪 MRI 研究](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2021.708196/full) 讨论采集协议和设备造成的对比变化。用平滑乘性偏置、模糊和独立噪声做低成本近似，未模拟完整采集物理过程。 |
| 为什么观察梯度 | [Dhariwal 与 Nichol](https://proceedings.neurips.cc/paper/2021/file/49ad23d1ec9fa4bd8d77d02681df5cfa-Paper.pdf) 在带噪输入上训练分类器并用梯度引导扩散采样。FlowSB 使用原始 logit 差及 softplus，不具备相同的时间条件或理论保证。本次直接检查输入梯度范数、方向稳定性和评分漂移。 |
| 如何衡量精度 | [Metrics Reloaded](https://www.nature.com/articles/s41592-023-02151-z) 强调按任务选指标。[Guo 等](https://proceedings.mlr.press/v70/guo17a.html) 说明高准确率未必伴随良好概率校准。[同患者多观测研究](https://pubmed.ncbi.nlm.nih.gov/11719674/) 讨论患者内相关性。因此同时报告零阈值、AUROC、NLL、Brier 和按患者重采样的差值区间。 |
| 为什么不把同源判别等同于解剖正确 | [Cohen 等](https://arxiv.org/abs/1805.08841) 讨论医学图像转换中的结构幻觉。[STABLE](https://pmc.ncbi.nlm.nih.gov/articles/PMC12272260/) 单独研究非配对翻译的空间与定量保持。真实同模态自监督成绩无法代替生成路径上的结构验证。 |

## 人群、图像与随机性

只读取原 `IXI_APPEND/trainA` 与 `trainB` 预配准 PNG。先按历史抽样种子 17、18 排除原试验的 74 名患者。剩余 329 人按站点分层打乱，T1、T2 及三用途之间患者互斥。站点名使用原标识字段，未作为网络输入。每个模态的分配如下。

| 用途 | Guys | HH | IOP | 人 | 切片 |
|---|---:|---:|---:|---:|---:|
| 拟合 | 14 | 7 | 3 | 24 | 288 |
| 筛选 | 4 | 3 | 1 | 8 | 96 |
| 独立复核 | 7 | 4 | 1 | 12 | 144 |

每位患者在 x、y、z 三轴分别从可用连续层起点的前、后 1/3 各抽一对，层差为 1。合计 88 人、1,056 张 256×256 灰度图。所有负例都取自同域同轴。非相邻同患者例来自另一对，跨患者例在另一个患者中取近层。复核集中 144 对无向相邻层按两个方向使用，不能视为 288 位独立受试者。正式 val 和 test 未进入试验。

预训练采用 V3 的 Modality、SameSource，宽 16、深 4，Adam 学习率 .0002，β 为 .5/.999，FP32。每批每域 8 张，4 轮共 144 次更新，各方案重置同一初始化并复用全局顺序。缓存图像以消除重复磁盘解码。真实模态平衡 BCE、DC 两类 BCE 期望之和与原实现相同。网络未接触生成器输出或真实跨域对应信息。

## 增强及消融

- `base` 沿用 Gamma 0.75–1.25、幅度 0.82–1.18、偏置 ±0.12、独立高斯噪声 σ=.04，裁剪至 [-1,1]。DT 的 `plain` 不增强。`matched` 将 σ 改为每视图 U(0,.045)，`variable` 改为 U(0,.08)。名称只指噪声量级接近桥噪声。
- `rich` 在 variable 前对 [0,1] 图像乘 exp(B)，B 为 3×3 的 U(−.2,.2) 随机场双三次上采样，另以 30% 概率做 3×3 均值模糊。未调用第三方增强库。这个组合的结果无法分解为单一组件的因果效果。
- DC 默认三类负例等概率，`no_adj` 仅取另外两类，`noise08/noise10` 固定 σ=.08/.10。三视图分别取强度增强，共享同一锚点，正负候选视图接受相同的随机相对平移。仅第二侧移动，交换对称的比较器不区分输入顺序。使用反射边界与整数索引，不插值。
- `j1/j2` 分别用半径 1/2 像素的整数正方形，概率 2/3 均匀抽一个非零偏移，保留 1/3 对齐。半径为每轴上限。`j2_low` 将相邻比例降到 1/12，`j2_noise` 使用 variable，`j2_rich` 使用 rich。第一轮筛选后追加 `j1_hard/j2_hard` 提高相邻比例到 75%，`j1_rare/j2_rare` 将位移概率降到 25%，`j1_sparse_hard` 同时使用后两个设置，及 `noise10`。
- 训练时的相邻占比是目标概率，实际占比见 CSV。开发试验的几何增强、负采样比例和附加阈值均未更改正式 V3 默认值。

## 精度、鲁棒性与梯度口径

DT 用 logit ≥ 0 判 T2，DC 用 logit ≥ 0 判同源。二分类比较均按正负两类等权统计。NLL 为两类平均，DC 训练日志是两类之和。Brier 用 sigmoid 概率和二元目标之间的平方误差。AUROC 用并列秩平均。这里的概率评估只针对构造分布。

DT 的筛选指标 `floor` 为原图、σ=.03 未截断噪声、Gamma 1.4、亮度 +.16、对比度 ×.75、平滑偏置、轻度模糊和中心放大约 4.7% 共八种平衡准确率的最小值。额外测试背景、前景、低 Gamma 和 σ=.12。进度阈值 m=.1×(均值 B−均值 A)/5 仅从筛选患者估计。τ=.005、N=5 时，首步桥条件噪声标准差 √(.005×.8/5)≈.0283，故选 .03 测 |Δlogit|>m 比例。该探针只注入噪声，不能当作真实路径的进度违例率。

DC 固定锚点 Gamma=.8，比较原图、扰动图与同域负例。另用独立默认增强构成 `aug` 和 `adj_aug`。筛选取同图、增强同图、原相邻、增强相邻、异患者、同患者远层、右移 1、下移 1、右移 1 的相邻负例及 σ=.03 同图共十项正确率的最低值。另测双侧同移、半像素、对角和更大位移以及强噪声。`cross_auc` 直接比较横移 1 像素同图与未平移相邻层，二者是最容易发生判别冲突的样本。一般 AUROC 不能保证特定阈值下的表现。

额外诊断只在筛选集遍历候选分数，取使上述两组接受、拒绝率中较低者最大的阈值，在独立复核沿用。它不改变 BCE、logit、softplus 或网络参数。输入梯度对单张图取 L2，DC 对候选侧取梯度，同时测 softplus(−logit) 的梯度。背景用 x<−.9 粗略界定，余弦为原图梯度与加噪梯度的夹角余弦，均用于诊断。

复核时先对每位患者的 12 张切片和三个训练种子取平均，再在两个模态中各自有放回抽患者，重复 5,000 次。差值用相同患者配对，报告 2.5% 和 97.5% 分位。训练种子的差异另列。区间条件于这些模型和本次患者来源，不衡量重复抽取训练集、跨站点迁移或模型搜索的不确定性。

## 重现方法

在项目根目录按 [README](../README.md) 部署 IXI_APPEND 和环境。单卡用 `python` 指向已安装 PyTorch 的解释器。本机运行的是 Windows 下的 `F:/Environment/UNSB/python.exe -B`，OMP 线程为 2。下列是等价的 Bash 命令，拟合保存在 `results/v3_scorer_study`，脚本拒绝覆盖同名拟合目录。要复跑可给训练和评测命令都加上同一个新 `--out`，并给汇总命令传相同的 `--root` 和另一个汇总输出目录 `--out`。

```bash
export OMP_NUM_THREADS=2
python -B -m experiments.scorer_study --dt base plain matched variable rich --dc base j1 j2 j2_low j2_noise j2_rich noise08 no_adj
python -B -m experiments.scorer_eval --dt base plain matched variable rich --epochs 2 4
python -B -m experiments.scorer_eval --dc base j1 j2 j2_low j2_noise j2_rich noise08 no_adj
python -B -m experiments.scorer_study --dc j1_hard j2_hard j1_rare j2_rare j1_sparse_hard noise10
python -B -m experiments.scorer_eval --dc j1_hard j2_hard j1_rare j2_rare j1_sparse_hard noise10
python -B -m experiments.scorer_study --seeds 1 2 --dt base rich
python -B -m experiments.scorer_eval --seeds 1 2 --dt base rich
python -B -m experiments.scorer_study --dc base j1_sparse_hard j2_hard --seeds 1 2
python -B -m experiments.scorer_eval --dc base j1_sparse_hard j2_hard --seeds 1 2
python -B -m experiments.scorer_eval --dt base rich --dc base j1_sparse_hard j2_hard --phase confirm --seeds 0 1 2
python -B -m experiments.scorer_report
OMP_NUM_THREADS=1 python -B -m unittest discover -s tests -v
```

所有筛选和复核比较统一取第 4 轮。DT 额外记录第 2 轮作观察。先对种子 0 做 5 种 DT、8 种 DC 初筛，再做 6 种 DC 补充。按筛选集最弱项选 DT 的 `rich` 和 DC 的 `j1_sparse_hard`，另取 `cross_auc` 最高的 `j2_hard` 分析排序能力。这三个候选及对应原方案都增加种子 1 和 2。复核集只用于最终测量，各种子独立使用自己筛选集的阈值。试验分阶段进行，后期代码统一了相邻概率的写法。初筛的 `keep_adjacent` 是默认 1/3 抽中相邻后的保留概率，1 和 .25 分别等价于当前 `adjacent_rate` 的 1/3 和 1/12。

[训练](../experiments/scorer_study.py) · [评测](../experiments/scorer_eval.py) · [汇总](../experiments/scorer_report.py) · [单元检查](../tests/test_scorer_study.py)。实验权重为各轮的评分器 state_dict，不能直接传给正式训练的预训练检查点接口。未向正式训练接入候选策略。
