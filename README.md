# FlowSB V3

预训练默认使用 DT 的 `rich_log` 和 DC 的 R2。详见[分离变量实验](reports/V3_FACTORIAL.md)、[复现方法](reports/V3_FACTORIAL_METHODS.md)及[早期增强研究](reports/V3_PRETRAIN_STUDY.md)。云端预训练无需上传 `experiments/`。

严格非配对脑 MRI T1 ↔ T2 转换。V3 用两个独立的时间条件 Spatial VAE–ResNet 预测随机端点，通过像素空间高斯桥更新状态。训练、预训练、验证和测试均使用 `python -m flowsb.…` 入口。根目录 `train.py`、`test.py` 保留给 [V2](README_V2.md)。V1、V2 的检查点不能作为 V3 输入。

[配准 PNG 复测与相邻层对照](reports/V3_REGISTERED.md) · [改造说明](reports/V3_IMPLEMENTATION.md) · [检查和试训报告](reports/V3_VERIFICATION.md) · [最新测试日志](reports/v3_registered/unittest.log) · [显卡检查](reports/v3/gpu.json)

## 1. 获取代码与环境

历史分支曾跟踪数据。建议在新目录浅克隆，避免切换旧分支影响本地同名 PNG。V3 当前树不包含数据、预训练权重或实验目录。

```bash
git clone --depth 1 --branch codex/flowsb-v3 git@github.com:yccccs/FlowSB.git FlowSB-v3
cd FlowSB-v3
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-v3.txt
python -m unittest discover -s tests -v
```

上面是 Linux + Python 3.10 的候选环境。本机实测使用已有 Windows Python 3.8.20 与 torch 1.9.0+cu111，详见验收报告。V3 不依赖 torchvision。根目录 `requirements.txt` 属于 V2。若 AutoDL 已有适配 GPU 的 PyTorch，保留该 wheel，只安装 V3 依赖。V100 及需要 CUDA 11.8 的环境可改用下面的安装行，版本组合来源见 [PyTorch 历史安装命令](https://pytorch.org/get-started/previous-versions/)。

```bash
python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu118
```

先检查实际驱动、PyTorch 编译架构和真实前反向。新一代 RTX 可能需要更新的 wheel，V100 需检查 SM70 支持。每次运行会记录架构列表、是否精确匹配、驱动、CUDA、cuDNN、NCCL 和卷积检查。仅凭架构字符串无法确认执行能力。

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability(), torch.cuda.get_arch_list())"
python -m flowsb.launch smoke
python -m flowsb.launch smoke --gpus 2
```

这些命令使用合成数据、微型网络和故意注入的一次非有限梯度。仅本地单 GPU 与 CPU/Gloo 已实测。通过 FP32 检查以后再考虑 `--amp_mode fp16`。V100 不使用 BF16 或 TF32。原生 BF16 需支持该精度的硬件、PyTorch API 和算子。FP16 会用独立 GradScaler 同步跳步，本地短测有溢出，建议从默认 `off` 起步。默认开启确定性算法，禁用 TF32，`--fast_kernels` 允许不确定的反向算子。请在可整除各级下采样的尺寸上训练，例如 256。

### 单节点与东南大学 Slurm 容器

`python -m flowsb.launch <任务> --gpus 数量` 默认单卡，多卡使用当前解释器的 `torch.distributed.run`、static Rendezvous 和 127.0.0.1 的空闲端口。外部 torchrun 已设置 rank 时直接运行任务。原有单卡和 torchrun 命令继续可用。

学校平台在分配 GPU 后，每个单节点作业运行一个入口。程序保留 Slurm 的 `CUDA_VISIBLE_DEVICES`，未传入可见范围或请求超出可见卡数时提示检查分配。以下示例假设容器解释器位于 `/root/miniconda3/bin/python`，分配两张卡，数据位于上级目录的 `MyDatasets`。

```bash
PY=/root/miniconda3/bin/python
job=(--platform seu --gpus 2)
data=../MyDatasets/IXI_APPEND
"$PY" -m flowsb.launch smoke "${job[@]}"
"$PY" -m flowsb.launch pretrain "${job[@]}" --dataroot "$data" --name v3_seu --batch_size 2
"$PY" -m flowsb.launch train "${job[@]}" --dataroot "$data" --name v3_seu --dt_pretrain_checkpoint checkpoints/v3_seu/dt/latest.pt --dc_pretrain_checkpoint checkpoints/v3_seu/dc/latest.pt
"$PY" -m flowsb.launch test "${job[@]}" --dataroot "$data" --name v3_seu --checkpoint checkpoints/v3_seu/best.pt
```

自动识别条件为 `SLURM_CLUSTER_NAME` 精确匹配 `seu`、`seu.hpc`、`seu-hpc`、`seu_hpc`（忽略大小写），或本机完整域名、Slurm 节点或提交主机名以 `.seu.hpc` 或 `.seu.edu.cn` 结尾。学校历史日志中的 `gpu07.seu.hpc` 满足条件。若容器只提供短名，可显式指定 `--platform seu`。SEU 默认设置 `NCCL_P2P_DISABLE=1`，已设值优先。其他 Slurm 节点和 AutoDL 默认保留 NCCL 设置。`--platform generic` 可关闭自动识别，直接启动时可用 `FLOWSB_PLATFORM=seu` 或 `generic`。启动信息包含可见设备、通信后端、端口和 NCCL 设置。

## 2. 直接使用预配准 IXI PNG

A 为 T1，B 为 T2。每次实验选一套原有数据，沿用其中的 `trainA/trainB`、`valA/valB`、`testA/testB` 和患者归属。各套数据有重复患者，不可拼接后重新划分。默认读取灰度 PNG，按原配置双三次缩放到 256×256，映射到 [-1,1]，保持原有视野及强度窗。正式训练默认可水平翻转，`--no_flip` 关闭。训练不读原始体数据，不重新配准、选层或归一化单张图像的极值。

**正式训练和评价无需索引。** 训练直接扫描 `trainA/`、`trainB/`，每轮两个域的主流和辅助流分别按切片洗牌。DC 解冻及训练诊断时，真实负例从同域其余 PNG 均匀抽取，记录为 `slice`，不推断患者、轴或相邻层。验证和测试只读取对应的 A/B 文件夹，要求两域 PNG 文件名集合完全相同。请保证同名评价图像已配准，患者隔离由原始数据划分保证。

**预训练和预训练诊断仍使用精确索引**，用于隔离留出患者和抽取 DC 困难负例。

| 数据集 | `--dataroot`（解压后的目录） | 预训练切片元数据 |
|---|---|---|
| APPEND（默认） | `dataset/IXI_APPEND` | 自带 `manifest.csv`，直接读取 `source_slice_index` |
| NORMAL | `dataset/IXI_png` | 目录内 `manifest.csv`，28,800 张 PNG |
| CUT | `dataset/IXI_png_cut` | 目录内 `manifest.csv`，2,800 张 PNG |
| EASY | `dataset/IXI_easy` | 目录内 `manifest.csv`，2,800 张 PNG。旧导出记录保存在 `manifest.original.csv` |

上传本机已整理的数据时，直接复制所选数据集目录，保留六个 PNG 子目录和根下的 `manifest.csv` 即可。若云端已有原版 PNG，先备份 EASY 原有的 `manifest.csv` 为 `manifest.original.csv`，再从本机 `dataset/flowsb_v3_ixi_manifests.zip` 解出所选目录的索引到 `dataset/`。原版数据压缩包未更新，APPEND 无需补索引。数据和索引均不纳入 Git。

NORMAL 和 CUT 的训练文件已打乱，同名 A/B 可能来自不同患者或层面。后三套清单按域逐张记录准确层号，EASY 旧导出记录中的估计层号不参与训练。旧版同级 `<目录名>.slices.csv` 仍有读取优先权，本机三份目录内清单与对应旧索引逐字节相同，保持检查点摘要不变。云端只需一份，避免同级残留其他版本的索引。

如需从本机的原始导出记录重新生成索引，使用以下一次性命令。第一个命令仅在离线匹配时对同域、同分区的 T1 或已配准 T2 计算旧导出像素的 SHA-256，后两个命令逐域回查 NORMAL。遇到缺失、歧义、患者跨集或已有输出会停止。所有 PNG 保持不变。

```bash
python -m flowsb.index_ixi dataset/IXI_png --registered /data/IXI/split_by_preprocess2
python -m flowsb.index_ixi dataset/IXI_png_cut --indexed dataset/IXI_png
python -m flowsb.index_ixi dataset/IXI_easy --indexed dataset/IXI_png
```

上述命令生成同级 `<目录名>.slices.csv`，备份旧清单后原样复制到对应目录内并命名为 `manifest.csv` 即可。可运行 `python -m tests.audit_ixi dataset/IXI_png dataset/IXI_png_cut dataset/IXI_easy` 核验已安装的数据。

独立切片清单字段为 `split,domain,file,subject,axis,position`。预训练只把 train 切片放入两个独立的模态池，按域、轮次分别打乱切片后再按 rank 分片。任意同名巧合不会用作跨模态监督。

## 3. 一条命令预训练 DT 和 DC

从项目根目录运行。示例中各 5 轮只是工程初值。默认依次运行 DT 和 DC，各自初始化随机状态和优化器。显式指定 `dt` 或 `dc` 仍可单独启动。权重及日志分别写到 `checkpoints/flowsb_v3/dt` 和 `dc`。仅从原 train 患者并集中固定留出 20% 做预训练诊断及 DT 标定，同一患者不会跨拟合和留出池。正式训练恢复完整 train，日志里的 `dc_train_probe` 仅为训练诊断。

- DT 的 `rich_log` 对两域使用相同的平滑偏置场、30% 概率的 3×3 均值模糊、对数均匀 Gamma [0.625, 1.6]、增益和亮度扰动，每张图独立抽取高斯噪声 σ∈[0, 0.08]。
- DC 的 R2 保留独立强度增强和 σ=0.04 的噪声。以 2/3 概率将同一锚点的正负候选同步平移，每轴最多 2 像素，反射边界，锚点不动。有多类负例可选时，以 75% 概率选同域同轴同患者的真实相邻层（原始层差 1），其余在远层和异患者近层中均匀选择。缺少邻层时只抽其他可用类别。`--no_adjacent` 仍可关闭相邻负例。

新策略仅用于预训练拟合。留出评测、DT 阈值标定及正式训练沿用原流程。用新 `--name` 从头预训练可避免与旧实验混用。旧预训练检查点续训时从下一轮起使用新策略，每轮 `train.jsonl` 和新检查点选项记录 `pretrain_policy`。

```bash
python -m flowsb.pretrain --name flowsb_v3 --dataroot dataset/IXI_APPEND --size 256 --batch_size 4 --epochs 5
python -m flowsb.diagnose checkpoints/flowsb_v3 dataset/IXI_APPEND results/flowsb_v3_scorers
```

多卡预训练可在新实验名下使用如下命令。生成器训练时将相应的权重路径改为 `checkpoints/v3_multi/dt/latest.pt` 和 `checkpoints/v3_multi/dc/latest.pt`。

```bash
python -m flowsb.launch pretrain --gpus 2 --name v3_multi --epochs 5 --batch_size 2
```

预训练只按整轮恢复，`--epochs` 为目标总轮数。例子为续训 DT 到第 8 轮。

```bash
python -m flowsb.pretrain dt --resume checkpoints/flowsb_v3/dt/latest.pt --dataroot dataset/IXI_APPEND --epochs 8
```

检查 `train.jsonl` 和 `holdout_scores.json`。默认最小进度为 `progress_eta × (mean_B - mean_A) / N`，要求留出 logit 差为正，或显式给定正的 `--progress_margin`。尽量使预训练和正式训练分辨率、强度预处理一致。试训用的 128 像素权重不宜直接作为正式 256 像素实验的标定依据。

## 4. 正式训练

单卡、单机多卡、多机命令互为独立实验。以下使用第 3 节的单卡预训练产物。Bash 数组中的配置在每台节点上定义一次。

```bash
common=(--dataroot dataset/IXI_APPEND --dt_pretrain_checkpoint checkpoints/flowsb_v3/dt/latest.pt --dc_pretrain_checkpoint checkpoints/flowsb_v3/dc/latest.pt --batch_size 1 --num_workers 2 --amp_mode off)
python -m flowsb.train --name v3_one "${common[@]}"
python -m flowsb.launch train --gpus 2 --name v3_two "${common[@]}"
python -m flowsb.launch train --gpus 4 --name v3_four "${common[@]}"
python -m flowsb.launch train --gpus 8 --name v3_eight "${common[@]}"
```

多节点示例使用两台各四卡。将 MASTER_ADDR 改为主节点可达地址，第二台把 NODE_RANK 设为 1。各节点使用同一版本、目录结构和按相同清单部署的数据，共享检查点目录。按最慢验证集和网络情况调整 `--timeout_minutes`，默认 60。

```bash
export NNODES=2 NODE_RANK=0 MASTER_ADDR=10.0.0.10 MASTER_PORT=29500 GPUS_PER_NODE=4
python -m torch.distributed.run --rdzv_backend=static --nnodes="$NNODES" --node_rank="$NODE_RANK" --nproc_per_node="$GPUS_PER_NODE" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" -m flowsb.train --name v3_cluster "${common[@]}"
```

每个进程使用一张可见 GPU。每个域的全局 batch 为每卡 batch × 进程数。四个流独立洗牌，较短域决定轮长，丢弃不足一批的尾部。增卡不自动调整学习率。各 rank 都保有完整模型和优化器。E 的 logsumexp 在每卡独立计算，改变每卡 batch 会改变其统计尺度。

默认值和所有开关见 [配置源码](flowsb/config.py)，`python -m flowsb.train --help` 可查看接口。完整配置使用 N=5、τ=0.005、G/D 宽度 64、两级下采样、4+4 残差块。GAN=1.2、SB=0.1，Z、prog、pi、id、anchor、rec、cyc 均为 1，NCE、edge、MIND 均为 0。用 `--lambda_Z 0` 等单独消融。D_T 对应 prog、pi，D_C 对应 id、anchor。将一组都设为零后可省略相应权重。另有 `--no_time_weights`、`--bridge_grad_alpha 0`、`--share_epsilon`。推荐先用 [合成验收流程](reports/V3_VERIFICATION.md) 检查设备。

## 5. 续训与评价

新建生成器把 logvar 投影的权重和偏置初始化为零，初始条件方差为 1。加载检查点时沿用已有权重。终端仅由 rank 0 显示进度条，损失与验证指标写入 `train.jsonl` 和 `validation.jsonl`。旧 `--print_freq` 参数仍可传入。

检查点格式仍为 V3。正式训练的 `manifest` 字段保存相对文件名和每域首、中、末 PNG 内容的摘要，用于检测常见目录错用，无法确认所有像素或患者归属。旧 CSV 摘要无法与目录摘要直接比较，首次从旧 V3 主模型恢复会提示核对数据。正式训练不再校验评分器的原始 CSV，请确保评分器来自允许使用的训练池。旧版 DC 采样和评价顺序要在原版本下复现。

```bash
python -m flowsb.train --resume checkpoints/v3_one/latest.pt
python -m flowsb.launch train --gpus 4 --resume checkpoints/v3_four/latest.pt
python -m flowsb.test --checkpoint checkpoints/v3_one/best.pt --name v3_one --phase val --eval_seeds 0
python -m flowsb.test --checkpoint checkpoints/v3_one/best.pt --name v3_one --phase test --eval_seeds 0 1 2
python -m flowsb.test --checkpoint checkpoints/v3_one/latest.pt --name v3_one --direction BtoA --num_test 8
python -m flowsb.launch test --gpus 2 --checkpoint checkpoints/v3_four/best.pt --name v3_four --phase test --batch_size 2
```

完整检查点含 Python 和 NumPy 状态，只加载可信文件。正式训练的 `--max_steps` 是累计尝试步数，0 使用完整轮数。中断后可显式传 `--max_steps 0` 解除短测上限。同卡数从下一批恢复，数据游标按轮次和样本重建。变卡数时从当前轮开头重新分片，重新播种，保留成功更新计数与原学习率预算。可用 `--reset_queue` 清空历史重新填充。迁移设备或改变卡数不保证逐位一致。正式续训默认使用检查点内的配置、预训练状态与数据路径，可显式覆盖设备、路径、步数和日志周期。独立 test 需传实际 `--dataroot`。

训练验证默认每 1000 步及轮末进行，`--val_freq 0` 关闭，`--val_limit` 控制评价数量，`--val_samples` 默认保存前 4 个固定样本。rank 0 整体验证。best 依据首个固定种子的双向切片平均 PSNR + 20×SSIM，有配准验证集参与模型选择。训练损失、评分器预训练、阈值标定不使用这些配对。latest 还在轮末和达到步数上限时保存。

独立测试按 rank 无填充分片，默认保存每个样本和种子的所有状态，`--no_save_states` 可关闭。输出位于 `results/<name>/<checkpoint>_<step>/<phase>/<direction>/<sample>/<seed>/`。每条路径有原始 float32 `states.npz`（states 为 [N+1,1,H,W]，另存 times）、固定显示范围的 `state_000.png` 至末步、`target.png` 和 `metadata.json`。最终合成图是最后一帧。逐步预测端点不写入状态序列。

仅对最终输出做 [-1,1] 裁剪并以浮点计算 PSNR、Gaussian SSIM。报告含 `slices.csv` 和 `metrics.json`，逐种子列出切片平均及跨种子均值和总体标准差。完全一致的 PSNR 记为 Infinity，含无穷值的标准差记为 null。禁止按参考图在多个种子中挑选最优输出。

## 来源与限制

[UNIT 官方生成器](https://github.com/mingyuliutw/UNIT/blob/28d5982934e9abf4dbdaaa72650bdd3a128b5519/networks.py) 的改编文件 [flowsb/unit.py](flowsb/unit.py) 保留 NVIDIA 版权和 [CC BY-NC-SA 4.0 许可](https://github.com/mingyuliutw/UNIT/blob/28d5982934e9abf4dbdaaa72650bdd3a128b5519/LICENSE.md)。改编包括时间条件、空间概率头和显式随机重放。UNSB 判别器及可选特征损失沿用仓库实现，见 [V2 来源说明](README_V2.md)。本版本没有完成正式训练或医学效果评价。
