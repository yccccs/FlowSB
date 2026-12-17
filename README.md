# FlowSB V3

[DT、DC 预训练增强研究](reports/V3_PRETRAIN_STUDY.md) · [文献依据与复现实验](reports/V3_PRETRAIN_METHODS.md)。候选策略位于 `experiments/`，正式训练默认配置保持不变。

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
CUDA_VISIBLE_DEVICES=0 python -m tests.test_v3_distributed
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 -m tests.test_v3_distributed
```

这些命令使用合成数据、微型网络和故意注入的一次非有限梯度。仅本地单 GPU 与 CPU/Gloo 已实测。通过 FP32 检查以后再考虑 `--amp_mode fp16`。V100 不使用 BF16 或 TF32。原生 BF16 需支持该精度的硬件、PyTorch API 和算子。FP16 会用独立 GradScaler 同步跳步，本地短测有溢出，建议从默认 `off` 起步。默认开启确定性算法，禁用 TF32，`--fast_kernels` 允许不确定的反向算子。请在可整除各级下采样的尺寸上训练，例如 256。

## 2. 直接使用预配准 IXI PNG

A 为 T1，B 为 T2。每次实验选一套原有数据，沿用其中的 `trainA/trainB`、`valA/valB`、`testA/testB` 和患者归属。各套数据有重复患者，不可拼接后重新划分。默认读取灰度 PNG，按原配置双三次缩放到 256×256，映射到 [-1,1]，保持原有视野及强度窗。正式训练默认可水平翻转，`--no_flip` 关闭。训练不读原始体数据，不重新配准、选层或归一化单张图像的极值。

| 数据集 | `--dataroot`（解压后的目录） | 切片元数据 |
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

独立切片清单字段为 `split,domain,file,subject,axis,position`。正式训练使用完整训练池，主流与辅助流各自按域独立洗牌。DC 的真实对只在同一域内构造。验证和测试才按患者、轴、层号匹配 A/B。各 rank 和各阶段使用相同清单，检查点校验带采样版本的清单摘要。此次更改涉及训练池和采样顺序，旧 `flowsb-v3.0.0` 实验须在原标签下复现。新实验从配准 PNG 重新预训练。

## 3. 两个独立预训练任务

从项目根目录运行。示例中各 5 轮只是工程初值。两条命令分别写到 `checkpoints/flowsb_v3/dt` 和 `dc`。仅从原 train 患者并集中固定留出 20% 做预训练诊断及 DT 标定，同一患者不会跨拟合和留出池。正式训练恢复完整 train，日志里的 `dc_train_probe` 仅为训练诊断。DC 在可用的同域同轴负例类别中等概率选择同患者相邻层（原始层差 1）、同患者其他层（层差大于 1）和不同患者近层。`--no_adjacent` 仅用于 DC 预训练对照，留出评测仍包含相邻层。正负视图均有独立强度、Gamma 和 σ=.04 高斯噪声增强。

```bash
python -m flowsb.pretrain dt --name flowsb_v3 --dataroot dataset/IXI_APPEND --size 256 --batch_size 4 --epochs 5
python -m flowsb.pretrain dc --name flowsb_v3 --dataroot dataset/IXI_APPEND --size 256 --batch_size 4 --epochs 5
python -m flowsb.diagnose checkpoints/flowsb_v3 dataset/IXI_APPEND results/flowsb_v3_scorers
```

多卡预训练可在新实验名下使用如下命令。生成器训练时将相应的权重路径改为 `checkpoints/v3_multi/dt/latest.pt` 和 `checkpoints/v3_multi/dc/latest.pt`。

```bash
torchrun --standalone --nproc_per_node=2 -m flowsb.pretrain dt --name v3_multi --epochs 5 --batch_size 2
torchrun --standalone --nproc_per_node=2 -m flowsb.pretrain dc --name v3_multi --epochs 5 --batch_size 2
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
CUDA_VISIBLE_DEVICES=0 python -m flowsb.train --name v3_one "${common[@]}"
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 -m flowsb.train --name v3_two "${common[@]}"
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 -m flowsb.train --name v3_four "${common[@]}"
torchrun --standalone --nproc_per_node=8 -m flowsb.train --name v3_eight "${common[@]}"
```

多节点示例使用两台各四卡。将 MASTER_ADDR 改为主节点可达地址，第二台把 NODE_RANK 设为 1。各节点使用同一版本、目录结构和按相同清单部署的数据，共享检查点目录。按最慢验证集和网络情况调整 `--timeout_minutes`，默认 60。

```bash
export NNODES=2 NODE_RANK=0 MASTER_ADDR=10.0.0.10 MASTER_PORT=29500 GPUS_PER_NODE=4
torchrun --nnodes="$NNODES" --node_rank="$NODE_RANK" --nproc_per_node="$GPUS_PER_NODE" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" -m flowsb.train --name v3_cluster "${common[@]}"
```

每个进程使用一张可见 GPU。每个域的全局 batch 为每卡 batch × 进程数。四个流独立洗牌，较短域决定轮长，丢弃不足一批的尾部。增卡不自动调整学习率。各 rank 都保有完整模型和优化器。E 的 logsumexp 在每卡独立计算，改变每卡 batch 会改变其统计尺度。

默认值和所有开关见 [配置源码](flowsb/config.py)，`python -m flowsb.train --help` 可查看接口。完整配置使用 N=5、τ=0.005、G/D 宽度 64、两级下采样、4+4 残差块。GAN=1.2、SB=0.1，Z、prog、pi、id、anchor、rec、cyc 均为 1，NCE、edge、MIND 均为 0。用 `--lambda_Z 0` 等单独消融。D_T 对应 prog、pi，D_C 对应 id、anchor。将一组都设为零后可省略相应权重。另有 `--no_time_weights`、`--bridge_grad_alpha 0`、`--share_epsilon`。推荐先用 [合成验收流程](reports/V3_VERIFICATION.md) 检查设备。

## 5. 续训与评价

```bash
python -m flowsb.train --resume checkpoints/v3_one/latest.pt
torchrun --standalone --nproc_per_node=4 -m flowsb.train --resume checkpoints/v3_four/latest.pt
python -m flowsb.test --checkpoint checkpoints/v3_one/best.pt --name v3_one --phase val --eval_seeds 0
python -m flowsb.test --checkpoint checkpoints/v3_one/best.pt --name v3_one --phase test --eval_seeds 0 1 2
python -m flowsb.test --checkpoint checkpoints/v3_one/latest.pt --name v3_one --direction BtoA --num_test 8
torchrun --standalone --nproc_per_node=2 -m flowsb.test --checkpoint checkpoints/v3_four/best.pt --name v3_four --phase test --batch_size 2
```

完整检查点含 Python 和 NumPy 状态，只加载可信文件。正式训练的 `--max_steps` 是累计尝试步数，0 使用完整轮数。中断后可显式传 `--max_steps 0` 解除短测上限。同卡数从下一批恢复，数据游标按轮次和样本重建。变卡数时从当前轮开头重新分片，重新播种，保留成功更新计数与原学习率预算。可用 `--reset_queue` 清空历史重新填充。迁移设备或改变卡数不保证逐位一致。正式续训默认使用检查点内的配置、预训练状态与数据路径，可显式覆盖设备、路径、步数和日志周期。独立 test 需传实际 `--dataroot`。

训练验证默认每 1000 步及轮末进行，`--val_freq 0` 关闭，`--val_limit` 控制评价数量，`--val_samples` 默认保存前 4 个固定样本。rank 0 整体验证。best 依据首个固定种子的双向切片平均 PSNR + 20×SSIM，有配准验证集参与模型选择。训练损失、评分器预训练、阈值标定不使用这些配对。latest 还在轮末和达到步数上限时保存。

独立测试按 rank 无填充分片，默认保存每个样本和种子的所有状态，`--no_save_states` 可关闭。输出位于 `results/<name>/<checkpoint>_<step>/<phase>/<direction>/<sample>/<seed>/`。每条路径有原始 float32 `states.npz`（states 为 [N+1,1,H,W]，另存 times）、固定显示范围的 `state_000.png` 至末步、`target.png` 和 `metadata.json`。最终合成图是最后一帧。逐步预测端点不写入状态序列。

仅对最终输出做 [-1,1] 裁剪并以浮点计算 PSNR、Gaussian SSIM。报告含 `slices.csv`、`patients.csv` 和 `metrics.json`，逐种子列出切片平均、患者等权平均及跨种子均值和总体标准差。完全一致的 PSNR 记为 Infinity，含无穷值的标准差记为 null。禁止按参考图在多个种子中挑选最优输出。

## 来源与限制

[UNIT 官方生成器](https://github.com/mingyuliutw/UNIT/blob/28d5982934e9abf4dbdaaa72650bdd3a128b5519/networks.py) 的改编文件 [flowsb/unit.py](flowsb/unit.py) 保留 NVIDIA 版权和 [CC BY-NC-SA 4.0 许可](https://github.com/mingyuliutw/UNIT/blob/28d5982934e9abf4dbdaaa72650bdd3a128b5519/LICENSE.md)。改编包括时间条件、空间概率头和显式随机重放。UNSB 判别器及可选特征损失沿用仓库实现，见 [V2 来源说明](README_V2.md)。本版本没有完成正式训练或医学效果评价。
