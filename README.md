# FlowSB V3

严格非配对脑 MRI T1 ↔ T2 转换。V3 用两个独立的时间条件 Spatial VAE–ResNet 预测随机端点，通过像素空间高斯桥更新状态。训练、预训练、验证和测试均使用 `python -m flowsb.…` 入口。根目录 `train.py`、`test.py` 保留给 [V2](README_V2.md)。V1、V2 的检查点不能作为 V3 输入。

[改造说明](reports/V3_IMPLEMENTATION.md) · [检查和试训报告](reports/V3_VERIFICATION.md) · [测试日志](reports/v3/unittest.log) · [显卡检查](reports/v3/gpu.json)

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

## 2. 数据准备

A 为 T1，B 为 T2。默认根目录 `dataset/ixi_v3`。各目录为灰度 PNG，读取时双三次缩放并映射至 [-1,1]。训练可水平翻转，`--no_flip` 关闭。CSV 每行一张图，不要求训练两域文件同名、等量或有对应关系。

```text
ixi_v3/
  manifest.csv
  trainA/  trainB/
  valA/    valB/
  testA/   testB/
```

```csv
split,domain,file,subject,axis,position
train,A,P001_z038.png,P001,z,38
train,B,P163_z052.png,P163,z,52
val,A,P404_z031.png,P404,z,31
val,B,P404_z031.png,P404,z,31
```

请先按患者固定划分。subject 须为跨目录一致的患者标识，position 为域内切片位置。评价通过 subject、axis、position 精确匹配，要求已配准，不在测试时重新配准。清单检查患者跨集重复、重复切片和缺失身份，无法识别不同 ID 下隐藏的同一患者或验证配准质量。目录内同一 split 的文件名主干须唯一。各 rank、预训练、正式训练、恢复和测试要使用相同清单，检查点校验 CSV 的 SHA-256。

本项目的 IXI 原始卷可以用下列命令构造。替换第一个路径为 IXI 根目录。输出目录须为新目录。

```bash
python -m flowsb.prepare_ixi /data/IXI dataset/ixi_v3 --slices 12
```

该根目录包含原始 `IXI-T1`、`IXI-T2`，以及 `split_by_preprocess2/{train,val,test}/{T1,T2}` 的分组文件名和 `{val,test}/reg` 下的 `*-T2_reg.nii.gz`。按 IXI 编号检查患者分组，训练分别读取各域原始卷，独立选轴位切片。评价读取对应 T1 和已配准 T2。旧 IXI_APPEND 的联合筛选构造器与缺少患者清单的旧 PNG 不直接作为 V3 训练入口。

## 3. 两个独立预训练任务

从项目根目录运行。示例中各 5 轮只是工程初值。两条命令分别写到 `checkpoints/flowsb_v3/dt` 和 `dc`。各域只用真实训练患者，在患者层面留出 20%，只用于评分和诊断。正式训练仍排除这些留出患者。D_C 的负例要求同一模态同一轴上存在其他患者或同患者其他位置。

```bash
python -m flowsb.pretrain dt --name flowsb_v3 --dataroot dataset/ixi_v3 --size 256 --batch_size 4 --epochs 5
python -m flowsb.pretrain dc --name flowsb_v3 --dataroot dataset/ixi_v3 --size 256 --batch_size 4 --epochs 5
python -m flowsb.diagnose checkpoints/flowsb_v3 dataset/ixi_v3 results/flowsb_v3_scorers
```

多卡预训练可在新实验名下使用如下命令。生成器训练时将相应的权重路径改为 `checkpoints/v3_multi/dt/latest.pt` 和 `checkpoints/v3_multi/dc/latest.pt`。

```bash
torchrun --standalone --nproc_per_node=2 -m flowsb.pretrain dt --name v3_multi --epochs 5 --batch_size 2
torchrun --standalone --nproc_per_node=2 -m flowsb.pretrain dc --name v3_multi --epochs 5 --batch_size 2
```

预训练只按整轮恢复，`--epochs` 为目标总轮数。例子为续训 DT 到第 8 轮。

```bash
python -m flowsb.pretrain dt --resume checkpoints/flowsb_v3/dt/latest.pt --dataroot dataset/ixi_v3 --epochs 8
```

检查 `train.jsonl` 和 `holdout_scores.json`。默认最小进度为 `progress_eta × (mean_B - mean_A) / N`，要求留出 logit 差为正，或显式给定正的 `--progress_margin`。尽量使预训练和正式训练分辨率、强度预处理一致。试训用的 128 像素权重不宜直接作为正式 256 像素实验的标定依据。

## 4. 正式训练

单卡、单机多卡、多机命令互为独立实验。以下使用第 3 节的单卡预训练产物。Bash 数组中的配置在每台节点上定义一次。

```bash
common=(--dataroot dataset/ixi_v3 --dt_pretrain_checkpoint checkpoints/flowsb_v3/dt/latest.pt --dc_pretrain_checkpoint checkpoints/flowsb_v3/dc/latest.pt --batch_size 1 --num_workers 2 --amp_mode off)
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
