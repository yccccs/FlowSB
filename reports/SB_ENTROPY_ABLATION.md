# SB 熵代理消融

新增训练参数 `--no_sb_entropy`，默认不启用，保持已有 SB 目标：

```text
SB = transport - 2 * tau * remaining_time * entropy_proxy
```

在原训练命令中追加此参数，即可只优化 SB 的 transport 项：

```bash
python train.py --name flowsb_transport_only --dataroot ./dataset/IXI_png_cut --no_sb_entropy
```

此时 `SB = transport`，仍由原有 `lambda_SB` 加权。无需调整 `lambda_SB`、`tau`、
桥步数、随机种子或其他损失权重。`tau` 继续用于桥噪声、终点修正及随机插值。

在 `lambda_SB` 非零时，两种模式均计算并记录 `AtoB/entropy_proxy`、
`BtoA/entropy_proxy` 和双向 transport；关闭熵项后，日志中的 SB 等于 transport。
E 网络仍按原目标训练，保留 `AtoB/E`、`BtoA/E` 日志。开关不改变随机数抽取。
`--lambda_SB 0` 仍按原逻辑关闭整个 SB 损失。

开关随训练配置保存到 `options.json` 和检查点。续训与其他损失配置一致，沿用检查点中的
设置；`--resume` 时命令行不覆盖该设置。旧 V2 检查点没有此字段时，默认保留熵代理项。
若要比较两种目标，应分别启动对应配置的实验。

验证：`OMP_NUM_THREADS=2 python -B -m unittest discover -s tests -v`，38 项 CPU 测试通过。
新增检查覆盖开关默认值、双向损失及 transport 梯度、熵日志与 D/E 更新一致性、
随机状态一致性、配置保存和旧配置兼容。未开展数据集训练或生成质量评估。
