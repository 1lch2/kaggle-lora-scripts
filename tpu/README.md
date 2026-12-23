# Anima 单芯片 TPU v5e 训练

[独立 Notebook](anima-lora-tpu-v5e.ipynb) 只支持这份 Anima 单图、单芯片配置。原工作台的 GPU 任务生成和启动流程保持不变。

## 在 Kaggle 上运行

1. 创建私有 Notebook，导入上面的文件，选择 **TPU v5e-8**。Kaggle 分配整台机器，训练进程只选择第一个芯片。开启 Internet 以便原训练器按需获取分词器。
2. 添加三个已有输入。权重目录需要包含 `anima-base-v1.0.safetensors`、`qwen_image_vae.safetensors`、`qwen_3_06b_base.safetensors`。训练集需要包含 `2_medium`、`3_high`、`3_official` 三个同级目录及同名 txt 标签。环境包使用原工作台生成的 `lora-next-runtime-26863d6df9e7`，共八个 pack 和一份清单。
3. 用 **Save Version → Save & Run All** 执行并保存 Output。预检必须打印 TPU 型号和矩阵乘法结果 128。若出现 `Available backends are ['cpu']`，本次没有分配到 TPU。只看 Notebook 的加速器设置无法确认设备。
4. 训练结束后查看 `lora/verification.json`、`lora/*.safetensors` 和 TensorBoard 事件。配置沿用每 6 轮保存的间隔，由原训练器在本轮结束时写最终权重。这里只保存 LoRA，没有优化器状态。

## 配置和边界

参数来自 [plan.json](plan.json)。分辨率 1024，保留原分桶、caption、重复次数和缓存配置。每轮 12 × 2 + 12 × 3 + 8 × 3 = 84 个样本。单设备 batch size 1，梯度累积 1，目标 84 次更新。LoRA rank 16、alpha 8，Prodigy 学习率 1、constant 调度、seed 42。最大轮次从 60 改为 1，TPU 计算从 FP16 换为原生 BF16，保存仍为 FP16。宿主机上的 VAE、Qwen3 和冻结的文本适配器使用 FP32，避免 CPU 上的 BF16 慢速卷积。

- 宿主进程校验并恢复 `26863d6df9e72b37f3abef2b21d619f9bb8a61ed` 的环境包。原 PyTorch 构建依赖包内的 CUDA 动态库，CPU 侧也需要解压。权重临时复制到本地，避免对挂载盘大量随机读。临时文件不写入 Output。
- [trainer.py](trainer.py) 启动原始 `scripts/dev/anima_train_network.py`，由它完成配置转换并调用固定的 `vendor/sd-scripts`。宿主 CPU 负责 VAE 和 Qwen3 缓存、噪声和时间步采样、冻结的输入和输出层、条件调制、损失、Prodigy、TensorBoard 和保存。
- [bridge.py](bridge.py) 把 28 个 DiT 块的前向和反向接入 PyTorch autograd。每块包含自注意力、交叉注意力和 MLP 的 10 个 LoRA 投影。两个解释器通过本机 socketpair 传输数组，底模投影只传一次。没有网络监听端口。
- [backend.py](backend.py) 在 Kaggle 的 JAX 解释器内运行。各尺寸桶保留实际图像尺寸和原始 RoPE，展平后补齐至 4096 个 patch。自注意力屏蔽补齐的 key，输出恢复原尺寸。反向逐块重算激活，分组处理注意力头以控制峰值内存。
- 校验要求 32 份有限 latent 和文本嵌入、84 个有限 loss、84 次反向和 Prodigy 更新。最终重新读取 safetensors，检查 280 个 LoRA 的 840 个张量、精度、数值和非零上投影，并输出 SHA-256。训练通过与否以实际日志和 Output 为准。

## 构建和检查

在仓库根目录安装 `requirements-cli.txt` 的依赖后运行以下命令。修改 Python 片段后须重新生成 Notebook。生成文件不含用户标识、认证信息、运行输出或权重。

```sh
python tpu/build.py
python -X utf8 -m unittest discover -s tests
```

数值测试另需 CPU 版 PyTorch、JAX 和 NumPy。测试比较补齐前后的前向值、所有 LoRA 梯度和输入梯度，并使用两层小模型检查进程间传输和两次优化器更新。生产入口始终要求 TPU。

```sh
python -m unittest tpu.test_backend tpu.test_bridge
```
