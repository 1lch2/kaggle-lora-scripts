# Anima 双 T4 单轮实验

这个入口单独生成私有 Notebook，不改工作台的训练、同步或保存行为。实验只读取当前账号原任务 v1 中的配置，通过工作台的参数校验、挂载检查和 Notebook 生成器创建新任务。实验名称使用 `anima-t4-perf-` 前缀，避免同步为正式训练任务。

## 生成

在项目根目录使用项目虚拟环境。需要一个已完成的 Anima 工作台任务，使用私有环境包、梯度检查点和梯度累积 1。不要使用续训、步数覆盖或按步保存的任务。

1. 从 [Kohya v0.13.1](https://github.com/kohya-ss/sd-scripts/blob/v0.13.1/library/qwen_image_autoencoder_kl_2d.py) 取得原始 Python 文件，放到 `.cache/upstream/qwen_image_autoencoder_kl_2d.py`，或用 `--vae` 指定本地源码路径。生成器校验 LF 格式的 SHA-256。训练仍使用原来的 VAE 权重。
2. 运行 `python -X utf8 -m experiments.t4.build 账号/原任务标识 anima-t4-perf-新标识`。生成目录为 `.cache/新任务完整标识/`。此操作不提交任务。
3. 核对生成的 `train.ipynb`、私有可见性、挂载、联网、账号、GPU 配额和正在运行的任务。只在授权后向新标识提交生成目录，选择 NvidiaTeslaT4，时限 2700 秒。不要上传模板目录或把私有 Notebook 加入 Git。

训练只运行一轮，保留分组与优化器，关闭中途同步和模型导出。环境恢复期间，每个权重文件从 Dataset 顺序读取一次并暂存到会话临时目录，两个进程共用。训练器改动仅应用于会话中恢复的 sd-scripts，启用单图 2D VAE，采用[末尾两个 Block 保留激活](https://github.com/kohya-ss/sd-scripts/pull/2485)的策略。保留原精度、注意力、梯度归约和优化器实现。

## 读数

- 从 Kaggle 下载日志后，运行 `python -X utf8 -m experiments.t4.report run.log steps.csv --expected 44`。按训练器输出的实际预期步数替换 44。缺步、非法记录或步数不符时返回非零退出码。
- 主进程打印 `T4_STEP`，两张卡各自写 `steps-rank0.jsonl` 和 `steps-rank1.jsonl`。每行是一张卡的本地损失和计时。`skipped` 表示混合精度下是否跳过参数更新。用两卡记录及训练最终状态一起确认完成情况。
- `seconds` 是连续两步结束间的墙钟时间，第一步从取到 batch 开始。`gap_s` 包含前一步日志处理、取下一批等间隔。其余 `*_s` 为同一 CUDA 流上事件之间的时间，含依赖等待，不能视为算子独占耗时。每步末尾有一次计时同步。显存峰值为 PyTorch 分配及保留的 MiB，每步开始重置。
- `LORA_GPU` 为每 5 秒一次的设备采样，包含训练进程以外的显存。显存峰值以逐步记录为准。比较时分开看 Notebook 启动耗时、首轮全程和去掉首步后的统计，核对两次数据集重复数与步数。
