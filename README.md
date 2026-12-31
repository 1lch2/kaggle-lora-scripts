# LoRA Studio · 用 Kaggle 或 Modal 训练 LoRA

在本机浏览器里准备训练集、选择模型，交给 Kaggle 的私有 Notebook 或 Modal 工作区训练。Anima 和 SDXL 使用 [LoRA Scripts Next / Kohya](https://github.com/wochenlong/lora-scripts-next/tree/26863d6df9e72b37f3abef2b21d619f9bb8a61ed)，MOSS-Image 实验版使用 [KohakuMossTrainer](https://github.com/KohakuBlueleaf/KohakuMossTrainer/tree/78416a26f947ea075feb1c4d48db5f069d515c02)。本机不用安装 CUDA、PyTorch 或 Node。模型和图片需自备。

Windows 安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 后，双击 **start_webui.bat**。打开[本机工作台](http://127.0.0.1:28176)，按首次引导或点击左下角头像，选择「登录 Kaggle」或「登录 Modal」。在默认浏览器中核对账号并授权官方 CLI，完成后工作台会自动连接。已登录的平台可以直接切换，也可以点击「重新登录」更新本机 CLI 授权。草稿和任务按平台、账号分开保存。跨平台载入预设后请重新核对权重、训练集、精度和运行计划。切换平台或关闭工作台不会中止云端训练。

## 使用 Modal

如果 Modal 授权页要求输入终端里的配对码，请切回工作台，在「选择算力提供商」或「切换算力提供商」弹窗中点击「复制配对码」，粘贴到本次打开的 Modal 授权页。等待授权期间如果关掉了弹窗，点击左下角头像即可重新查看。

1. 在 [Modal](https://modal.com/) 完成信用卡验证并设置消费限制。工作台按 Starter 每月 30 美元和本月已抵扣额度估算剩余金额。提交前会按所选 GPU、CPU、主机内存和时限估价。实际费用、账单延迟和消费上限以 [Modal 账单](https://modal.com/settings/usage) 为准。
2. 在「运行环境」检查当前工作区的 `main` 环境。首次部署需要已有两个命名镜像 `lora-kohya:26863d6df9e7` 和 `lora-moss:78416a26f947`。点击「部署训练入口」或「更新训练入口」会准备存储卷、部署私有应用 `lora-studio` 并通过 CPU 检查两个训练环境。部署不申请 GPU。
3. 在「模型库」核对 `lora-models` 中的底模、文本编码器和 VAE，训练时只读挂载。选择本机图文对或普通 ZIP。确认提交后才会把选中的图文对或完整 ZIP 上传到 `lora-inputs`。重启工作台后需重新选择训练集。
4. Anima、MOSS-Image 使用单卡 BF16 混合精度，默认 L4、单卡批量 8、分辨率 1024 px、2 核 CPU、16 GiB 主机内存，时限 120 分钟。也可选择 A10、L40S、A100 40GB。Anima 默认每轮保存。MOSS 默认每 10 步保存，保留最近 3 份，保存间隔设为 0 时仅导出最终 LoRA。
5. 在「任务记录」查看日志、停止训练或下载「输出和检查点」。任务使用单次调用容器，结束后自动释放。正常退出会清理本次临时训练集，强制终止后由工作台同步任务时补清理。最终权重与日志放在 `lora-outputs`，中途权重和训练状态持久保存在 `lora-checkpoints`。容器中断后不会自动续训。**删除任务也会删除该任务的云端输出与检查点**，需要保留的文件请先下载。

GPU 下拉框按理论性价比降序排列，默认仍选 L4。以 NVIDIA 公布的 BF16 稠密 Tensor Core 峰值除以工作区 GPU 每小时单价，再以 L4 为 1×。刷新额度会更新费率和排序，保留当前选择。实际训练吞吐量还受显存带宽、分桶和批量等因素影响，运行计划的费用估算另计 CPU 和内存。

Modal Anima 开启梯度检查点时，工作台根据 GPU、单卡批量和目标宽高估算可保留中间激活的末尾层数，最多 14 层，减少反向传播时的重复计算。运行计划、TOML 预览和提交确认都会显示预计值。保留 0 层时沿用原有梯度检查点设置。关闭梯度检查点、关闭潜变量或文本编码器输出缓存、启用块交换或检查点卸载时，自动优化不生效。Kaggle 沿用原有 T4 优化。

已有部署请在「运行环境」点击「更新训练入口」。旧版入口仍能训练，更新前不会自动保留激活。L40S、1024×1024、Batch 4 已实测保留末 14 层，其余组合按显存预算估算。实际显存还受 LoRA Rank、优化器和训练参数影响。

## 第一次连接 Kaggle

1. 在浏览器登录 [Kaggle](https://www.kaggle.com/)，到 [Settings](https://www.kaggle.com/settings) 按页面要求完成账号验证。如果 GPU 或 Internet 不可用，先检查手机验证和账号权限。可在 [Code](https://www.kaggle.com/code) 新建 Notebook 查看加速器选项，无需启动会话或保存版本。
2. Windows 安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，重新打开终端确认 `uv --version` 可用。下载并解压[仓库 ZIP](https://github.com/1lch2/kaggle-lora-scripts/archive/refs/heads/main.zip)，或用 Git 克隆。
3. 双击 **start_webui.bat**。脚本用 uv 准备 Python 3.13 和项目内的 `.venv` 并安装依赖。选择「登录 Kaggle」，在浏览器里核对账号并授权 Kaggle CLI。已登录会复用当前凭据。无需把密钥写入项目。
4. 打开 [本地工作台](http://127.0.0.1:28176)，在「运行环境」核对用户名和剩余 GPU 配额。**私有环境 Dataset 显示未构建也可以开始**，新配置默认在线安装。管理端仅供本机使用，请勿暴露到公网。

账号不对时，在浏览器切换到目标账号，点击左下角头像，选择 Kaggle 下的「重新登录」。若仍是旧账号，检查是否设置了优先级更高的 API Token 或旧版 kaggle.json。参见 [Kaggle CLI 登录说明](https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/auth.md)。

<details>
<summary>macOS / Linux 手动启动</summary>

安装 uv 后在项目根目录执行。文件选择窗口需要桌面和 Tk，也可以直接粘贴本机绝对路径。

```sh
uv venv --python 3.13 .venv
uv pip install -r requirements-cli.txt
.venv/bin/python webui.py --open
```

</details>

## 跑第一份 Kaggle 训练

1. **训练集**　准备同名图片与 UTF-8 标签，例如 `001.png` 和 `001.txt`。选择 ZIP 后核对文件名和大小，确认后原包上传到新的私有 Dataset，包内所有文件都会上传。训练配置中选择该 ZIP，Notebook 会解压、检查图文配对，按 `1_low/`、`3_high/` 等目录前缀设置每轮重复次数。需要预览缩略图、标签并勾选部分图片时，请选择文件夹。
2. **模型库**　上传自己的 `.safetensors` 文件或目录。Anima 需要底模、VAE、Qwen3，SDXL 可先选底模。上传前核对素材授权和隐私，原图可能包含元数据。等待 Kaggle 处理完成后刷新。已有资源可跳过上传，直接在「训练配置」粘贴有权访问的 Dataset 链接或 `owner/slug` 并选文件。Kaggle Models 不能直接挂载。
3. **训练配置**　选引擎、训练集和权重，填写输出名，检查预计步数、卡数和时限。Anima 和 SDXL 默认申请 T4 双卡，也可改为单卡。MOSS 使用一张 T4。在线安装需要联网。常用时可去「运行环境 → 用 CPU 构建」，等自己的私有环境 Dataset 就绪再切换。SDXL 仍需联网获取分词器。
4. **提交训练**　确认挂载资源、联网状态和 GPU 时限后提交。工作台会在当前账号创建独立私有 Notebook。上传和提交期间保持工作台运行。提交成功后可关闭本机，云端会继续消耗配额。**提前停止请从「任务记录」打开对应 Kaggle Notebook，取消正在运行的版本并确认状态。**
5. **查看结果**　在「任务记录」看日志，在「TensorBoard」看曲线。点击「查看 Output」，勾选权重、配置、样图等文件并下载。每次保存到项目 `output/` 下的独立目录，保留子目录结构，Kaggle 提供的 Notebook 日志会一并保存。

## 提交前估算训练轮数

在「训练配置」中选择训练集，设置单卡 Batch Size、卡数和梯度累积步数，点击「轮数计算器」。填写期望总步数和保存间隔后，可将估算结果填回配置。MOSS 按步数回填。

- Modal 在本机读取所选图片或 ZIP 中的图片尺寸，不解压到磁盘，也不上传。ZIP 中带 `3_high` 这类前缀的图片目录按前缀重复，根目录和无前缀目录使用表单中的重复次数。
- Modal Anima 按图片尺寸和当前分桶参数分配样本。每个桶的样本数除以单卡批量后分别向上取整，批次数相加后再除以梯度累加步数并向上取整。修改分辨率、分桶设置、重复次数或批量时自动重算。尺寸读取不完整时会提示并按总样本数估算。
- Modal MOSS 按数量跨尺寸组批，只保留满批，梯度累加可跨轮。计算器按轮数换算步数，训练仍由最大训练步数控制。梯度累加设为 1 表示关闭。
- Kaggle 已有 Dataset 的普通图片目录自动计数。远程 ZIP 需要手动填写每轮样本数，按各目录图片数乘以各自重复次数再求和。
- Kaggle 按每轮样本数除以有效批量向上取整。有效批量为单卡 Batch Size × 卡数 × 梯度累加步数。实际步数可能受分桶影响。

## 在单张 T4 上训练 MOSS-Image

在「训练配置」选择「MOSS」，再从自己的 Kaggle Dataset 选择下列 [Comfy-Org 权重](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main)，保留原文件名。

| 用途 | 文件名 |
|---|---|
| Base 底模（二选一） | `moss_image_base_bf16.safetensors` 或 `moss_image_base_int8_convrot.safetensors` |
| 文本编码器 | `qwen3.5_9b_int8_convrot.safetensors` |
| VAE | `flux2-vae_small.safetensors` |

推荐选用 BF16 底模文件，T4 上使用 FP16 计算。也可选用占用更低的 ConvRot INT8 底模。两者都按 Kohaku 的 FP16 配方在线缩放残差，系数为 1/16。[Heal](https://huggingface.co/KBlueLeaf/MOSS-Image-heal) 和 [预先修正的权重](https://huggingface.co/KBlueLeaf/MOSS-Image-FP16-fixed) 无需重复缩放，当前入口不接收这两种文件。文本编码器只用于预缓存，训练时只更新 DiT 的 LoRA。

使用同名 TXT 标签，支持平铺目录、分组和 ZIP。分组前缀影响采样权重。目标分辨率可选 256–1024，步长 64，默认 1024。按原图比例调整至目标面积，小图不放大。单卡 batch size 固定为 1，优化器使用 AdamW8bit。**最大训练步数默认 20，正式训练前请按需调整。** 每步对应一次优化器更新，梯度累积设为 4 时，每步使用 4 个样本。

「更多训练参数」支持梯度累积、学习率预热、梯度裁剪、权重衰减、时间步采样、损失函数、文本丢弃和水平翻转。TXT 可选逗号分隔的标签或自然语言。标签模式还可设置打乱、首部保留、逐标签丢弃和缓存份数。打乱和丢弃在缓存时生成变体，份数越多，文本编码耗时越长。MOSS 预设和任务复用沿用工作台 TOML，提交时转换成 KohakuMossTrainer 的原生配置。

在「训练配置」切换到 MOSS 后，可到「运行环境」用 CPU 构建独立的私有 MOSS 环境包。包就绪后，在训练配置中选择私有环境 Dataset 即可离线运行。权重和训练集单独挂载。若当前账号已有同版本的私有 T4 编译缓存，工作台会自动挂载，Notebook 会检查环境清单和缓存摘要。缺少缓存或环境版本不匹配时按需编译。也可保留在线安装。

Notebook 依次缓存文本、缓存潜变量、训练 DiT LoRA。可在「性能监控」查看每 5 秒的 GPU 采样，在「TensorBoard」查看每步的损失、学习率、数值稳定性、训练速度和 PyTorch 显存。Output 包含 `metrics.jsonl`。Notebook 的 TensorBoard 可用时，还会生成 `logs/events.out.tfevents.*`，可下载后在本地 TensorBoard 打开。

默认只在训练结束时导出 `export/<输出名>-comfy.safetensors`。在「保存与导出」设置每隔多少步保存、保留最近几份检查点，训练完成后可从 Output 的 `checkpoints/` 目录下载对应 LoRA。当前不支持双卡、训练中预览和中途权重同步。

## 查看 GPU 性能

在「工作区 → 性能监控」选择训练任务。新提交的 Notebook 从训练进程启动到退出，每 5 秒采样一次显存占用、GPU 使用率、功耗、温度、SM 频率和显存读写活跃率。双卡任务左右对照，设备不支持的指标自动跳过。横轴从首次采样开始计时，数据经 Kaggle 日志回传，可能有延迟。训练结束后可回看日志中保留的采样，旧任务无法补录。

## Anima 训练

准备环境时，Notebook 会并行把独立的底模、VAE 和 Qwen3 单文件权重暂存到会话临时盘，两张卡共用。目录、分片权重、空间不足或复制失败时继续使用挂载路径。导出的 TOML 保留原路径，训练退出后清理临时副本。

在 T4 上，单卡 batch size 为 1、配置分辨率长边不超过 1024、已开启梯度检查点并缓存潜变量和文本编码器输出时，最后两个 Block 会保留激活以减少反向重算，额外占用一些显存。启用块交换或梯度检查点卸载时保留原策略。VAE、训练轮数、中途同步和最终权重保存沿用原训练流程。

从 Output 下载每个进程的 `steps-rank0.jsonl` 和 `steps-rank1.jsonl`（双卡）。每次梯度同步记录一行，包括步号、累积批次数、最后一个小批次的损失、是否跳过更新和各阶段的主机耗时。计时包含等待，GPU 异步执行时无法据此推算算子的耗时。若训练器版本不匹配，Notebook 会提示并使用原训练入口。

## Anima 和 SDXL 训练中下载权重和提前停训

1. 在「运行计划」保持 **同步中途权重** 开启，确认保存间隔，例如每 1 轮保存一次。只在训练结束时保存的配置无法提前取得权重。同步需要联网，使用私有环境包也一样。关闭同步后仍可使用常规 Output。
2. 提交前核对账号。每个新任务首次保存时会在该账号下创建一个私有 Kaggle Dataset，名称为任务标识加 `-ckpt`。Notebook 在后台上传当次 LoRA 权重和 SHA-256 校验文件，每次保存生成一个版本，旧版本保留并占用存储空间。训练图片、优化器状态和日志不随权重同步。本机工作台可以关闭。
3. 在「任务记录 → 中途权重」选择已就绪的版本，点击 **下载并校验**。运行中弹窗每 30 秒刷新。Dataset 版本号按上传顺序分配，具体轮次或步数以权重文件名为准。文件保存到 `output/<任务标识>-ckpt/v<版本号>/`，下载时会恢复配置的输出名。
4. **看到「权重已下载并通过校验」后**，可以先在本机试用。需要提前停训时，前往 Kaggle 手动取消对应的 Notebook 运行版本，确认已经停止。取消不会自动清理独立的私有 Dataset。仅看到训练日志中已保存或已提交的提示时，文件可能还在上传或处理中。

如果手动运行已支持同步的原始 Notebook，开启 Internet 和 `CHECKPOINT_SYNC`。在「原始 Notebook → 中途权重」按训练日志中的 Dataset 标识选择本次记录。手动运行的文件使用 `lora` 前缀。

同步依赖 Notebook 会话的写入权限、网络和可用存储空间。失败时训练会继续，请检查日志。训练正常退出时最多额外等待 180 秒完成排队的同步。旧任务和未同步的文件仍可从「查看 Output」获取，Kaggle 可能在任务结束后才提供这些文件。

## 删除任务和管理 Dataset

在「任务记录」中选择已结束的训练任务，点击「删除任务」并在弹窗核对名称和标识。确认后会永久删除整个 Kaggle Notebook 的所有版本和云端 Output，本地任务记录会归档。请先下载需要的结果。已下载的文件和独立的 Dataset（含中途权重）都会保留。提交被拒的任务只能移除本地记录。

在「资源管理 → Dataset 管理」查看当前账号拥有的 Dataset、文件清单和大小。删除 Dataset 会移除所有云端版本，可能影响引用它的训练。模型权重、预编译环境、T4 编译缓存和本地未结束任务引用的资源都标为高风险，需输入完整的 `owner/slug` 才能确认删除。分类依据是资源标识、工作台任务记录和文件清单，无法识别 ZIP 内的文件或所有外部 Notebook 的引用。

## 换电脑和复用配置

登录同一账号后，工作台会在启动和点击「任务记录 → 刷新任务」时同步云端训练 Notebook，按任务 ID 合并到本机 `.local/jobs/`。已有记录保留原提交版本。同步失败时保留本地记录。新提交的任务可跨机器复用配置，旧任务缺少完整配置时仍可查看状态、日志、训练曲线和 Output。

如果完整的云端列表中没有某个任务，且单独查询该 Notebook 也返回 403 或 404，工作台会将本地记录归档为 `job.archived.json`，从任务列表移除。原 Notebook 文件和已下载的输出都会保留。该 Notebook 再次出现在云端列表时，工作台会自动恢复原记录。

「预设管理 → 导出当前预设」会将训练参数、分辨率和训练集路径写入 TOML。Anima 和 SDXL 采用 sd-scripts 格式，MOSS 预设供工作台复用。工作台专用设置保存在注释中。换训练器时请重新核对模型、训练集和输出路径，ZIP 解压、分组重复次数及 Kaggle 运行设置需要在目标环境确认。Notebook 另存一份 `dataset.toml` 描述实际挂载目录。

「导入 TOML」支持旧版工作台预设和项目生成的 `train.toml`、`train-sd-scripts.toml`。历史 Output 缺少训练集设置时，请重新选择训练集并核对分辨率和重复次数。草稿保存在当前浏览器，预设保存在本机。共享电脑时建议使用独立系统账户和项目目录。

## 直接发给 Agent

> 请按本仓库 AGENTS.md 和 README.md 帮我安装并启动 LoRA Studio，连接我自己的 Kaggle 账号。浏览器授权让我操作。核对账号、GPU 配额和环境状态，告诉我还缺哪些模型和训练素材。先停在提交前，不上传文件、不构建环境包、不启动训练。
