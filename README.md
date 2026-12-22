# LoRA Studio · 用 Kaggle 训练 LoRA

在本机浏览器里准备训练集、选择模型、配置 Anima 或 SDXL，交给 Kaggle 的私有 Notebook 训练。训练后端为 [LoRA Scripts Next / Kohya](https://github.com/wochenlong/lora-scripts-next/tree/26863d6df9e72b37f3abef2b21d619f9bb8a61ed)。本机不用安装 CUDA、PyTorch 或 Node，也不用复制别人的 Notebook。模型和图片需自备。

## 第一次连接 Kaggle

1. 在浏览器登录 [Kaggle](https://www.kaggle.com/)，到 [Settings](https://www.kaggle.com/settings) 按页面要求完成账号验证。如果 GPU 或 Internet 不可用，先检查手机验证和账号权限。可在 [Code](https://www.kaggle.com/code) 新建 Notebook 查看加速器选项，无需启动会话或保存版本。
2. Windows 安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，重新打开终端确认 `uv --version` 可用。下载并解压[仓库 ZIP](https://github.com/1lch2/kaggle-lora-scripts/archive/refs/heads/main.zip)，或用 Git 克隆。
3. 双击 **start_webui.bat**。脚本用 uv 准备 Python 3.13 和项目内的 `.venv`，安装依赖并检查 Kaggle 账号。首次使用按终端提示在浏览器里核对账号并授权 Kaggle CLI，等待终端显示 `Connected to Kaggle as ...`。已登录会复用当前凭据。无需把密钥写入项目。
4. 打开 [本地工作台](http://127.0.0.1:28176)，在「运行环境」核对用户名和剩余 GPU 配额。**私有环境 Dataset 显示未构建也可以开始**，新配置默认在线安装。管理端仅供本机使用，请勿暴露到公网。

只想连接账号可以运行 `.\setup-kaggle.cmd`，仅检查已有登录用 `.\setup-kaggle.cmd --check`。账号不对时先关闭旧 WebUI，在浏览器切换账号，再运行 `.\kaggle.cmd auth login --force` 并重新检查。若仍是旧账号，检查是否设置了优先级更高的 API Token 或旧版 kaggle.json。参见 [Kaggle CLI 登录说明](https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/auth.md)。

<details>
<summary>macOS / Linux 手动启动</summary>

安装 uv 后在项目根目录执行。文件选择窗口需要桌面和 Tk，也可以直接粘贴本机绝对路径。

```sh
uv venv --python 3.13 .venv
uv pip install -r requirements-cli.txt
.venv/bin/python setup_kaggle.py
.venv/bin/python webui.py --open
```

</details>

## 跑第一份训练

1. **训练集**　准备同名图片与 UTF-8 标签，例如 `001.png` 和 `001.txt`。选文件夹或 ZIP，检查缩略图、标签和勾选范围，再确认上传到新的私有 Dataset。ZIP 可包含 `1_low/`、`3_high/` 等目录，数字表示每轮重复次数。
2. **模型库**　上传自己的 `.safetensors` 文件或目录。Anima 需要底模、VAE、Qwen3，SDXL 可先选底模。上传前核对素材授权和隐私，原图可能包含元数据。等待 Kaggle 处理完成后刷新。已有资源可跳过上传，直接在「训练配置」粘贴有权访问的 Dataset 链接或 `owner/slug` 并选文件。Kaggle Models 不能直接挂载。
3. **训练配置**　选引擎、训练集和权重，填写输出名，检查预计步数、卡数和时限。默认申请 T4 双卡，实际设备不足会停止，可改为单卡。在线安装需要联网。常用时可去「运行环境 → 用 CPU 构建」，等自己的私有环境 Dataset 就绪再切换。SDXL 仍需联网获取分词器。
4. **提交训练**　确认挂载资源、联网状态和 GPU 时限后提交。工作台会在当前账号创建独立私有 Notebook。上传和提交期间保持工作台运行。提交成功后可关闭本机，云端会继续消耗配额。**提前停止请从「任务记录」打开对应 Kaggle Notebook，取消正在运行的版本并确认状态。**
5. **查看结果**　在「任务记录」看日志，在「TensorBoard」看曲线。完成后下载权重、配置和日志到 `output/`。也可从 Kaggle 的 Code 中打开对应 Notebook 版本查看 Output。

换电脑时重新登录即可使用云端 Dataset。草稿保存在当前浏览器，任务记录和预设在本机 `.local/`，不会自动同步。可用预设导入导出迁移参数。共享电脑时建议使用独立系统账户和项目目录。

## 直接发给 Agent

> 请按本仓库 AGENTS.md 和 README.md 帮我安装并启动 LoRA Studio，连接我自己的 Kaggle 账号。浏览器授权让我操作。核对账号、GPU 配额和环境状态，告诉我还缺哪些模型和训练素材。先停在提交前，不上传文件、不构建环境包、不启动训练。
