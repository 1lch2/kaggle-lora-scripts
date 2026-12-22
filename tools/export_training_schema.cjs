// Maintenance only. Run from project root with Node >= 22.13 and a trusted, pinned checkout.
// npm install --prefix .cache/schema --no-save --ignore-scripts --no-package-lock schemastery@3.18.0
// node tools/export_training_schema.cjs
const { readFileSync, writeFileSync } = require("node:fs")
const { stripTypeScriptTypes } = require("node:module")
const { resolve } = require("node:path")
const Schema = require("../.cache/schema/node_modules/schemastery")

const root = resolve(__dirname, "..")
const upstream = (file) => readFileSync(resolve(root, "lora-scripts-next", file), "utf8")
const engines = { anima: "sd3-lora", sdxl: "lora-master" }
const sources = ["shared", ...Object.values(engines)].map((name) => ({
  name, schema: upstream("mikazuki/schema/" + name + ".ts"),
}))

// Reuse the exact conditional-field interpreter used by the upstream WebUI.
// Exclude Vue imports and validation logic. No TS/JS is executed by the local server.
const source = upstream("frontend/src/schema/adapter.ts")
const adapter = source.slice(source.indexOf("const SAMPLE_PROMPTS_DEFAULT"), source.indexOf("export function isFieldActive"))
const execute = new Function("Schema", "i18n",
  stripTypeScriptTypes(adapter).replace(/^export /gm, "") + "\nreturn executeSchemaSources"
)(Schema, { global: { t: key => key === "schema.advancedSection" ? "高级设置" : key } })

// Upstream renders the option key and a long help sentence. Keep that help
// intact, with short Chinese labels for the narrower Studio controls.
const labels = {
  model_train_type: "训练类型",
  pretrained_model_name_or_path: "底模路径",
  vae: "VAE 路径",
  qwen3: "Qwen3 路径",
  llm_adapter_path: "LLM 适配器路径",
  t5_tokenizer_path: "T5 分词器目录",
  resume: "恢复训练状态",
  qwen3_max_token_length: "Qwen3 长度上限",
  t5_max_token_length: "T5 长度上限",
  sigmoid_scale: "Sigmoid 采样缩放",
  discrete_flow_shift: "流匹配偏移",
  weighting_scheme: "时间步权重策略",
  logit_mean: "Logit 均值",
  logit_std: "Logit 标准差",
  mode_scale: "Mode 分布缩放",
  attn_mode: "注意力实现",
  split_attn: "分块计算注意力",
  vae_chunk_size: "VAE 分块大小",
  vae_disable_cache: "禁用 VAE 内部缓存",
  unsloth_offload_checkpointing: "Unsloth 激活卸载",
  prior_loss_weight: "先验损失权重",
  enable_bucket: "启用宽高比分桶",
  min_bucket_reso: "分桶最小分辨率",
  max_bucket_reso: "分桶最大分辨率",
  bucket_reso_steps: "分桶步长",
  bucket_no_upscale: "分桶时不放大小图",
  save_every_n_epochs: "保存间隔（轮）",
  save_every_n_steps: "保存间隔（步）",
  save_state: "保存训练状态",
  save_last_n_epochs_state: "保留最近几轮状态",
  max_train_epochs: "最大训练轮数",
  train_batch_size: "每批图片数",
  network_train_unet_only: "仅训练主网络",
  network_train_text_encoder_only: "仅训练文本编码器",
  learning_rate: "学习率",
  unet_lr: "主网络学习率",
  lr_scheduler: "学习率调度器",
  lr_scheduler_min_lr_ratio: "最低学习率比例",
  optimizer_type: "优化器",
  prodigy_d0: "Prodigy 初始 D",
  prodigy_d_coef: "Prodigy D 系数",
  optimizer_args_custom: "自定义优化器参数",
  network_weights: "初始网络权重",
  network_dim: "网络维度（Rank）",
  network_alpha: "网络缩放（Alpha）",
  dim_from_weights: "从权重推断维度",
  train_norm: "训练归一化层",
  network_args_custom: "自定义网络参数",
  network_dropout: "网络丢弃率",
  lokr_factor: "LoKr 分解因子",
  bypass_mode: "QLyCORIS 旁路模式",
  rank_dropout: "秩丢弃率",
  module_dropout: "模块丢弃率",
  rank_dropout_scale: "补偿秩丢弃缩放",
  conv_dim: "卷积维度",
  conv_alpha: "卷积缩放（Alpha）",
  dropout: "LyCORIS 丢弃率",
  tlora_min_rank: "T-LoRA 最小秩",
  tlora_rank_schedule: "T-LoRA 秩调度",
  tlora_orthogonal_init: "T-LoRA 正交初始化",
  pissa_niter: "PiSSA 幂迭代次数",
  pissa_oversample: "PiSSA 过采样维度",
  pissa_apply_conv2d: "PiSSA 应用于 1×1 卷积",
  pissa_export_mode: "PiSSA 导出方式",
  base_weights: "合并 LoRA 路径",
  base_weights_multiplier: "合并权重系数",
  positive_prompts: "正向提示词",
  negative_prompts: "负向提示词",
  sample_cfg: "引导强度（CFG）",
  sample_seed: "预览种子",
  sample_steps: "采样步数",
  sample_sampler: "预览采样器",
  sample_scheduler: "预览调度器",
  sample_at_first: "训练前生成预览",
  sample_every_n_epochs: "预览间隔（轮）",
  wandb_api_key: "W&B 密钥",
  caption_extension: "标签文件后缀",
  shuffle_caption: "随机打乱标签",
  weighted_captions: "启用标签权重",
  keep_tokens: "保留开头标签数",
  keep_tokens_separator: "保留标签分隔符",
  caption_dropout_every_n_epochs: "全部丢弃间隔（轮）",
  caption_tag_dropout_rate: "单标签丢弃率",
  prefer_json_caption: "优先读取 JSON 标签",
  noise_offset: "噪声偏移",
  multires_noise_iterations: "多分辨率噪声迭代次数",
  multires_noise_discount: "多分辨率噪声衰减",
  color_aug: "颜色增强",
  flip_aug: "水平翻转",
  clip_skip: "CLIP 跳过层数",
  ui_custom_params: "自定义 TOML 参数",
  full_fp16: "全 FP16 训练",
  full_bf16: "全 BF16 训练",
  lowram: "低内存模式",
  cache_latents: "缓存图像潜变量",
  cache_latents_to_disk: "图像缓存写入磁盘",
  cache_text_encoder_outputs: "缓存文本编码结果",
  cache_text_encoder_outputs_to_disk: "文本缓存写入磁盘",
  persistent_data_loader_workers: "保持加载进程常驻",
  vae_batch_size: "VAE 编码批量",
  fp8_base: "底模使用 FP8",
  fp8_base_unet: "仅主网络使用 FP8",
  max_data_loader_n_workers: "数据加载进程数",
  disable_mmap_load_safetensors: "禁用内存映射加载",
  blocks_to_swap: "交换的模型块数",
  cpu_offload_checkpointing: "检查点卸载到 CPU",
  anima_profile_window: "耗时统计间隔（步）",
  anima_nan_check_interval: "NaN 检查间隔（步）",
  anima_rope_mismatch_mode: "RoPE 不匹配处理",
  anima_rope_max_seq_tokens: "RoPE 序列长度上限",
  ddp_timeout: "分布式训练超时",
  ddp_gradient_as_bucket_view: "DDP 梯度桶视图",
  scale_v_pred_loss_like_noise_pred: "缩放 V 预测损失",
  flow_use_ot: "余弦最优传输",
  flow_uniform_static_ratio: "固定时间步偏移比例",
  flow_uniform_shift: "按分辨率调整偏移",
  contrastive_flow_matching: "启用对比流匹配",
  cfm_lambda: "对比项权重",
  flow_logit_mean: "Logit 均值",
  flow_logit_std: "Logit 标准差",
  dylora_unit: "DyLoRA 分块单位",
  down_lr_weight: "下采样层学习率权重",
  mid_lr_weight: "中间层学习率权重",
  up_lr_weight: "上采样层学习率权重",
  block_lr_zero_threshold: "分层学习率归零阈值",
  randomly_choice_prompt: "随机选取预览提示词",
  prompt_file: "预览提示词文件",
  xformers: "启用 xFormers",
  sdpa: "启用 SDPA",
}

const missingHelp = {
  prodigy_d0: "Prodigy 初始距离估计值，对应优化器参数 d0。",
  prodigy_d_coef: "控制 Prodigy 的距离估计倍率，对应优化器参数 d_coef。",
  conv_dim: "LyCORIS 卷积层的低秩维度。",
  conv_alpha: "LyCORIS 卷积层的 Alpha 缩放参数。",
  ddp_gradient_as_bucket_view: "分布式训练时让梯度共享通信桶的存储空间。",
}

const output = {}
for (const [engine, name] of Object.entries(engines)) {
  const { sections } = execute(sources, name)
  output[engine] = []
  for (const section of sections) {
    const fields = []
    for (const field of section.fields) {
      const isModel = c => c.key === "model_train_type"
      if (field.conditions.some(c => isModel(c) && c.value !== engine + "-lora")) continue
      field.conditions = field.conditions.filter(c => !isModel(c))
      if (isModel(field)) {
        field.hidden = true
        field.defaultValue = engine + "-lora"
        delete field.options
      }
      // The upstream shared SD schema also targets SD 1.5. Studio selects
      // SDXL separately, and a stale LyCORIS value must not activate LoKr.
      if (engine === "sdxl" && field.key === "lokr_factor") {
        field.conditions.unshift({key: "network_module", value: "lycoris.kohya"})
      }
      field.label = labels[field.key] || field.description?.split(/[（。，；：,]/)[0].trim() || field.key
      field.description ??= missingHelp[field.key]
      if (field.options) field.options = field.options.map(value => ({ value, label: String(value) || "自动" }))
      fields.push(field)
    }
    if (fields.length) output[engine].push({ title: section.title, fields })
  }
}
writeFileSync(resolve(root, "training_schema.json"), JSON.stringify(output, null, 2) + "\n")
