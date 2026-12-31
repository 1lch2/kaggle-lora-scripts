'use strict'
const $ = (s, root = document) => root.querySelector(s)
const $$ = (s, root = document) => [...root.querySelectorAll(s)]
const esc = (s) =>
  String(s ?? '').replace(
    /[<>&"']/g,
    (ch) => ({ '<': '&lt;', '>': '&gt;', '&': '&amp;', '"': '&quot;', "'": '&#39;' })[ch],
  )
const paths = {
  sliders: 'M3 6h4m4 0h10M3 12h10m4 0h4M3 18h4m4 0h10M7 4h4v4H7zM13 10h4v4h-4zM7 16h4v4H7z',
  images:
    'M7 3h12q2 0 2 2v12q0 2-2 2H7q-2 0-2-2V5q0-2 2-2zM2 8v11q0 3 3 3h11M5 15l4-4 4 4 3-3 5 5M14 8a1.5 1.5 0 1 0 3 0 1.5 1.5 0 1 0-3 0',
  cube: 'M12 2l9 5v10l-9 5-9-5V7zM3 7l9 5 9-5m-9 5v10m-4-17.7 9 5',
  database: 'M3 5.5a9 3.5 0 1 0 18 0 9 3.5 0 1 0-18 0M3 5.5v13a9 3.5 0 0 0 18 0v-13M3 12a9 3.5 0 0 0 18 0',
  activity: 'M3 12a9 9 0 1 1 2.7 6.4M3 5v7h6m3-5v6l4 2',
  chart: 'M3 3v18h18M6 15l5-6 4 3 6-8',
  layers: 'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  chip: 'M7 5h10q2 0 2 2v10q0 2-2 2H7q-2 0-2-2V7q0-2 2-2M9 9h6v6H9zM9 2v3m6-3v3m-6 14v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  close: 'M6 6l12 12M6 18 18 6',
  check: 'm4 12 5 5L20 6',
  right: 'm9 6 6 6-6 6',
  down: 'm6 9 6 6 6-6',
  refresh: 'M21 4v6h-6m6 0A9 9 0 0 0 4 7M3 20v-6h6m-6 0a9 9 0 0 0 17 3',
  lock: 'M7 10V7a5 5 0 1 1 10 0v3M6 10h12q2 0 2 2v7q0 2-2 2H6q-2 0-2-2v-7q0-2 2-2M12 14v3',
  play: 'M6 4q0-1 1 0l13 8-13 8q-1 1-1 0z',
  undo: 'M4 3v6h6M4 9a9 9 0 1 1 0 7',
  folder: 'M3 6q0-2 2-2h5l2 3h7q2 0 2 2v9q0 2-2 2H5q-2 0-2-2zM3 10h18',
  code: 'M8 6l-6 6 6 6m8-12 6 6-6 6M14 3l-4 18',
  bookmark: 'M6 3h12v18l-6-4-6 4z',
  save: 'M4 3h12l5 5v13H3V3zM8 3v6h8V3M7 21v-7h10v7',
  file: 'M5 2h9l5 5v15H5zM14 2v6h5m-10 5h6m-6 4h4',
  plus: 'M12 4v16M4 12h16',
  external: 'M13 4h7v7M20 4l-10 10M9 5H4v15h15v-5',
  upload: 'M12 16V3m-5 5 5-5 5 5M3 15v5h18v-5',
  download: 'M12 3v13m-5-5 5 5 5-5M3 15v5h18v-5',
  cloud: 'M6 18a5 5 0 0 1-1-9.9A7 7 0 0 1 18 9a4.5 4.5 0 1 1 0 9z',
  trash: 'M3 6h18M9 3h6M6 6l1 15h10l1-15M10 10v7m4-7v7',
  clock: 'M3 12a9 9 0 1 1 18 0 9 9 0 0 1-18 0M12 7v6l4 2',
  calculator: 'M5 2h14v20H5zM8 6h8M9 10h.5m5 0h.5M9 14h.5m5 0h.5M9 18h.5m5 0h.5',
}
const icon = (name) => `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${paths[name]}"/></svg>`
$$('[data-icon]').forEach((el) => el.insertAdjacentHTML('afterbegin', icon(el.dataset.icon)))
const btn = (id, text, symbol = '', cls = '') =>
  `<button type="button" id="${id}" class="${cls}">${symbol ? icon(symbol) : ''}${text}</button>`
const outLink = (url, text = provider === 'modal' ? '在 Modal 打开' : '在 Kaggle 打开') =>
  /^https:\/\/(?:www\.kaggle\.com|modal\.com)\//.test(url)
    ? `<a class="button" href="${esc(url)}" target="_blank" rel="noopener noreferrer">${text} ${icon('external')}</a>`
    : ''
const pairs = (obj) =>
  Object.entries(obj)
    .map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`)
    .join('')
const bytes = (n) => {
  const i = Math.min(4, Math.floor(Math.log(Math.max(n || 1, 1)) / Math.log(1024)))
  return `${(n / 1024 ** i).toFixed(i ? 1 : 0)} ${['B', 'KB', 'MB', 'GB', 'TB'][i]}`
}
const dateText = (value) =>
  value
    ? new Date(value).toLocaleString('zh-CN', {
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
        hour12: false,
      })
    : ''
const dialog = $('#dialog'),
  body = $('#dialog-body'),
  footer = $('#dialog-footer')
const form = $('#training-form'),
  fields = form.elements
let defaultCfg,
  mossDefaults,
  mossFiles,
  aliases,
  account,
  draftKey,
  quota,
  runtime,
  page,
  cfg,
  imageCount = 0,
  imageSizes,
  zipStats,
  toastTimer
const titles = { train: '训练配置', data: '训练集', model: '模型库', datasets: 'Dataset 管理', jobs: '任务记录', tensorboard: 'TensorBoard', performance: '性能监控', env: '运行环境' }
const isMetricsPage = () => page === 'tensorboard' || page === 'performance'
const slots = { data: '训练集', model: '底模', vae: 'VAE', qwen3: 'Qwen3 文本编码器' }
const slotPaths = { data: 'train_data_dir', model: 'pretrained_model_name_or_path', vae: 'vae', qwen3: 'qwen3' }
const slotRef = (key) => cfg[key + '_ref'] || (['vae', 'qwen3'].includes(key) ? cfg.model_ref : '')
async function api(route, data, signal) {
  const query = provider && route !== 'accounts' && route !== 'login'
    ? (route.includes('?') ? '&' : '?') + 'provider=' + provider : ''
  const res = await fetch(
    '/api/' + route + query,
    data === undefined
      ? { signal }
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(data),
        },
  )
  const value = await res.json()
  if (!res.ok) throw Error(value.error || '请求失败，请重新尝试')
  return value
}
function toast(message) {
  const el = $('#toast')
  el.textContent = message
  el.hidden = false
  clearTimeout(toastTimer)
  toastTimer = setTimeout(() => (el.hidden = true), 4800)
}
function error(err) {
  if (!dialog.open) return toast(err.message)
  const box = $('#dialog-error')
  box.hidden = false
  box.textContent = err.message
  box.scrollIntoView({ block: 'nearest' })
}
async function busy(el, fn, label = '处理中…') {
  if (el.disabled) return
  const old = el.innerHTML
  el.disabled = true
  el.textContent = label
  $('#dialog-error').hidden = true
  try {
    await fn()
  } catch (err) {
    error(err)
  } finally {
    el.innerHTML = old
    el.disabled = false
  }
}
function action(selector, fn, label) {
  $(selector).onclick = (e) => busy(e.currentTarget, fn, label)
}
function modal(title, html, buttons = '', wide = false) {
  $('#dialog-title').textContent = title
  $('#dialog-error').hidden = true
  body.innerHTML = html
  footer.innerHTML = buttons
  dialog.classList.toggle('wide', wide)
  if (!dialog.open) dialog.showModal()
  else ($('[autofocus]', dialog) || $('.icon', dialog)).focus()
  dialog.scrollTop = 0
}
const cancel = '<form method="dialog"><button autofocus>取消</button></form>'
function confirmAction(title, html, label, fn) {
  modal(title, html, cancel + btn('confirm', label, '', 'primary'))
  action('#confirm', fn, '请稍候…')
}
function drawSurface() {
  const canvas = document.createElement('canvas')
  canvas.setAttribute('aria-hidden', 'true')
  $('.scene').append(canvas)
  canvas.width = 850
  canvas.height = 370
  const ctx = canvas.getContext('2d')
  const shade = ctx.createLinearGradient(180, 340, 805, 165)
  shade.addColorStop(0, 'rgba(157,148,255,0)')
  shade.addColorStop(0.46, 'rgba(147,143,255,.46)')
  shade.addColorStop(1, 'rgba(203,184,255,.96)')
  ctx.strokeStyle = shade
  for (let i = 0; i < 38; i++) {
    ctx.beginPath()
    ctx.lineWidth = 1.6
    for (let x = 150; x < 860; x += 4) {
      const a = i / 38
      const y =
        328 +
        i * 2.5 +
        Math.sin(x / 100 - 1.1 + a * 3.2) * 48 -
        183 * Math.exp(-(((x - 740 + a * 160) / 136) ** 2)) -
        49 * Math.exp(-(((x - 438 + a * 100) / 126) ** 2))
      ctx.lineTo(x, y)
    }
    ctx.stroke()
  }
}
function updateQuota(q) {
  quota = q
  const left = provider === 'modal' ? q.remaining : Math.max(0, q.total - q.used - q.reserved)
  $('#remaining').innerHTML = provider === 'modal'
    ? `<b>${money(left)}</b> / ${money(q.total)}`
    : `<b>${(left / 3600).toFixed(2)}</b> / ${q.total / 3600} h 剩余`
  $('#meter').value = q.total ? left / q.total : 0
  $('#reset').textContent = provider === 'modal' ? '预估剩余额度 · 按月重置' : q.refresh ? dateText(q.refresh) + ' 重置' : ''
  $('#connection').textContent = providerNames[provider] + ' 已连接'
  $('#connection').className = 'small connected'
  $('#username').textContent = q.username
  if (provider === 'modal') {
    updateGpuOptions(q.rates)
    summary()
  }
  if (page === 'env') renderEnv()
}
async function refreshQuota() {
  const button = $('#refresh-quota')
  if (!cfg || button.disabled) return
  button.disabled = true
  button.setAttribute('aria-busy', 'true')
  try {
    updateQuota(await api('quota'))
  } catch (e) {
    $('#connection').textContent = '连接失败'
    $('#connection').className = 'small'
    $('#remaining').textContent = '暂时无法读取'
    $('#reset').textContent = e.message
    quota = null
    $('#meter').value = 0
    if (provider === 'modal') {
      updateGpuOptions(null)
      summary()
    }
    if (page === 'env') renderEnv()
  } finally {
    button.disabled = false
    button.removeAttribute('aria-busy')
  }
}
$('#refresh-quota').onclick = () => refreshQuota()
function cacheDraft() {
  localStorage.setItem(draftKey, JSON.stringify({ cfg, imageCount, engineDrafts }))
  $('#draft').innerHTML = icon('check') + '草稿已保存'
}
function migrateConfig(data) {
  const result = { ...data }
  for (const [old, key] of Object.entries(aliases)) {
    if (!Object.hasOwn(result, old)) continue
    if (!Object.hasOwn(result, key)) result[key] = result[old]
    delete result[old]
  }
  return result
}
function applyConfig(data, count = 0) {
  const defaults = data?.engine === 'moss' ? { ...defaultCfg, ...mossDefaults } : defaultCfg
  cfg = { ...defaults, ...migrateConfig(data), advanced: { ...data?.advanced } }
  imageCount = cfg.data_zip ? 0 : count
  imageSizes = null
  zipStats = null
  engineDrafts = {}
  renderConfig()
  summary()
}
function renderConfig() {
  syncEnvironment()
  $('#parameter-query').value = ''
  drawParameters()
  if (provider === 'modal') {
    for (const [key, value] of Object.entries(cfg.modal)) fields.namedItem(key).value = value
  }
  for (const [key, v] of Object.entries(cfg)) {
    const field = fields.namedItem(key)
    if (!field) continue
    if (field.type === 'checkbox') field.checked = v
    else field.value = key === 'height' && !v ? '' : String(v)
  }
  renderSlots()
}
function takeConfig() {
  if (provider === 'modal') {
    cfg.modal = {
      gpu: fields.namedItem('gpu').value,
      cpu: Number(fields.namedItem('cpu').value),
      memory_gib: Number(fields.namedItem('memory_gib').value),
    }
  }
  for (const [key, v] of Object.entries(defaultCfg)) {
    const field = fields.namedItem(key)
    if (field?.type === 'checkbox') {
      if (!field.disabled) cfg[key] = field.checked
    } else if (field)
      cfg[key] =
        typeof v === 'number'
          ? Number(field.value)
          : typeof v === 'boolean'
            ? field.value === 'true'
            : field.value
  }
  return cfg
}
async function recount() {
  const { data_ref: ref, train_data_dir: dir } = cfg
  if (!ref) return
  const current = cfg
  try {
    const {choices} = await trainingInputs(ref)
    if (current !== cfg || ref !== cfg.data_ref || dir !== cfg.train_data_dir) return
    const item = choices.find(i => i.path === dir && !!i.groups === !!cfg.data_groups.length && !!i.archive === cfg.data_zip)
    if (provider === 'modal' && !item) throw Error('本地选择已失效')
    imageCount = item?.count || 0
    imageSizes = item?.image_sizes
    zipStats = item?.zip_stats
    if (item?.groups) cfg.data_groups = item.groups
    renderSlots()
    summary()
  } catch {
    if (current === cfg && ref === cfg.data_ref && dir === cfg.train_data_dir) {
      if (provider === 'modal') {
        setAsset('data', '', '.')
        toast('本地训练集已失效，请重新选择。')
        return
      }
      imageCount = 0
      summary()
    }
  }
}
function setAsset(key, ref, path, item = {}) {
  cfg[key + '_ref'] = ref
  cfg[slotPaths[key]] = path
  if (key === 'data') {
    imageCount = item.count || 0
    imageSizes = item.image_sizes
    zipStats = item.zip_stats
    cfg.data_groups = item.groups || []
    cfg.data_zip = !!item.archive
  }
  renderSlots()
  summary()
  cacheDraft()
}
function renderSlots() {
  const hints = {
    data: '选择训练集、重复次数目录或 ZIP',
    model: '选择 .safetensors 底模',
    vae: '选择 VAE 权重',
    qwen3: '选择 Qwen3 权重',
  }
  const symbols = { data: 'images', model: 'cube', vae: 'layers', qwen3: 'file' }
  const sdxl = cfg.engine === 'sdxl'
  const moss = cfg.engine === 'moss'
  slots.qwen3 = moss ? 'Qwen3.5-9B 文本编码器' : 'Qwen3 文本编码器'
  if (moss) {
    for (const [key, names] of Object.entries(mossFiles)) hints[key] = '选择 ' + names.join(' 或 ')
  }
  for (const [key, label] of Object.entries(slots)) {
    const el = $('#slot-' + key)
    el.hidden = key === 'qwen3' && sdxl
    el.classList.toggle('span', ['data', 'model'].includes(key) || (key === 'vae' && sdxl))
    const ref = slotRef(key),
      path = cfg[slotPaths[key]]
    const title = provider === 'modal' && key === 'data' && ref
      ? cfg.data_zip ? path + ' · 本机 ZIP' : '本机选择 · ' + imageCount + ' 对图文'
      : ref && path ? ref + (path === '.' ? '' : '/' + path) : ''
    el.innerHTML = `<div class="slot-label"><span class="label" id="label-${key}">${label}${key === 'vae' && sdxl ? '（可选）' : ''}</span>
      ${key === 'data' ? btn('epoch-calculator', '轮数计算器', 'calculator', 'bare') : ''}
      ${title ? '<button type="button" class="bare clear-slot">清除</button>' : ''}</div>
      <button class="slot ${title ? 'filled' : ''}" type="button" aria-labelledby="label-${key} val-${key}" title="${esc(title || hints[key])}">
      ${icon(symbols[key])}<span id="val-${key}">${esc(title || hints[key])}</span>${icon('down')}</button>`
    $('.slot', el).onclick = () => openPicker(key)
    if (title) $('.clear-slot', el).onclick = () => setAsset(key, '', key === 'data' ? '.' : '')
  }
  $('#epoch-calculator').onclick = openEpochCalculator
  const grouped = cfg.data_groups.length > 0 || zipStats?.default_count === 0
  fields.namedItem('dataset_repeats').disabled = grouped
  $('#repeat-label').textContent = grouped ? '重复次数 · 按目录' : cfg.data_zip ? '重复次数 · 无前缀时' : '重复次数 · Repeats'
  const info = $('#data-layout')
  info.hidden = !grouped && !cfg.data_zip
  if (cfg.data_zip && provider === 'modal') {
    if (!zipStats) info.textContent = '正在读取本机 ZIP 图片尺寸和重复次数…'
    else if (!zipStats.fixed_samples) info.textContent = `共 ${imageCount} 张图片，均按表单重复次数计算。`
    else if (!zipStats.default_count) info.textContent = `共 ${imageCount} 张图片，均按目录前缀重复。`
    else info.textContent = `共 ${imageCount} 张图片。带前缀目录每轮提供 ${zipStats.fixed_samples} 个样本，另有 ${zipStats.default_count} 张按表单重复次数计算。`
  } else if (cfg.data_zip) {
    info.textContent = '云端会解压 ZIP，读取各图片目录的重复次数和标签。实际张数和步数在训练日志中显示。'
  } else if (grouped) {
    info.innerHTML = `<div class="row"><strong>${cfg.data_groups.length} 个训练目录 · 每轮 ${weightedSamples()} 个样本</strong>
      <button type="button" class="bare link" id="choose-folder">改选单个目录</button></div>
      <dl>${cfg.data_groups.map(g => `<dt>${esc(g.name)}</dt><dd>${g.count} 张 × ${g.repeats} = ${g.count * g.repeats}</dd>`).join('')}</dl>`
    action('#choose-folder', async () => {
      const ref = cfg.data_ref
      const {files, choices} = await trainingInputs(ref)
      if (cfg.data_ref === ref) pickFiles('data', ref, files, choices, true)
    })
  }
}
function weightedSamples() {
  if (zipStats) return zipStats.fixed_samples + zipStats.default_count * cfg.dataset_repeats
  return cfg.data_groups.length
    ? cfg.data_groups.reduce((total, g) => total + g.count * g.repeats, 0)
    : imageCount * cfg.dataset_repeats
}
function trainingEstimate(samples = weightedSamples()) {
  const p = parameterValues
  const cards = provider === 'modal' ? 1 : Number(fields.namedItem('num_gpus').value)
  const accumulation = p.gradient_accumulation_steps || 1
  const batch = cfg.train_batch_size * cards * accumulation
  const fixed = cfg.engine === 'moss' ? p.max_train_steps
    : p.ui_custom_params?.match(/^\s*["']?max_train_steps["']?\s*=\s*\+?([\d_]+)/m)?.[1].replaceAll('_', '')
  const base = { cards, accumulation, batch, fixed }
  if (provider === 'modal' && cfg.engine === 'moss') {
    // MOSS count batching drops incomplete batches and accumulates across epochs.
    const batches = Math.floor(samples / cfg.train_batch_size)
    return { ...base, batches, perEpoch: batches / accumulation }
  }
  if (provider === 'modal' && p.enable_bucket && imageSizes?.length) {
    const buckets = animaBuckets(imageSizes, cfg, p)
    let batches = 0
    if (buckets) {
      for (const count of buckets.values()) batches += Math.ceil(count / cfg.train_batch_size)
    }
    return { ...base, buckets, batches, perEpoch: Math.ceil(batches / accumulation) }
  }
  return { ...base, perEpoch: Math.ceil(samples * (p.reg_data_dir ? 2 : 1) / batch) }
}
function openEpochCalculator() {
  const p = parameterValues
  const moss = cfg.engine === 'moss'
  const samples = weightedSamples()
  const { cards, accumulation, batch, fixed, perEpoch, buckets, batches } = trainingEstimate()
  if (!cfg.data_ref) return toast('请先选择训练集。')
  if (!moss && fixed) return toast('自定义 TOML 中的 max_train_steps 会覆盖轮数，请先移除该参数。')
  for (const key of ['dataset_repeats', 'train_batch_size', 'gradient_accumulation_steps']) {
    if (!fields.namedItem(key).reportValidity()) return
  }
  const manualZip = cfg.data_zip && provider === 'kaggle'
  if (!manualZip && !samples) return toast('尚未读到图片数量，请重新选择训练集。')
  if (buckets === null) return toast('请检查目标分辨率、图片尺寸和分桶设置。')
  if (moss && batches === 0) return toast('每轮样本不足一个完整批次，请减小单卡批量或增加重复次数。')

  const limit = Number(fields.namedItem('max_train_epochs').max)
  const interval = moss && perEpoch && p.save_every_n_steps
    ? Math.max(1, Math.round(p.save_every_n_steps / perEpoch)) : p.save_every_n_epochs || 1
  const target = moss ? Number(fixed) : perEpoch * cfg.max_train_epochs
  const source = zipStats ? `ZIP · ${imageCount} 张，按目录重复后`
    : cfg.data_groups.length ? `${cfg.data_groups.length} 个目录合计` : `${imageCount} 张 × ${cfg.dataset_repeats} 次`
  const method = provider === 'kaggle' ? '分桶后实际步数可能有差异。'
    : moss ? 'MOSS 跨尺寸组批，舍弃不足一批的样本，梯度累加可跨轮。'
      : buckets ? '各桶独立组批，不足一批也计入，再按梯度累加步数折算。'
        : p.enable_bucket ? '未读取到完整图片尺寸，按总样本数估算。' : '已关闭分桶。'
  modal(
    '训练轮数计算器',
    `<form id="epoch-plan" class="block">
      ${manualZip ? '<label>ZIP 每轮样本数（含重复次数）<input id="epoch-samples" type="number" min="1" required placeholder="仅用于估算，按各目录张数 × 重复次数求和" autofocus></label>' : ''}
      <dl>
        ${manualZip ? '' : pairs({ 每轮样本: source + ' = ' + samples.toLocaleString() })}
        ${pairs({
          训练卡数: provider === 'modal' ? cfg.modal.gpu + ' × 1' : fields.namedItem('num_gpus').selectedOptions[0].textContent,
          有效批量: `每卡 ${cfg.train_batch_size} × ${cards} 卡${accumulation > 1 ? ' × 梯度累加 ' + accumulation : ''} = ${batch}`,
          ...(batches ? { 每轮批次: buckets ? `${buckets.size} 个桶 · ${batches} 批` : `${batches} 批` } : {}),
        })}
        <dt>每轮预计步数</dt><dd id="epoch-steps"></dd>
      </dl>
      <div class="fields">
        <label>期望总步数<input id="epoch-target" type="number" min="1" required value="${target || ''}" ${manualZip ? '' : 'autofocus'}></label>
        <label>每隔几轮保存<input id="epoch-interval" type="number" min="1" max="${limit}" required value="${Number(interval)}"></label>
      </div>
      <div id="epoch-result" role="status" class="notice"></div>
      <p class="muted">按保存间隔的整数倍取最接近目标的轮数，最多 ${limit} 轮。${method}${p.reg_data_dir ? '已按正则化数据等量估算。' : ''}${!moss && p.save_every_n_steps ? `保留原有的每 ${esc(p.save_every_n_steps)} 步保存设置。` : ''}</p>
    </form>`,
    cancel + '<button class="primary" form="epoch-plan" id="apply-epochs">填入训练配置</button>',
  )
  const plan = $('#epoch-plan'), result = $('#epoch-result'), apply = $('#apply-epochs')
  const goal = $('#epoch-target'), every = $('#epoch-interval'), manual = $('#epoch-samples')
  function calculate() {
    const steps = manual ? trainingEstimate(manual.valueAsNumber).perEpoch : perEpoch
    $('#epoch-steps').textContent = steps > 0 ? steps.toLocaleString() + ' 步' : '—'
    apply.disabled = true
    if (!plan.matches(':valid') || !Number.isSafeInteger(goal.valueAsNumber) || !Number.isSafeInteger(Math.ceil(steps * limit))) {
      result.textContent = `请填写正整数，保存间隔为 1–${limit} 轮。`
      return
    }
    const n = every.valueAsNumber
    const stepsFor = epochs => moss && batches ? Math.ceil(epochs * batches / accumulation) : epochs * steps
    // Compare the nearest two save boundaries. Equal distances favor the shorter run.
    const next = Math.min(Math.floor(limit / n), Math.max(1, Math.ceil(goal.valueAsNumber / (n * steps))))
    const distance = count => Math.abs(stepsFor(count * n) - goal.valueAsNumber)
    const count = next > 1 && distance(next - 1) <= distance(next) ? next - 1 : next
    const epochs = count * n
    const total = stepsFor(epochs)
    const unit = stepsFor(n)
    const diff = total - goal.valueAsNumber
    const delta = diff ? `比目标${diff > 0 ? '多' : '少'} ${Math.abs(diff).toLocaleString()} 步` : '与目标一致'
    result.innerHTML = `<strong>${epochs} 轮 · 约 ${total.toLocaleString()} 步</strong>
      <p>${delta} · ${moss ? `MOSS 按步填入，每 ${unit.toLocaleString()} 步保存` : `每 ${n} 轮保存一次`}</p>`
    if (moss && total <= p.lr_warmup_steps) {
      result.insertAdjacentHTML('beforeend', '<p>总步数须大于学习率预热步数。</p>')
      return
    }
    apply.disabled = false
    return { epochs, total, unit, n }
  }
  plan.oninput = calculate
  plan.onsubmit = e => {
    e.preventDefault()
    if (samples !== weightedSamples()) {
      dialog.close()
      return toast('训练集统计已更新，请重新计算。')
    }
    const next = calculate()
    if (!next) return
    const duration = fields.namedItem(moss ? 'max_train_steps' : 'max_train_epochs')
    const save = fields.namedItem(moss ? 'save_every_n_steps' : 'save_every_n_epochs')
    duration.value = moss ? next.total : next.epochs
    if (moss) readParameter(duration)
    save.value = moss ? next.unit : next.n
    save.dispatchEvent(new Event('input', { bubbles: true }))
    dialog.close()
    toast('已填入训练配置')
  }
  calculate()
  if (!manual) goal.select()
}
function summary() {
  const p = parameterValues
  const moss = cfg.engine === 'moss'
  const { cards, batch, fixed, perEpoch, buckets, batches } = trainingEstimate()
  const steps = fixed != null ? Number(fixed) : perEpoch * cfg.max_train_epochs
  const save = [p.save_every_n_epochs && '每 ' + p.save_every_n_epochs + ' 轮', p.save_every_n_steps && '每 ' + p.save_every_n_steps + ' 步'].filter(Boolean)
  $('#summary').innerHTML = pairs({
    训练方式: moss ? 'MOSS-Image · LoRA' : (cfg.engine === 'anima' ? 'Anima' : 'SDXL') + ' · ' + (p.lora_type || p.network_module || '').replace('networks.', ''),
    训练图片: cfg.data_zip && provider === 'kaggle' ? 'ZIP · 云端统计' : imageCount ? imageCount + ' 张' : cfg.data_ref ? '待核对' : '未选择',
    ...(provider === 'modal' && imageCount ? { 每轮样本: weightedSamples().toLocaleString(),
      ...(buckets ? { 每轮分桶: `${buckets.size} 个桶 · ${batches} 批` } : {}),
      每轮预计步数: perEpoch > 0 && Number.isFinite(perEpoch) ? perEpoch.toLocaleString() : '—' } : {}),
    有效批量: batch || '—',
    预计总步数: steps && Number.isFinite(steps) ? (fixed ? '' : '≈ ') + steps.toLocaleString() : '—',
    保存间隔: save.join(' / ') || '训练结束时',
  })
  const hints = []
  if (provider === 'modal' && imageCount) {
    if (moss && batches === 0) hints.push('样本不足一个完整批次，请减小单卡批量或增加重复次数。')
    if (buckets === null) hints.push('请检查目标分辨率、图片尺寸和分桶设置。')
    else if (!moss && p.enable_bucket && !imageSizes?.length) hints.push('未读取到完整图片尺寸，步数按总样本数估算。')
  }
  if (cfg.optimizer_type.startsWith('DAdapt')) hints.push('DAdapt 会按上游规则把三项学习率设置为 1。')
  if (cfg.optimizer_type === 'EmoSens') hints.push('EmoSens 建议将学习率调整到 1。')
  if (p.unet_lr || p.text_encoder_lr) hints.push('已设置分组学习率，优先于总学习率。')
  if (p.cache_latents_to_disk || p.cache_text_encoder_outputs_to_disk || p.prefer_json_caption) hints.push('训练前会复制图片和标签到可写临时目录。')
  if (moss) {
    const precision = provider === 'modal'
      ? '使用 BF16 底模和 Qwen3.5 文本编码器，VAE 使用 FP32。关闭 FP16 残差缩放'
      : '缓存 Qwen3.5 INT8 文本嵌入和潜变量，启用 FP16 在线修正'
    hints.push(`KohakuMossTrainer 按原图比例分桶，目标面积为 ${cfg.resolution} × ${cfg.resolution}，小图不放大。${precision}，仅训练 DiT LoRA。单卡批量为 ${cfg.train_batch_size}，使用 ${cfg.optimizer_type}。每步指标见 TensorBoard。`)
  } else {
    if (provider === 'modal') hints.push('单卡 BF16 混合精度训练。LoRA 保存精度可在「更多训练参数」中单独调整。')
    if (fixed) hints.push('自定义总步数会覆盖训练轮数。')
  }
  $('#training-tips').hidden = !hints.length
  $('#training-tips').textContent = hints.join(' ')
  if (provider === 'modal') return modalSummary()
  $('#gpu-title').textContent = 'Tesla T4 × ' + cards
  $('#hardware').textContent = cards === 2 ? 'Kaggle · Accelerate 双卡训练' : 'Kaggle · 单卡训练'
  const {pack, error: packError} = runtime
  const packState = packError ? '查询失败' : !pack ? '检查中' : pack.ready ? '已就绪' : states[pack.state] || pack.state
  $('#pack-state').textContent = (moss ? 'MOSS' : 'Kohya') + ' 包 · ' + packState
  fields.namedItem('use_pack').querySelector('[value="true"]').textContent = moss ? 'MOSS 私有环境 Dataset' : '私有环境 Dataset'
  const sync = fields.namedItem('checkpoint_sync')
  sync.disabled = moss || !Object.hasOwn(defaultCfg, 'checkpoint_sync')
  $('#checkpoint-hint').textContent = moss ? 'MOSS 不支持中途同步，任务结束后从 Notebook Output 下载。'
    : sync.disabled ? '请重启本机 WebUI 后刷新页面以启用此功能。'
    : !cfg.checkpoint_sync ? '关闭后仅通过 Notebook Output 获取权重。'
    : !save.length ? '当前只在训练结束时保存。请设置每几轮或每几步保存一次，才能中途下载。'
    : '每次保存后上传到本次任务的私有 Dataset。可在「任务记录」下载各版本。'
  const net = fields.namedItem('internet')
  net.disabled = cfg.checkpoint_sync || !cfg.use_pack || cfg.engine === 'sdxl'
  net.checked = net.disabled || cfg.internet
  $('#network-hint').textContent = cfg.checkpoint_sync ? '同步中途权重需要联网' : !cfg.use_pack ? '在线安装需要联网' : cfg.engine === 'sdxl' ? '联网获取 SDXL 分词器' : cfg.internet ? '允许云端任务访问网络' : '从私有 Dataset 离线运行'
  $('#hint').textContent =
    cfg.use_pack && !pack?.ready ? '环境 Dataset 尚未就绪，请在运行环境页检查状态' : '确认提交后才会使用 GPU 配额'
}
form.oninput = (e) => {
  if (e.target.id === 'parameter-query') return filterParameters()
  const old = cfg.engine
  takeConfig()
  if (e.target.hasAttribute('data-option')) readParameter(e.target)
  if (e.target.name === 'engine') switchEngine(old)
  else syncParameters()
  summary()
  if (form.matches(':valid')) cacheDraft()
  else $('#draft').textContent = '参数待修正'
}
$('#restore').onclick = () => {
  const keys = [
    'advanced',
    'height',
    'resolution',
    'max_train_epochs',
    'network_dim',
    'network_alpha',
    'learning_rate',
    'dataset_repeats',
    'seed',
    'train_batch_size',
    'lr_scheduler',
    'optimizer_type',
  ]
  const defaults = cfg.engine === 'moss' ? { ...defaultCfg, ...mossDefaults } : defaultCfg
  for (const key of keys) cfg[key] = key === 'advanced' ? {} : defaults[key]
  if (provider === 'modal') cfg.modal = { ...defaults.modal, cpu: cfg.modal.cpu }
  renderConfig()
  summary()
  cacheDraft()
}
form.onsubmit = async (e) => {
  e.preventDefault()
  await busy(
    $('.submit'),
    async () => {
      const env = runtime
      const plan = await api('preview', { cfg: takeConfig() })
      if (env !== runtime) return
      if (plan.missing.length) {
        modal(
          '请先补全训练输入',
          `<p>还需要选择${esc(plan.missing.join('、'))}。</p>`,
          cancel + btn('fill', '去选择', 'right', 'primary'),
        )
        $('#fill').onclick = () =>
          openPicker({ 训练集: 'data', 底模: 'model', VAE: 'vae', Qwen3: 'qwen3', 'Qwen3.5': 'qwen3' }[plan.missing[0]])
        return
      }
      const {pack} = env
      if (provider === 'modal') return confirmModalTraining(plan, env)
      if (plan.cfg.use_pack && !pack?.ready) throw Error('请刷新运行环境状态或切换到在线安装')
      const q = await api('quota')
      if (env !== runtime) return
      updateQuota(q)
      const remaining = (q.total - q.used - q.reserved) / 60
      if (remaining < 1) throw Error('GPU 配额不足 1 分钟')
      const c = plan.cfg
      const inputs = Object.entries(slots)
        .filter(([k]) => k === 'data' || c[slotPaths[k]])
        .map(([k, label]) => [label, (c[k + '_ref'] || c.model_ref) + '/' + c[slotPaths[k]]])
      confirmAction(
        '确认启动 T4 × ' + c.num_gpus + ' 训练',
        `<div class="block"><p class="notice">将在 ${esc(q.username)} 下创建新的私密 Notebook，开始后消耗本周 GPU 配额。关闭本地页面不会停止云端任务。</p>
      ${c.checkpoint_sync ? `<p>本次任务将在 ${esc(q.username)} 账号下新建一个私有 Kaggle Dataset。每次保存时仅上传 LoRA 权重和 SHA-256 校验文件，各版本会保留并占用存储空间。</p>` : ''}
      <dl>${pairs({ 输出名称: c.output_name, ...Object.fromEntries(inputs), 挂载资源: plan.sources.join('、'), 训练规格: plan.summary, 网络: plan.internet ? '允许联网' : '离线', 环境: c.use_pack ? pack.dataset : '在线安装', 'GPU 上限': Math.min(c.timeout_minutes, Math.floor(remaining)) + ' 分钟' })}</dl></div>`,
        '确认提交训练',
        async () => {
          const saved = await api('submit', { cfg: c, confirm: 'T4' })
          historyItems = [saved, ...historyItems.filter(job => job.ref !== saved.ref)]
          renderRecent()
          dialog.close()
          location.hash = 'jobs'
          toast('已提交 ' + saved.ref)
        },
      )
    },
    '正在检查…',
  )
}
async function showToml() {
  if (!form.reportValidity()) return
  const p = await api('preview', { cfg: takeConfig() })
  modal(
    '训练配置预览',
    `<div class="block"><p class="muted">云端按挂载位置解析路径。${p.cfg.engine === 'moss' ? 'MOSS 训练时会将以下参数转换成 KohakuMossTrainer 原生配置。' : ''}${p.stage ? '图文会暂存到可写临时目录。' : ''}可导入的本地预设请在「预设管理」中导出。</p>
    ${provider === 'modal' && p.cfg.engine === 'anima' ? `<p>中间激活 · ${esc(animaActivationText(p))}。保留层数由训练入口自动应用，无需写入 TOML。</p>` : ''}
    <h3>train.toml</h3><pre class="log" tabindex="0" aria-label="训练配置">${esc(p.toml)}</pre><h3>dataset.toml</h3>
    <pre class="log" tabindex="0" aria-label="数据集配置">${esc(p.dataset_toml)}</pre>${p.prompt ? '<h3>sample-prompts.txt</h3><pre class="log" tabindex="0">' + esc(p.prompt) + '</pre>' : ''}</div>`,
    '',
    true,
  )
}
async function presets() {
  const names = await api('presets')
  modal(
    '预设管理',
    `<div class="block"><div class="path-row"><label>预设名称<input id="preset-name" placeholder="例如 Anima 人物训练" maxlength="48" autofocus></label>${btn('save-preset', '保存当前配置', 'save', 'primary')}</div>
    <div>${names.length ? names.map((n, i) => `<div class="line row"><strong>${esc(n)}</strong><div class="actions">${btn('load' + i, '载入')}<button class="icon danger" id="del${i}" aria-label="删除预设 ${esc(n)}">${icon('trash')}</button></div></div>`).join('') : '<p class="muted">暂无本地预设</p>'}</div>
    <div class="notice">${cfg.engine === 'moss' ? 'MOSS 预设供工作台复用，提交时自动转换成 KohakuMossTrainer 配置。' : '预设使用 sd-scripts TOML 格式，工作台设置保存在注释中。'}跨机器使用时请核对模型和训练集路径。</div></div>`,
    '<input id="import-file" type="file" accept=".toml" hidden>' +
      btn('import', '导入 TOML', 'upload') +
      btn('export', '导出当前预设', 'download'),
  )
  const presetInput = $('#preset-name')
  const apply = (data) => {
    if (!dialog.open || !presetInput.isConnected) return
    const switched = (data.provider || 'kaggle') !== provider
    applyConfig(presetForProvider(data))
    cacheDraft()
    dialog.close()
    toast(switched ? '已载入通用训练参数，请重新选择训练集并核对模型、精度及运行计划。'
      : cfg.data_ref ? '已载入预设' : '已载入预设，请选择训练集并核对分辨率')
    recount()
  }
  names.forEach((name, i) => {
    action('#load' + i, async () => apply(await api('presets', { action: 'load', name })))
    $('#del' + i).onclick = () =>
      confirmAction(
        '删除本地预设',
        `<p>删除「${esc(name)}」？此操作不会影响已提交的任务。</p>`,
        '确认删除',
        async () => {
          await api('presets', { action: 'delete', name, confirm: true })
          await presets()
        },
      )
  })
  action('#save-preset', async () => {
    const name = presetInput.value.trim()
    const save = async (overwrite) => {
      await api('presets', { action: 'save', name, cfg: takeConfig(), overwrite })
      dialog.close()
      toast('已保存预设 ' + name)
    }
    if (names.some((n) => n.toLowerCase() === name.toLowerCase()))
      confirmAction('覆盖本地预设', `<p>将「${esc(name)}」替换为当前配置？</p>`, '确认覆盖', () => save(true))
    else await save(false)
  })
  $('#import').onclick = () => $('#import-file').click()
  $('#import-file').onchange = async (e) => {
    const file = e.target.files[0]
    e.target.value = ''
    if (!file) return
    try {
      if (file.size > 100000) throw Error('预设文件过大')
      apply(await api('presets', { action: 'import', text: await file.text() }))
    } catch (err) {
      error(err)
    }
  }
  action('#export', async () => {
    const { text } = await api('presets', { action: 'export', cfg: takeConfig() })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(new Blob([text], { type: 'application/toml' }))
    a.download = cfg.output_name + '.toml'
    a.click()
    setTimeout(() => URL.revokeObjectURL(a.href), 2000)
  })
}
function route() {
  if (isMetricsPage()) stopMetrics()
  page = Object.hasOwn(titles, location.hash.slice(1)) ? location.hash.slice(1) : 'train'
  if (provider === 'modal' && page === 'datasets') page = 'model'
  if (dialog.open) dialog.close()
  $$('nav a').forEach((el) =>
    el.hash === '#' + page ? el.setAttribute('aria-current', 'page') : el.removeAttribute('aria-current'),
  )
  $('#title').textContent = titles[page]
  document.title = titles[page] + ' · LoRA Studio'
  $('#subtitle').textContent = (provider === 'modal' && {
    data: '选择本机训练集，在确认提交训练后上传，任务结束后清理云端临时副本。',
    model: '从 lora-models 选择模型或上传新权重，训练时以只读方式挂载。',
    env: '检查 Modal 工作区、额度、训练镜像和存储卷。',
    jobs: '查看当前 Modal 工作区的训练任务、日志、检查点和输出。',
  }[page]) ||
    {
      train: !cfg.model_ref && !cfg.data_ref ? '首次使用请先在「运行环境」核对账号和配额，再选择模型和训练集。' : '',
      data: '整包上传 ZIP，或从文件夹勾选图文对，创建 Kaggle 私有 Dataset。',
      model: '管理底模、VAE 和文本编码器权重。',
      datasets: '管理当前账号拥有的 Kaggle Dataset。删除高风险资源前需输入完整标识。',
      jobs: '查看训练状态、运行日志和输出文件。',
      env: '检查 Kaggle 账号、GPU 配额与私有环境包。',
    }[page] || ''
  const section = isMetricsPage() ? 'tensorboard' : ['data', 'model'].includes(page) ? 'resources' : page
  $$('main > section').forEach(el => (el.hidden = el.id !== section))
  $('#header-tools').replaceChildren()
  if (page === 'train') {
    $('#header-tools').innerHTML = btn('presets', '预设管理', 'bookmark') + btn('toml', '查看 TOML', 'code')
    action('#presets', presets)
    action('#toml', showToml)
  } else if (page === 'jobs') renderJobs()
  else if (page === 'datasets') datasetsPage()
  else if (isMetricsPage()) renderMetrics()
  else if (page === 'env') renderEnv()
  else libraryPage(page)
  window.scrollTo(0, 0)
}
async function init() {
  drawSurface()
  try {
    if (!await initProvider()) return
    const boot = await api('config')
    account = boot.username || '未登录'
    defaultCfg = boot.defaults
    mossDefaults = boot.moss_defaults
    mossFiles = { model: boot.moss_dit_files, vae: [boot.moss_files.vae], qwen3: [boot.moss_files.qwen3] }
    aliases = boot.aliases
    schemas = boot.schemas
    modelDefaults = boot.model_defaults || {}
    remoteWeights = migrateConfig(provider === 'modal' ? modelDefaults.anima : boot.weights)
    $('#username').textContent = account
    draftKey = 'lora.studio.' + (provider === 'modal' ? 'modal.' + account + '.' + boot.environment : account)
    const draft = JSON.parse(localStorage.getItem(draftKey) || '{}')
    applyConfig(draft.cfg || remoteWeights, draft.imageCount)
    if (provider === 'kaggle' && draft.cfg && !Object.hasOwn(draft.cfg, 'checkpoint_sync') && cfg.checkpoint_sync)
      toast('已恢复旧草稿。新增的「同步中途权重」默认开启，需要联网，可在运行计划中关闭。')
    engineDrafts = draft.engineDrafts || {}
    for (const engine of Object.keys(engineDrafts)) engineDrafts[engine] = migrateConfig(engineDrafts[engine])
    recount()
    window.addEventListener('hashchange', route)
    route()
    refreshQuota()
    refreshJobs({ sync: true })
  } catch (e) {
    $('#title').textContent = '连接失败'
    $('#subtitle').textContent = '请点击账号头像重新检测登录，或刷新页面重试。'
    $('#provider-picker').disabled = false
    error(e)
  }
}
window.addEventListener('DOMContentLoaded', init)
