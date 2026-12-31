'use strict'
const providerNames = { kaggle: 'Kaggle', modal: 'Modal' }
const providerKey = 'lora.studio.provider'
let provider, accounts, modelDefaults, pendingLogin

const workspaceName = () => account + ' / ' + accounts.modal.environment
const money = value => Number.isFinite(value) ? '$' + value.toFixed(2) : '—'

async function initProvider() {
  const picker = $('#provider-picker')
  picker.onclick = () => showProviders()
  accounts = await api('accounts')
  picker.disabled = false
  const saved = localStorage.getItem(providerKey)
  provider = Object.keys(providerNames).find(key => key === saved && accounts[key].username)
    || Object.keys(providerNames).find(key => accounts[key].username)
  if (!provider) {
    $('#connection').textContent = '选择并连接'
    $('#username').textContent = '未登录'
    $('nav').hidden = $('.quota').hidden = true
    $('.avatar', picker).textContent = '+'
    picker.setAttribute('aria-label', '连接算力提供商')
    $('#title').textContent = '连接算力提供商'
    $('#subtitle').textContent = '连接 Kaggle 或 Modal 账号后即可开始配置训练。'
    $('#header-tools').innerHTML = btn('connect', '连接账号', 'cloud', 'primary')
    $('#connect').onclick = showProviders
    showProviders()
    return false
  }
  const isModal = provider === 'modal'
  $('#kaggle-plan').hidden = $('#kaggle-plan').disabled = isModal
  $('#modal-plan').hidden = $('#modal-plan').disabled = !isModal
  $('#modal-cost').hidden = !isModal
  picker.title = providerNames[provider] + ' · ' + accounts[provider].username + ' · 切换算力提供商'
  picker.setAttribute('aria-label', picker.title)
  $('#username').textContent = accounts[provider].username
  if (isModal) {
    const sdxl = $('input[value="sdxl"]')
    sdxl.disabled = true
    sdxl.closest('label').hidden = true
    $('nav a[href="#datasets"]').hidden = true
    fields.namedItem('timeout_minutes').max = 1440
    $('.avatar', picker).textContent = 'M'
    $('.avatar', picker).classList.add('modal')
    $('#quota-title').textContent = '月度额度'
    $('.quota').setAttribute('aria-label', 'Modal 月度额度')
    $('#refresh-quota').setAttribute('aria-label', '刷新月度额度')
    $('#meter').setAttribute('aria-label', '预估剩余额度占比')
  }
  return true
}

function showPairingCode(code) {
  const panel = $('#modal-pairing')
  if (!panel) return
  panel.innerHTML = `<div class="actions">
    <strong>Modal 登录配对码</strong><code id="pairing-code">${esc(code)}</code>${btn('copy-pairing', '复制配对码')}
    </div><p>请在本次打开的 Modal 授权页输入此码，完成配对。</p>`
  panel.hidden = false
  const copy = $('#copy-pairing')
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(code)
      copy.textContent = '已复制'
    } catch {
      copy.textContent = '请手动复制'
    }
  }
  if (dialog.open) panel.scrollIntoView({ block: 'nearest' })
}

async function pollPairing(login) {
  if (pendingLogin !== login) return
  const result = await api('login/pairing', { login_id: login.id }).catch(() => null)
  if (pendingLogin !== login) return
  if (!result?.code) return setTimeout(() => pollPairing(login), 800)
  login.code = result.code
  showPairingCode(login.code)
}

function showLoginProgress() {
  const { key, code } = pendingLogin
  pendingLogin.controls = $$('.providers button:enabled, #refresh-accounts:enabled')
  pendingLogin.controls.forEach(el => { el.disabled = true })
  const hint = key === 'modal' ? '如需配对，请回到这里查看配对码。' : ''
  $('#connect-status').textContent = `请在默认浏览器中核对账号并授权 ${providerNames[key]}。${hint}授权后将自动进入工作台。最多等待 5 分钟。`
  if (code) showPairingCode(code)
}

function showProviders() {
  const cards = Object.entries(providerNames).map(([key, name]) => {
    const user = accounts?.[key]
    const current = key === provider && user?.username === account
    const detail = key === 'modal'
      ? '每月 $30 免费计算额度，使用 GPU 需要信用卡验证。超额按量计费，请先设置消费限制。'
      : '免费 Tesla T4 × 2，无需付款方式。每周 GPU 时长以账号配额为准。'
    const info = user?.username ? [user.username, user.environment].filter(Boolean).join(' / ') : user?.error || '未登录'
    return `<section ${current ? 'aria-current="true"' : ''}>
      <h2><span class="avatar ${key}" aria-hidden="true">${key === 'modal' ? 'M' : 'k'}</span>${name}</h2>
      <p>${detail}</p><p class="muted">${esc(info)}</p>
      <div class="actions">
        <button id="select-${key}" ${current ? 'disabled' : 'class="primary"'}>
          ${current ? '正在使用' : user?.username ? '切换到 ' + name : '登录 ' + name}</button>
        ${user?.username ? btn('login-' + key, '重新登录', '', 'bare') : ''}
      </div>
    </section>`
  }).join('')
  modal(provider ? '切换算力提供商' : '选择算力提供商',
    `<div class="block"><div class="providers">${cards}</div>
      <div class="notice" id="modal-pairing" role="status" hidden></div>
      <p class="muted" id="connect-status" role="status">登录时会在默认浏览器打开官方授权页。重新登录会更新本机 CLI 的登录信息，已提交的任务会继续运行。</p></div>`,
    btn('refresh-accounts', '重新检测登录', 'refresh'), true)
  if (pendingLogin) showLoginProgress()
  action('#refresh-accounts', async () => {
    accounts = await api('accounts')
    if (dialog.open && $('#connect-status')) showProviders()
  })
  function select(key) {
    localStorage.setItem(providerKey, key)
    location.reload()
  }
  async function login(key, force) {
    const id = key === 'modal' ? crypto.randomUUID() : undefined
    pendingLogin = { key, id }
    showLoginProgress()
    try {
      const result = api('login', { provider: key, force, login_id: id })
      if (id) pollPairing(pendingLogin)
      await result
    } finally {
      pendingLogin.controls.forEach(el => { el.disabled = false })
      pendingLogin = null
      const status = $('#connect-status')
      if (status) {
        $('#modal-pairing').hidden = true
        $('#modal-pairing').replaceChildren()
        status.textContent = '请确认浏览器已完成授权，然后重新检测登录或重试。'
      }
    }
    if (!provider || key === provider || ($('#connect-status') && dialog.open)) select(key)
    else accounts = await api('accounts')
  }
  for (const key of Object.keys(providerNames)) {
    if (accounts?.[key].username) {
      $('#select-' + key).onclick = () => select(key)
      action('#login-' + key, () => login(key, true), '等待授权…')
    } else {
      action('#select-' + key, () => login(key, false), '等待授权…')
    }
  }
}

// Paths, precision and compute settings belong to the target provider.
function presetForProvider(data) {
  if ((data.provider || 'kaggle') === provider) return data
  if (!schemas[data.engine] || (provider === 'modal' && data.engine === 'sdxl'))
    throw Error('此预设需要切换到 Kaggle 后载入。')
  const shared = ['engine', 'output_name', 'resolution', 'height', 'dataset_repeats', 'max_train_epochs',
    'network_dim', 'network_alpha', 'learning_rate', 'train_batch_size', 'optimizer_type', 'lr_scheduler', 'seed']
  const result = Object.fromEntries(shared.filter(k => Object.hasOwn(data, k)).map(k => [k, data[k]]))
  const accepted = schemas[data.engine].flatMap(g => g.fields).filter(f => !f.hidden && !f.managed && !f.disabled)
  const skip = ['mixed_precision', 'full_fp16', 'full_bf16', 'base_weights', 'enable_base_weight', 'base_weights_multiplier',
    'network_weights', 'llm_adapter_path', 'resume', 'reg_data_dir', 't5_tokenizer_path', 'prompt_file']
  result.advanced = Object.fromEntries(Object.entries(data.advanced || {}).filter(([k]) =>
    !skip.includes(k) && accepted.some(f => f.key === k)))
  return { ...result, ...(provider === 'modal' ? modelDefaults[data.engine] : data.engine === 'anima' ? remoteWeights : {}) }
}

function updateGpuOptions(rates) {
  const select = fields.namedItem('gpu')
  const options = [...select.options]
  const note = $('#gpu-value-note')
  if (!options.every(o => Number.isFinite(rates?.[o.value]) && rates[o.value] > 0)) {
    for (const option of options) option.removeAttribute('label')
    note.removeAttribute('title')
    note.textContent = '费率暂不可用，刷新额度后可比较性价比。'
    return
  }
  // NVIDIA dense BF16 Tensor Core TFLOPS per GPU dollar/hour, without structured sparsity.
  const value = option => Number(option.dataset.bf16) / rates[option.value]
  const baseline = value(options.find(o => o.value === 'L4'))
  const selected = select.value
  options.sort((a, b) => value(b) - value(a))
  for (const option of options) {
    const factor = (value(option) / baseline).toFixed(2)
    option.label = `${option.text} · ${money(rates[option.value])}/h · ${factor}×`
  }
  select.replaceChildren(...options)
  select.value = selected
  note.textContent = '按理论性价比降序排列，L4 为 1×。'
  note.title = 'BF16 稠密峰值 ÷ GPU 每小时费用，不含 CPU 和内存。实际训练速度受模型和批量等因素影响。'
}

function modalEstimate(c) {
  const { gpu, cpu, memory_gib } = c.modal
  const rates = quota?.rates
  const hourly = rates ? Number(rates[gpu]) + rates.cpu * cpu + rates.memory * memory_gib : NaN
  return { hourly, total: hourly * c.timeout_minutes / 60 }
}

function animaActivationText(plan) {
  if (plan.cfg.advanced.gradient_checkpointing === false) return '梯度检查点已关闭'
  const count = plan.anima_tail_blocks
  if (count == null) return '请重启本机 WebUI 后刷新'
  if (!count) return '0/28 层 · 不额外保留'
  const planned = `预计保留末尾 ${count}/28 层`
  return runtime.pack?.anima_auto === false
    ? `当前不额外保留。更新训练入口后${planned}` : planned
}

let activationPreview
function previewAnimaActivations() {
  const key = cfg.engine === 'anima' ? JSON.stringify(cfg) : ''
  if (activationPreview?.key !== key) {
    clearTimeout(activationPreview?.timer)
    const request = activationPreview = { key, text: '计算中…' }
    if (key) request.timer = setTimeout(async () => {
      try {
        request.plan = await api('preview', { cfg })
      } catch {
        request.text = '暂时无法估算'
      }
      if (activationPreview === request) render()
    }, 180)
  }
  if (!key) return
  $('#summary').insertAdjacentHTML('beforeend', '<dt>中间激活</dt><dd id="anima-activations"></dd>')
  render()
  function render() {
    const { plan, text } = activationPreview
    $('#anima-activations').textContent = plan ? animaActivationText(plan) : text
  }
}

function modalSummary() {
  previewAnimaActivations()
  const { hourly, total } = modalEstimate(cfg)
  $('#gpu-title').textContent = cfg.modal.gpu + ' × 1'
  const peak = fields.namedItem('gpu').selectedOptions[0]?.dataset.bf16
  $('#hardware').textContent = 'Modal · 单卡 BF16' + (peak ? ` · 峰值 ${peak} TFLOPS` : '')
  $('#modal-cost').innerHTML = pairs({ 每小时预计: money(hourly), 按时限预计: money(total) })
  $('#hint').textContent = runtime.error || (runtime.pack && !runtime.pack.ready
    ? '请先到「运行环境」检查镜像并部署训练入口'
    : Number.isFinite(total) && total > quota?.remaining ? '预计费用超过剩余额度，可能产生自费。'
      : '训练结束后自动释放 GPU，检查点单独持久保存。')
}

async function confirmModalTraining(plan, env) {
  const c = plan.cfg
  if (!env.pack?.ready) throw Error('请先在「运行环境」检查镜像、模型卷和训练入口。')
  const [q, input] = await Promise.all([api('quota'), trainingInputs(c.data_ref)])
  if (env !== runtime || page !== 'train') return
  if (account !== q.username) throw Error('工作区已变化，请刷新页面后重新确认。')
  updateQuota(q)
  const item = input.choices.find(i => i.path === c.train_data_dir && !!i.archive === c.data_zip)
  if (!item) throw Error('请重新选择本机训练集。')
  const { hourly, total } = modalEstimate(c)
  if (!Number.isFinite(total)) throw Error('暂时无法估算费用，请重新读取 Modal 费率。')
  const { cpu, memory_gib } = c.modal
  const overage = total > q.remaining
  const details = {
    工作区: workspaceName(), 输出名称: c.output_name, 训练规格: plan.summary,
    ...(c.engine === 'anima' ? { 中间激活: animaActivationText(plan) } : {}),
    运行镜像: env.pack.image, 主机: cpu + ' 核 · ' + memory_gib + ' GiB',
    训练集: (c.data_zip ? item.path + '（完整 ZIP） · ' + item.count + ' 张图片' : item.count + ' 对图文') + ' · ' + bytes(item.bytes),
    底模: c.pretrained_model_name_or_path, 文本编码器: c.qwen3, VAE: c.vae,
    每小时预计: money(hourly), 按时限预计: money(total), 预估剩余额度: money(q.remaining),
  }
  confirmAction('确认提交 Modal 单卡训练',
    `<div class="block"><dl>${pairs(details)}</dl>
      <p>确认后会将训练集上传到此工作区的 lora-inputs 临时目录，再申请 GPU。任务结束后自动释放容器并清理临时训练集。输出与检查点分别保存在 lora-outputs、lora-checkpoints。</p>
      <p class="notice">按申请的资源估算，实际费用可能更高。关闭本机不会取消训练。提交期间请保持工作台运行。</p>
      ${overage ? '<label class="check danger"><input type="checkbox" id="allow-overage">预计费用超过剩余额度，我已了解可能产生自费并同意提交。</label>' : ''}</div>`,
    '确认上传并启动训练', async () => {
      const consent = $('#allow-overage')
      if (consent) consent.disabled = true
      const saved = await api('submit', { cfg: c, confirm: 'MODAL', workspace: account,
        estimated_cost: Number(total.toFixed(2)), allow_overage: consent?.checked === true })
        .finally(() => { if (consent) consent.disabled = false })
      historyItems = [saved, ...historyItems.filter(job => job.ref !== saved.ref)]
      renderRecent()
      dialog.close()
      location.hash = 'jobs'
      toast('已提交 ' + saved.ref)
    })
  if (overage) {
    const confirm = $('#confirm')
    confirm.disabled = true
    $('#allow-overage').onchange = e => { confirm.disabled = !e.target.checked }
  }
}

function renderModalEnvironment(facts) {
  const { pack, error: reason } = runtime
  $('#env').innerHTML = `<div class="stack"><div class="resource-grid">
    <article class="env-facts">
      <div class="panel-title"><h2 data-icon>${icon('layers')}训练环境 · ${cfg.engine === 'moss' ? 'MOSS' : 'Anima'}</h2>
        ${pack ? tag(pack.ready ? 'COMPLETE' : 'ABSENT') : ''}</div>
      <p class="muted">${esc(reason || pack?.detail || (!pack ? '正在读取工作区…' : pack.ready ? '镜像、存储卷和训练入口已就绪。' : '训练环境待准备。'))}</p>
      <dl>${pairs({...facts, 工作区: workspaceName(), 训练镜像: pack?.image || '—',
        模型卷: pack ? (pack.models ? 'lora-models' : '缺失') : '—', 训练入口: pack ? (pack.app ? '已部署' : '未部署') : '—'})}</dl>
      <div class="actions section-gap">${pack ? btn('deploy-modal', pack.app ? '更新训练入口' : '部署训练入口', 'layers', 'primary') : ''}
      ${outLink(pack?.url, '打开 Modal')}</div>
    </article>
    <article class="env-facts">
      <h2 data-icon>${icon('chip')}Starter 月度额度</h2>
      ${quota ? `<dl>${pairs({月度计算额度: money(quota.total), 本月已用: money(quota.used),
        预估剩余: money(quota.remaining), 自费金额: money(quota.billed)})}</dl>` : '<p class="muted section-gap">等待账单信息，请检查账号连接。</p>'}
      <p class="muted section-gap">按 Starter 每月 $30 估算。账单可能延迟，请核对用量和自费上限。</p>
      <div class="actions section-gap">${outLink('https://modal.com/settings/usage', '查看账单与限制')}</div>
    </article></div>
    <article class="block"><h2>容器和存储</h2>
      <p class="muted">使用单次任务容器，训练结束后自动释放 GPU。可在「任务记录」中取消训练。关闭本机不会停止云端训练。</p>
      <dl>${pairs({ 只读模型: 'lora-models', 临时训练集: 'lora-inputs', 日志与输出: 'lora-outputs', 持久检查点: 'lora-checkpoints' })}</dl>
    </article></div>`
  if ($('#deploy-modal')) $('#deploy-modal').onclick = () =>
    confirmAction('部署 Modal 训练入口',
      `<p>将训练代码部署到 ${esc(workspaceName())}，准备所需的存储卷。已有的训练入口会更新。仅使用 CPU，不上传训练集或申请 GPU。</p>`,
      '确认部署', async () => {
        await refreshEnvironment(true)
        dialog.close()
      })
}
