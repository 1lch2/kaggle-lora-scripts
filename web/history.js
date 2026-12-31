'use strict'
const states = {
  COMPLETE: '已完成',
  RUNNING: '运行中',
  QUEUED: '排队中',
  ERROR: '失败',
  UNKNOWN: '待核实',
  CANCEL_REQUESTED: '取消中',
  CANCEL_ACKNOWLEDGED: '已取消',
  NEW_SCRIPT: '已创建',
  ABSENT: '未构建',
  CONFLICT: '名称冲突',
}
const ongoing = (state) => ['QUEUED', 'RUNNING', 'NEW_SCRIPT', 'CANCEL_REQUESTED'].includes(state)
const deletingJobs = new Set()
const removedDuringRefresh = new Set()
const tag = (state) =>
  `<span class="tag ${state === 'COMPLETE' ? 'ok' : ongoing(state) ? 'wait' : ['ERROR', 'CONFLICT'].includes(state) ? 'bad' : ''}">${esc(states[state] || state)}</span>`
let historyItems = [],
  jobError,
  syncWarning,
  loadingHistory = false,
  logTimer
function syncEnvironment() {
  const endpoint = cfg.engine === 'moss' ? 'environment?engine=moss' : 'environment'
  if (runtime?.endpoint === endpoint) return
  runtime = { endpoint }
  refreshEnvironment()
}
async function refreshEnvironment(build = false) {
  const env = runtime
  if (env.loading) {
    if (build) throw Error('正在检查环境包，请稍后重试')
    return
  }
  env.loading = true
  try {
    env.pack = await api(env.endpoint, build
      ? provider === 'modal' ? { confirm: 'CPU', engine: cfg.engine, workspace: account } : { confirm: 'CPU' }
      : undefined)
    env.error = null
  } catch (e) {
    if (build) throw e
    env.error = e.message
    env.pack = null
  } finally {
    env.loading = false
    if (env === runtime) {
      summary()
      if (page === 'env') renderEnv()
    }
  }
}
function renderEnv() {
  $('#header-tools').innerHTML = btn('refresh-env', '刷新状态', 'refresh')
  action('#refresh-env', () => Promise.all([refreshEnvironment(), refreshQuota()]))
  const q = quota
  const duration = (s) =>
    `${Math.floor(s / 3600)} 小时 ${Math.floor((s % 3600) / 60)} 分 ${Math.floor(s % 60)} 秒`
  const { pack, error: envError } = runtime
  const moss = cfg.engine === 'moss'
  const project = moss ? 'KohakuBlueleaf/KohakuMossTrainer' : 'wochenlong/lora-scripts-next'
  const facts = moss
    ? { 训练后端: 'KohakuMossTrainer', 运行时: 'Python 3.12 · CUDA 12.6', 依赖版本: 'PyTorch 2.13.0 · torchvision 0.28.0' }
    : { 训练后端: 'Kohya / sd-scripts', 运行时: 'Python 3.10 · CUDA 12.8', 依赖版本: 'PyTorch 2.7.0 · xFormers 0.0.30' }
  if (provider === 'modal') return renderModalEnvironment({ 训练后端: facts.训练后端 })
  const state = pack?.state
  $('#env').innerHTML = `<div class="stack"><div class="resource-grid">
    <article class="env-facts">
      <div class="panel-title"><h2 data-icon>${icon('layers')}${moss ? 'MOSS ' : ''}私有环境 Dataset</h2>${pack ? tag(state) : ''}</div>
      <p class="muted">${esc(envError || pack?.detail || '正在读取云端环境…')}</p>
      <dl>${pairs({ ...facts, 构建资源: 'Kaggle CPU' })}</dl>
      <div class="actions section-gap">${pack && ['ABSENT', 'ERROR', 'CANCEL_ACKNOWLEDGED'].includes(state) ? btn('build', '用 CPU 构建', 'layers', 'primary') : ''}
      ${pack && state !== 'ABSENT' ? outLink(pack.url, '构建记录') : ''}
      ${pack?.ready && pack.dataset_url ? outLink(pack.dataset_url, '查看 Dataset') : ''}</div>
    </article>
    <article class="env-facts">
      <h2 data-icon>${icon('chip')}GPU 周配额</h2>
      ${q ? `<dl>${pairs({ 当前账号: q.username, 可用时长: duration(Math.max(0, q.total - q.used - q.reserved)), 已用时长: duration(q.used), 运行预留: duration(q.reserved), 总额度: duration(q.total), 下次重置: dateText(q.refresh) })}</dl>` : '<p class="muted section-gap">等待配额信息，请检查账号连接。</p>'}
    </article></div>
    <article class="block"><h2>会话与资源</h2>
      <p class="muted">配置、扫描与浏览均在本地执行。训练任务使用独立的私密 Notebook，开始训练前会检查本周剩余配额。任务结束后，云端释放 GPU。要提前终止，请从任务记录进入对应 Kaggle Notebook。</p>
      <p class="muted">首次训练默认在线安装。Anima 和 SDXL 共用 Kohya 环境包，MOSS-Image 使用独立环境包。在「训练配置」切换引擎后，可在这里构建相应的私有环境 Dataset。模型、分词器和训练数据需另行准备。</p>
      <div class="actions">${outLink('https://www.kaggle.com/code', 'Kaggle Code')}
      <a class="button" target="_blank" rel="noopener" href="https://github.com/${project}">上游项目 ${icon('external')}</a></div>
    </article></div>`
  if ($('#build'))
    $('#build').onclick = () =>
      confirmAction(
        moss ? '构建 MOSS 私有环境包' : '构建私有环境包',
        `<p>使用 Kaggle CPU 会话下载并检查训练依赖，创建私有环境 Dataset <strong>${esc(pack.dataset)}</strong>。不会申请 GPU 或上传本地训练素材。</p>`,
        '开始构建',
        async () => {
          await refreshEnvironment(true)
          dialog.close()
        },
      )
}
function renderRecent() {
  const job = historyItems[0]
  $('#latest').innerHTML = job
    ? `<strong>${esc(job.name)}</strong><div class="row">${tag(job.state)}<button class="bare link" id="latest-log">查看日志</button>${job.rejected ? '' : '<button class="bare link" id="latest-metrics">训练曲线</button>'}</div>`
    : esc(jobError || '暂无记录')
  if (job) $('#latest-log').onclick = () => viewLog(job)
  if ($('#latest-metrics')) $('#latest-metrics').onclick = () => showMetrics(job)
}
const jobVersion = (job) => job.provider === 'modal' ? 'Modal' : job.engine === 'check' ? '最新版本' : 'v' + esc(job.version)
function jobDuration(job) {
  if (job.max_train_steps) return esc(job.max_train_steps) + ' 步'
  if (job.engine !== 'moss') return esc(job.cfg.max_train_epochs ?? job.cfg.epochs) + ' 轮'
  const steps = job.cfg.advanced?.max_train_steps ?? schemas.moss.flatMap(g => g.fields).find(f => f.key === 'max_train_steps').defaultValue
  return esc(steps) + ' 步'
}
function confirmDeleteJob(job) {
  const local = job.rejected
  modal(
    local ? '删除本地任务记录？' : '删除训练任务？',
    `<div class="block"><div class="task-name"><strong>${esc(job.name)}</strong><p class="muted">${esc(job.ref)}</p></div>
      ${local ? '<p>该任务提交被拒，只会移除本机的任务记录。</p>' : job.provider === 'modal' ?
        '<p>将永久删除此任务在 lora-outputs 中的输出、日志、lora-checkpoints 中的检查点目录和本地任务记录。模型卷和已下载文件会保留。请先下载需要的结果。</p>' :
        `<p>将删除整个 Kaggle Notebook，包括所有版本和云端 Output，并移除本地任务记录。此操作无法撤销，请先下载需要的文件。</p>
        <p class="muted">已下载的文件和独立的 Dataset（含中途权重）都会保留。</p>`}
    </div>`,
    cancel + btn('confirm-delete-job', '确认删除', 'trash'),
  )
  const confirm = $('#confirm-delete-job')
  action('#confirm-delete-job', async () => {
    deletingJobs.add(job.ref)
    renderJobs()
    try {
      await api('jobs/delete', { ref: job.ref, confirm: true })
      if (loadingHistory) removedDuringRefresh.add(job.ref)
      historyItems = historyItems.filter(item => item.ref !== job.ref)
      if (confirm.isConnected) dialog.close()
      toast(local ? '已移除本地任务记录' : job.provider === 'modal' ? '已删除任务及云端输出、检查点' : '已删除 Notebook 和任务记录')
      renderRecent()
      if (isMetricsPage()) syncMetricJobs()
    } catch (err) {
      if (confirm.isConnected) throw err
      toast(err.message)
    } finally {
      deletingJobs.delete(job.ref)
      if (page === 'jobs') renderJobs()
    }
  }, '正在删除…')
}
function confirmCancelJob(job) {
  confirmAction('停止 Modal 训练？',
    `<div class="block"><strong class="task-name">${esc(job.name)}</strong>
      <p>将取消此次调用并释放 GPU。已持久保存的权重和检查点会保留，尚未保存的进度会丢失。</p></div>`,
    '确认停止', async () => {
      await api('jobs/cancel', { ref: job.ref, confirm: true })
      dialog.close()
      toast('已申请停止，请刷新任务确认最终状态。')
      await refreshJobs({force: true})
    })
}
function jobHardware(job) {
  if (job.provider !== 'modal') return 'Kaggle · T4 × ' + esc(job.cfg.num_gpus || 1)
  return esc(job.cfg.modal.gpu) + ' × 1 · BF16' +
    (Number.isFinite(job.estimated_cost) ? ' · 按时限预计 ' + money(job.estimated_cost) : '')
}
function renderJobs() {
  $('#header-tools').innerHTML = btn('refresh-jobs', '刷新任务', 'refresh')
  $('#refresh-jobs').disabled = loadingHistory
  $('#refresh-jobs').onclick = () => refreshJobs({ sync: true, force: true })
  $('#jobs').innerHTML = `<div class="stack">
    ${syncWarning ? `<p class="notice">${esc(syncWarning)}</p>` : ''}
    ${jobError ? `<p class="notice">${esc(jobError)}</p>` : ''}
    ${
      historyItems
        .map(
          (job, i) => `<article>
      <div class="panel-title">
        <h2 class="task-name">${esc(job.name)}${job.created ? ` <time class="soft" datetime="${esc(job.created)}">${dateText(job.created)}</time>` : ''}</h2>
        ${tag(job.state)}
      </div>
      <p class="muted task-name">${esc(job.ref)} · ${jobVersion(job)}</p>
      ${job.cfg ? `<p class="desc">${esc(job.engine.toUpperCase())} · ${jobHardware(job)} · ${job.cfg.data_zip || job.archive ? 'ZIP 数据集' : esc(job.count) + ' 张图片'} · ${jobDuration(job)} · 上限 ${Math.floor(job.timeout_seconds / 60)} 分钟</p>` : ''}
      ${job.detail ? `<p class="notice section-gap">${esc(job.detail)}</p>` : ''}
      <div class="section-gap actions">${btn('log' + i, '查看日志', 'code')}
        ${job.rejected ? '' : btn('metrics' + i, '训练曲线', 'chart')}
        ${(job.checkpoint_ref || job.engine === 'check') && !job.rejected ? btn('checkpoints' + i, '中途权重', 'download') : ''}
        ${job.engine !== 'check' && ['RUNNING', 'CANCEL_REQUESTED', 'COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED'].includes(job.state) && !job.rejected ? btn('download' + i, job.provider === 'modal' ? '输出和检查点' : '查看 Output', 'download') : ''}
        ${job.cfg ? btn('clone' + i, '复用配置', 'sliders') : ''}
        ${job.rejected ? '' : outLink(job.url, job.provider === 'modal' ? '在 Modal 打开' : ongoing(job.state) ? '前往 Kaggle 管理' : '打开 Notebook')}
        ${job.provider === 'modal' && job.call_id && ['QUEUED', 'RUNNING'].includes(job.state) ? btn('stop' + i, '停止训练', 'close', 'danger') : ''}
        ${job.engine === 'check' ? '' : btn('delete-job-' + i, job.rejected ? '删除记录' : '删除任务', 'trash', 'danger')}
      </div>
    </article>`,
        )
        .join('') || `<article class="empty">${loadingHistory || jobError === undefined ? '正在读取任务…' : '暂无任务记录'}</article>`
    }
  </div>`
  historyItems.forEach((job, i) => {
    $('#log' + i).onclick = () => viewLog(job)
    if ($('#metrics' + i)) $('#metrics' + i).onclick = () => showMetrics(job)
    if ($('#checkpoints' + i)) $('#checkpoints' + i).onclick = () =>
      job.engine === 'check' ? pickCheckpointRun(job) : viewCheckpoints(job)
    if ($('#download' + i)) $('#download' + i).onclick = () => viewOutputs(job)
    if ($('#stop' + i)) $('#stop' + i).onclick = () => confirmCancelJob(job)
    const remove = $('#delete-job-' + i)
    if (remove) {
      remove.disabled = deletingJobs.has(job.ref) || (!job.rejected && !['COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED'].includes(job.state))
      if (remove.disabled) remove.title = deletingJobs.has(job.ref) ? '正在删除…' : '请先确认任务已结束，再刷新任务记录。'
      remove.onclick = () => confirmDeleteJob(job)
    }
    if (job.cfg)
      $('#clone' + i).onclick = () => {
        if (job.provider === 'modal') {
          applyConfig({...job.cfg, data_ref: '', data_zip: false, data_groups: [], train_data_dir: '.'})
          toast('已复用训练配置，请重新选择本机训练集。')
        } else applyConfig({num_gpus: 1, ...job.cfg}, job.count)
        cacheDraft()
        location.hash = 'train'
        recount()
      }
  })
}
function pickCheckpointRun(job) {
  modal('选择原始 Notebook 的训练记录',
    '<div class="block"><p>每次手动训练都会生成独立的私有 Dataset。请核对训练日志中的 Dataset 链接，再选择对应记录。</p><div class="choices" id="checkpoint-runs"></div></div>',
    btn('refresh-runs', '刷新', 'refresh') + btn('run-log', '查看日志', 'code'), true)
  const list = $('#checkpoint-runs')
  $('#run-log').onclick = () => viewLog(job)
  action('#refresh-runs', async () => {
    const runs = (await api('sources')).filter((item) =>
      item.private && item.ref.startsWith(job.ref + '-ckpt-') && /-ckpt-[a-f0-9]{16}$/.test(item.ref))
    if (!runs.length) {
      list.textContent = '暂无已同步的记录，请在首次保存完成后刷新。'
      return
    }
    drawSources(list, runs, (ref) => viewCheckpoints({ ...job, checkpoint_ref: ref }), 'model')
  })
  $('#refresh-runs').click()
}
function viewCheckpoints(job) {
  const manual = job.engine === 'check'
  const dataset = manual ? job.checkpoint_ref : undefined
  modal(
    '中途权重',
    `<div class="block">
      <div class="row"><strong class="task-name">${esc(job.name)}${manual ? '' : ' · ' + jobVersion(job)}</strong>
        <span id="checkpoint-state">${manual ? '' : tag(job.state)}</span></div>
      <p class="muted task-name">私有 Dataset · ${esc(job.checkpoint_ref)}</p>
      <p class="notice" id="checkpoint-status" aria-live="polite">正在读取已同步的权重…</p>
      <div class="choices" id="checkpoint-list"></div>
      <p class="muted" id="checkpoint-help"></p>
    </div>`,
    btn('refresh-checkpoints', '刷新清单', 'refresh') + btn('checkpoint-log', '查看日志', 'code'),
    true,
  )
  const list = $('#checkpoint-list'), refresh = $('#refresh-checkpoints'), status = $('#checkpoint-status')
  const active = () => dialog.open && list.isConnected
  let timer, state = job.state
  $('#checkpoint-log').onclick = () => viewLog(job)
  function schedule() {
    if (active() && ongoing(state)) timer = setTimeout(() => { if (active()) refresh.click() }, 30000)
  }
  async function download(version) {
    clearTimeout(timer)
    refresh.disabled = true
    list.inert = true
    try {
      const r = await api('checkpoints/download', { ref: job.ref, version, dataset })
      if (!active()) return toast('校验通过，已下载到 ' + r.path)
      modal(
        '权重已下载并通过校验',
        `<div class="block"><strong class="task-name">${esc(job.name)} · Dataset v${esc(version)}</strong>
          <p class="task-name">${esc(r.path)}</p>
          <p class="muted task-name">SHA-256 · ${esc(r.sha256)}</p>
          ${manual ? '<p class="notice">请核对本次训练日志中的 Dataset 与所选记录一致，再决定是否停训。</p>' : ongoing(state) ? '<p class="notice">如需提前停止，请前往 Kaggle 手动取消对应的训练版本，并确认任务已停止。</p>' : ''}
        </div>`,
        btn('back-checkpoints', '返回权重清单') + outLink(job.url, ongoing(state) ? '前往 Kaggle 管理' : '打开 Notebook'),
      )
      $('#back-checkpoints').onclick = () => viewCheckpoints(job)
    } catch (err) {
      const message = '下载或校验未成功，请查看日志并重试。' + err.message
      if (active()) status.textContent = message
      else toast(message)
    } finally {
      list.inert = false
      refresh.disabled = false
      schedule()
    }
  }
  action('#refresh-checkpoints', async () => {
    clearTimeout(timer)
    list.inert = true
    try {
      const result = await api('checkpoints?ref=' + encodeURIComponent(job.ref) +
        (manual ? '&dataset=' + encodeURIComponent(dataset) : ''))
      if (!active()) return
      if (!manual) {
        state = result.state
        $('#checkpoint-state').innerHTML = tag(state)
      }
      $('#checkpoint-help').textContent = ongoing(state)
        ? '每 30 秒自动刷新。请等所需权重下载并通过校验后，再前往 Kaggle 手动取消训练。'
        : '下载后会自动校验 SHA-256。'
      const files = result.files
      status.textContent = [result.detail, files.length ? '可下载 ' + files.length + ' 个版本。'
        : '暂无可下载的权重，请查看任务日志中的保存和同步进度。'].filter(Boolean).join(' ')
      list.innerHTML = files.map((file, i) => `<div class="line row">
        <div><strong>${esc(file.name)}</strong><p>Dataset v${esc(file.version)} · ${bytes(file.bytes)}</p></div>
        ${btn('save-checkpoint' + i, '下载并校验', 'download')}
      </div>`).join('')
      files.forEach((file, i) => action('#save-checkpoint' + i, () => download(file.version), '下载中…'))
    } catch (err) {
      if (active()) status.textContent = '读取失败，请刷新清单或查看任务日志。' + err.message
    } finally {
      list.inert = false
      schedule()
    }
  }, '读取中…')
  refresh.click()
}
function isModalCheckpoint(job, path) {
  // MOSS also writes optimizer and resume tensors beside each checkpoint's export/.
  if (job.engine === 'moss') return /(?:^|\/)export\/[^/]+\.safetensors$/.test(path)
  const folder = path.split('/').at(-2)
  if (folder !== job.name && folder?.endsWith('-state')) return false
  return /\.(safetensors|pt|ckpt)$/.test(path)
}
function outputChoices(job, files, previous) {
  const onModal = job.provider === 'modal'
  const checkpoints = [], others = []
  files.forEach((name, i) => {
    const checkpoint = onModal && isModalCheckpoint(job, name)
    const checked = previous.get(name) ?? (onModal ? checkpoint : !previous.size)
    const group = checkpoint ? checkpoints : others
    group.push(`<label class="check"><input type="checkbox" value="${i}" ${checked ? 'checked' : ''}>${esc(name)}</label>`)
  })
  const choices = (rows) => `<div class="choices">${rows.join('')}</div>`
  if (!onModal) return choices(others)
  return `<h3>检查点与最终权重 <span class="muted">(${checkpoints.length})</span></h3>
    ${checkpoints.length ? choices(checkpoints) : '<p class="muted">暂无已保存的权重。</p>'}
    ${others.length ? `<h3>其他文件 <span class="muted">(${others.length})</span></h3>${choices(others)}` : ''}`
}
function viewOutputs(job) {
  const onModal = job.provider === 'modal'
  modal(
    onModal ? '任务输出和检查点' : '任务 Output',
    `<div class="block"><div class="row"><strong class="task-name">${esc(job.name)} · ${jobVersion(job)}</strong>
      <span id="output-state">${tag(job.state)}</span></div>
      <div id="output-list" class="block">正在读取任务文件…</div></div>`,
    btn('refresh-output', '刷新清单', 'refresh') + btn('save-output', '下载选中项', 'download', 'primary'),
    true,
  )
  const list = $('#output-list'), refresh = $('#refresh-output'), save = $('#save-output')
  let timer, files = []
  const selected = () => $$('.choices input:checked', list).map((box) => files[box.value])
  const active = () => dialog.open && list.isConnected
  save.disabled = true
  async function load() {
    clearTimeout(timer)
    save.disabled = true
    list.inert = true
    let result
    try {
      result = await api('outputs?ref=' + encodeURIComponent(job.ref))
    } catch (err) {
      if (!active()) return
      if (!files.length) list.textContent = '读取失败，请刷新清单重试。'
      else save.disabled = !selected().length
      if (err.message.startsWith('The requested URL was not found'))
        throw Error('当前工作台尚未加载 Output 接口，请重启本机 WebUI 后刷新页面。')
      throw err
    } finally {
      list.inert = false
    }
    if (!active()) return
    $('#output-state').innerHTML = tag(result.state)
    const running = ongoing(result.state)
    const previous = new Map($$('.choices input', list).map(box => [files[box.value], box.checked]))
    files = result.files
    if (!files.length && !result.has_log) {
      list.innerHTML = `<p class="notice">${running
        ? onModal ? '暂无已保存的文件。此窗口每 30 秒自动刷新。' : 'Kaggle 暂未提供可下载的文件。已保存的权重可能要等任务结束后才可见。此窗口每 30 秒自动刷新。'
        : '该版本暂无可下载的权重、配置、样图或日志。'}</p>`
      if (running) timer = setTimeout(() => { if (active()) refresh.click() }, 30000)
      return
    }
    list.innerHTML = `${running ? '<p class="notice">仅列出当前可用文件，任务结束后请刷新查看最终结果。</p>' : ''}
      ${files.length ? `<div class="row"><label class="check"><input id="output-all" type="checkbox">全选</label>
        <span class="muted" id="output-count"></span></div>
        ${outputChoices(job, files, previous)}` : '<p>当前只有运行日志。</p>'}
      <p class="muted">保存到项目 output/ 下的新目录。${onModal ? '默认只勾选 LoRA 权重，训练状态、日志和配置可按需选择。' : 'Kaggle 提供的 Notebook 日志会一并保存。'}</p>`
    save.textContent = files.length ? '下载选中项' : '下载日志'
    save.disabled = false
    if (!files.length) return
    const all = $('#output-all')
    function update() {
      const n = selected().length
      all.checked = n === files.length
      all.indeterminate = n > 0 && !all.checked
      $('#output-count').textContent = `已选 ${n} / ${files.length} 个文件`
      save.disabled = n === 0
    }
    all.onchange = () => $$('.choices input', list).forEach((box) => (box.checked = all.checked))
    list.onchange = update
    update()
  }
  action('#refresh-output', load, '读取中…')
  action('#save-output', async () => {
    refresh.disabled = true
    list.inert = true
    try {
      const r = await api('download', { ref: job.ref, files: selected() })
      if (!active()) return toast('已下载到 ' + r.path)
      modal('已下载到本机',
        `<div class="block"><p class="task-name">${esc(r.path)}</p><pre class="log" tabindex="0" aria-label="下载的文件">${esc(r.files.join('\n'))}</pre></div>`)
    } finally {
      list.inert = false
      refresh.disabled = false
    }
  }, '下载中…')
  refresh.click()
}
async function refreshJobs({ sync = false, force = false } = {}) {
  if (loadingHistory) return
  loadingHistory = true
  const previous = new Set(historyItems)
  if (page === 'jobs') $('#refresh-jobs').disabled = true
  try {
    let jobs
    if (sync && !force && !historyItems.length) {
      // Show cached runs while Kaggle is connecting, even on a slow network.
      jobs = await api('jobs', undefined, AbortSignal.timeout(10000))
      if (jobs.length && !historyItems.length) {
        historyItems = jobs
        jobs.forEach(job => previous.add(job))
        renderRecent()
        if (page === 'jobs') renderJobs()
        if (isMetricsPage()) syncMetricJobs()
      }
    }
    if (sync) {
      try {
        const result = await api('jobs?sync=1', undefined, AbortSignal.timeout(60000))
        jobs = result.jobs
        syncWarning = result.warning
      } catch (e) {
        syncWarning = '云端同步失败，显示本地任务记录。' + e.message
      }
    }
    jobs ??= await api('jobs', undefined, AbortSignal.timeout(10000))
    const updates = await Promise.allSettled(
      jobs.map((j) =>
        (force && !syncWarning || j.state === 'UNKNOWN' || ongoing(j.state)) && !j.rejected
          ? api('status?ref=' + encodeURIComponent(j.ref), undefined, AbortSignal.timeout(30000))
          : j,
      ),
    )
    // Submissions and deletions may have completed after the server took its snapshot.
    const submitted = historyItems.filter(j => !previous.has(j))
    const refreshed = updates.map((result, i) =>
      result.status === 'fulfilled' ? result.value : { ...jobs[i], detail: result.reason.message },
    )
    historyItems = submitted.concat(refreshed.filter(j => !removedDuringRefresh.has(j.ref) && !submitted.some(item => item.ref === j.ref)))
    jobError = null
  } catch (e) {
    jobError = e.message
  } finally {
    loadingHistory = false
    removedDuringRefresh.clear()
    renderRecent()
    if (page === 'jobs') renderJobs()
    if (isMetricsPage()) syncMetricJobs()
  }
}
function viewLog(job) {
  modal(
    '任务日志',
    `<div class="block"><div class="muted task-name">${esc(job.ref)} · ${jobVersion(job)}</div>
    <pre class="log" tabindex="0" aria-label="运行日志" id="log-view">正在读取日志…</pre></div>`,
    btn('update-log', '刷新日志', 'refresh') + outLink(job.url),
    true,
  )
  const box = $('#log-view')
  async function fetchLog() {
    clearTimeout(logTimer)
    try {
      const result = await api('logs?ref=' + encodeURIComponent(job.ref))
      const end = box.scrollHeight - box.scrollTop - box.clientHeight < 45
      box.textContent = result.text || '暂无输出'
      if (end) box.scrollTop = box.scrollHeight
    } catch (e) {
      box.textContent = e.message
    }
    if (dialog.open && box.isConnected && ongoing(historyItems.find((j) => j.ref === job.ref)?.state))
      logTimer = setTimeout(fetchLog, 6000)
  }
  action('#update-log', fetchLog)
  fetchLog()
}
dialog.addEventListener('close', () => clearTimeout(logTimer))
setInterval(() => {
  if (document.hidden || !cfg) return
  if (ongoing(runtime.pack?.state)) refreshEnvironment()
  if (historyItems.some((j) => ongoing(j.state))) {
    refreshJobs()
    refreshQuota()
  }
}, 30000)
