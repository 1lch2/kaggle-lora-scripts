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
const tag = (state) =>
  `<span class="tag ${state === 'COMPLETE' ? 'ok' : ongoing(state) ? 'wait' : ['ERROR', 'CONFLICT'].includes(state) ? 'bad' : ''}">${esc(states[state] || state)}</span>`
let historyItems = [],
  jobError,
  envError,
  loadingHistory = false,
  loadingEnv = false,
  logTimer
async function refreshEnvironment() {
  if (loadingEnv) return
  loadingEnv = true
  try {
    pack = await api('environment')
    envError = null
  } catch (e) {
    envError = e.message
    pack = null
  } finally {
    loadingEnv = false
    summary()
    if (page === 'env') renderEnv()
  }
}
function renderEnv() {
  $('#header-tools').innerHTML = btn('refresh-env', '刷新状态', 'refresh')
  action('#refresh-env', () => Promise.all([refreshEnvironment(), refreshQuota()]))
  const q = quota
  const duration = (s) =>
    `${Math.floor(s / 3600)} 小时 ${Math.floor((s % 3600) / 60)} 分 ${Math.floor(s % 60)} 秒`
  const state = pack?.state
  $('#env').innerHTML = `<div class="stack"><div class="resource-grid">
    <article class="env-facts">
      <div class="panel-title"><h2 data-icon>${icon('layers')}私有环境 Dataset</h2>${pack ? tag(state) : ''}</div>
      <p class="muted">${esc(envError || pack?.detail || '正在读取云端环境…')}</p>
      <dl>${pairs({ 训练后端: 'Kohya / sd-scripts', 运行时: 'Python 3.10 · CUDA 12.8', 依赖版本: 'PyTorch 2.7.0 · xFormers 0.0.30', 构建资源: 'Kaggle CPU' })}</dl>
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
      <p class="muted">首次训练默认在线安装。经常训练可先用 CPU 构建私有环境 Dataset，就绪后在训练配置中切换环境来源。模型、分词器和训练数据需另行准备。</p>
      <div class="actions">${outLink('https://www.kaggle.com/code', 'Kaggle Code')}
      <a class="button" target="_blank" rel="noopener" href="https://github.com/wochenlong/lora-scripts-next">上游项目 ${icon('external')}</a></div>
    </article></div>`
  if ($('#build'))
    $('#build').onclick = () =>
      confirmAction(
        '构建私有环境包',
        '<p>使用 Kaggle CPU 会话下载并检查训练依赖，创建私有环境 Dataset。不会申请 GPU 或上传本地训练素材。</p>',
        '开始构建',
        async () => {
          pack = await api('environment', { confirm: 'CPU' })
          dialog.close()
          renderEnv()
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
const jobVersion = (job) => job.engine === 'check' ? '最新版本' : 'v' + esc(job.version)
function renderJobs() {
  $('#header-tools').innerHTML = btn('refresh-jobs', '刷新任务', 'refresh')
  action('#refresh-jobs', () => refreshJobs(true))
  $('#jobs').innerHTML = `<div class="stack">
    ${jobError ? `<p class="notice">${esc(jobError)}</p>` : ''}
    ${
      historyItems
        .map(
          (job, i) => `<article>
      <div class="panel-title"><h2 class="task-name">${esc(job.name)}</h2>${tag(job.state)}</div>
      <p class="muted task-name">${esc(job.ref)} · ${jobVersion(job)}${job.created ? ' · ' + dateText(job.created) : ''}</p>
      ${job.cfg ? `<p class="desc">${esc(job.engine.toUpperCase())} · T4 × ${job.cfg.num_gpus || 1} · ${job.cfg.data_zip ? 'ZIP 数据集' : job.count + ' 张图片'} · ${job.cfg.epochs} 轮 · 上限 ${Math.floor(job.timeout_seconds / 60)} 分钟</p>` : ''}
      ${job.detail ? `<p class="notice section-gap">${esc(job.detail)}</p>` : ''}
      <div class="section-gap actions">${btn('log' + i, '查看日志', 'code')}
        ${job.rejected ? '' : btn('metrics' + i, '训练曲线', 'chart')}
        ${job.engine !== 'check' && ['COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED'].includes(job.state) && !job.rejected ? btn('download' + i, '下载结果', 'download') : ''}
        ${job.cfg ? btn('clone' + i, '复用配置', 'sliders') : ''}
        ${job.rejected ? '' : outLink(job.url, ongoing(job.state) ? '前往 Kaggle 管理' : '打开 Notebook')}
      </div>
    </article>`,
        )
        .join('') || '<article class="empty">暂无本地任务记录</article>'
    }
  </div>`
  historyItems.forEach((job, i) => {
    $('#log' + i).onclick = () => viewLog(job)
    if ($('#metrics' + i)) $('#metrics' + i).onclick = () => showMetrics(job)
    if ($('#download' + i))
      action(
        '#download' + i,
        async () => {
          const r = await api('download', { ref: job.ref })
          modal(
            '已下载到本机',
            `<div class="block"><p class="task-name">${esc(r.path)}</p><pre class="log" tabindex="0" aria-label="下载的文件">${esc(r.files.join('\n'))}</pre></div>`,
          )
        },
        '下载中…',
      )
    if (job.cfg)
      $('#clone' + i).onclick = () => {
        applyConfig({num_gpus: 1, ...job.cfg}, job.count)
        cacheDraft()
        location.hash = 'train'
        recount()
      }
  })
}
async function refreshJobs(force = false) {
  if (loadingHistory) return
  loadingHistory = true
  try {
    const jobs = await api('jobs')
    const updates = await Promise.allSettled(
      jobs.map((j) =>
        (force || j.state === 'UNKNOWN' || ongoing(j.state)) && !j.rejected
          ? api('status?ref=' + encodeURIComponent(j.ref))
          : j,
      ),
    )
    historyItems = updates.map((result, i) =>
      result.status === 'fulfilled' ? result.value : { ...jobs[i], detail: result.reason.message },
    )
    jobError = null
  } catch (e) {
    jobError = e.message
  } finally {
    loadingHistory = false
    renderRecent()
    if (page === 'jobs') renderJobs()
    if (page === 'tensorboard') syncMetricJobs()
  }
}
function viewLog(job) {
  modal(
    '任务日志',
    `<div class="block"><div class="muted task-name">${esc(job.ref)} · ${jobVersion(job)}</div>
    <pre class="log" tabindex="0" aria-label="Kaggle 日志" id="log-view">正在读取日志…</pre></div>`,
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
  if (ongoing(pack?.state)) refreshEnvironment()
  if (historyItems.some((j) => ongoing(j.state))) {
    refreshJobs()
    refreshQuota()
  }
}, 30000)
