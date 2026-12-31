'use strict'

let metricsRef, metricsSession

function showMetrics(job) {
  metricsRef = job.ref
  location.hash = 'tensorboard'
}

function stopMetrics() {
  clearTimeout(metricsSession?.timer)
  metricsSession = null
}

function renderMetrics() {
  $('#header-tools').innerHTML = '<span class="muted" id="metrics-time"></span>' +
    btn('metrics-log', '查看日志', 'code') + btn('metrics-refresh', '刷新曲线', 'refresh')
  $('#metrics-job').onchange = (e) => {
    metricsRef = e.target.value
    syncMetricJobs()
  }
  syncMetricJobs()
}

// Background job status refreshes must not reset the active chart or its cursor.
function syncMetricJobs() {
  const jobs = historyItems.filter(j => !j.rejected)
  const job = jobs.find(j => j.ref === metricsRef) || jobs.find(j => j.state === 'RUNNING') || jobs[0]
  const picker = $('#metrics-job')
  picker.disabled = !job
  const options = jobs.map(j => {
    const label = [dateText(j.created), j.name, states[j.state] || j.state].filter(Boolean).join(' · ')
    return `<option value="${esc(j.ref)}">${esc(label)}</option>`
  }).join('')
  if (picker.innerHTML !== options) picker.innerHTML = options
  if (job) picker.value = job.ref
  if (job && metricsSession?.ref === job.ref) return
  stopMetrics()
  $('#metrics-plots').replaceChildren()
  $('#metrics-plots').classList.remove('metrics-single')
  $('#metrics-step').textContent = ''
  $('#metrics-time').textContent = ''
  $('#metrics-error').hidden = true
  $('#metrics-filter').hidden = true
  $('#metrics-filter').replaceChildren()
  $('#metrics-state').innerHTML = job ? tag(job.state) : ''
  $('#metrics-log').disabled = !job
  const refresh = $('#metrics-refresh')
  refresh.disabled = false
  if (!job) {
    $('#metrics-info').textContent = jobError || (loadingHistory || jobError === undefined ? '正在读取任务…' : '暂无训练任务')
    refresh.onclick = () => refreshJobs({ sync: true, force: true })
    return
  }
  metricsRef = job.ref
  $('#metrics-log').onclick = () => viewLog(job)
  monitorMetrics(job)
}

const metricAxis = name => name.endsWith('/epoch_average') ? 'Epoch' : 'Step'

const mossMetrics = new Map([
  ['loss', [0, '损失']],
  ['lr', [0, '学习率']],
  ['grad_norm', [0, '梯度范数']],
  ['loss_scale', [1, '损失缩放系数']],
  ['skipped_steps', [1, '累计跳步数']],
  ['nonfinite_steps', [1, '累计非有限值步数']],
  ['step_time', [2, '每步耗时（秒）']],
  ['samples_per_s', [2, '样本数 / 秒']],
  ['tokens_per_s', [2, 'Token 数 / 秒']],
  ['vram_peak_alloc', [3, '已分配显存峰值（GiB）']],
  ['vram_peak_reserved', [3, '预留显存峰值（GiB）']],
  ['vram_step_after', [3, '步末已分配显存（GiB）']],
])

const gpuFields = [
  ['memory_used', '显存占用', 'MiB'],
  ['utilization', '使用率', '%'],
  ['power', '功耗', 'W'],
  ['temperature', '温度', '°C'],
  ['clock', 'SM 频率', 'MHz'],
  ['memory_utilization', '显存读写活跃率', '%'],
]
function elapsed(seconds) {
  const parts = [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60]
  return parts.map(n => String(n).padStart(2, '0')).join(':')
}

function updateGpuCharts(series, grid, cards, native, width) {
  const devices = [...new Set(Object.keys(series).map(key => key.split('/')[0]))].sort()
  const visible = new Set()
  let latest = 0
  for (const [field, label, unit] of gpuFields) {
    for (const device of devices) {
      const key = device + '/' + field
      const points = series[key]
      if (!points?.length) continue
      latest = Math.max(latest, points.at(-1)[0])
      const total = series[device + '/memory_total']?.at(-1)?.[1]
      const capacity = field === 'memory_used' && total ? ' · 共 ' + total + ' MiB' : ''
      const title = device === 'host' ? '容器内存占用' : `GPU ${device} · ${label}`
      if (!cards.has(key)) {
        const card = metricChart(title, device === 'host' ? 1 : Number(device) % 2, unit)
        cards.set(key, card)
      }
      const card = cards.get(key)
      const before = grid.children[visible.size]
      if (before !== card) grid.insertBefore(card, before || null)
      visible.add(key)
      card.style.setProperty('--gpu-column', devices.length === 2 && !devices.includes('host') ? devices.indexOf(device) + 1 : 'auto')
      const source = native?.[key] ? ` · Modal ${width} 分钟均值` : ''
      card.draw(points, unit === '%' ? 100 : field === 'memory_used' ? total : null, capacity + source)
    }
  }
  for (const [key, card] of cards) {
    if (!visible.has(key)) {
      card.remove()
      cards.delete(key)
    }
  }
  $('#metrics-step').textContent = cards.size ? '已采样至 ' + elapsed(latest) + (native ? '' : ' · 每 5 秒采样') : ''
}

function monitorMetrics(job) {
  const gpu = page === 'performance'
  const interval = gpu ? 5 : 6
  const plots = $('#metrics-plots'), filter = $('#metrics-filter'), refresh = $('#metrics-refresh')
  const info = $('#metrics-info'), warning = $('#metrics-error'), stamp = $('#metrics-time')
  const session = { ref: job.ref }
  metricsSession = session
  const active = () => metricsSession === session
  const running = () => ongoing(state) || state === 'UNKNOWN'
  let state = job.state, available = []
  const cards = new Map()
  const moss = job.engine === 'moss'
  const order = moss ? [...mossMetrics.keys()] : ['loss/current', 'loss/average', 'loss/epoch_average', 'lr/unet']
  const metricGroup = name => moss ? (mossMetrics.get(name)?.[0] ?? 0)
    : /loss/i.test(name) ? 0 : /^(lr|learning_rate)/i.test(name) ? 1 : 2
  const label = name => moss && mossMetrics.has(name) ? mossMetrics.get(name)[1] + ' · ' + name : name
  const priority = name => order.includes(name) ? order.indexOf(name) : order.length
  const titles = moss ? ['训练指标', '数值稳定性', '训练速度', 'PyTorch 显存'] : ['Loss', 'Learning rate', '其他指标']
  const groups = (gpu ? [] : titles).map((title) => {
    const group = document.createElement('section')
    group.hidden = true
    group.innerHTML = `<h2>${title}</h2><div class="metric-grid"></div>`
    group.setAttribute('aria-label', title)
    plots.append(group)
    return group
  })
  function selectMetric() {
    for (const [name, card] of cards) card.hidden = !!filter.value && filter.value !== name
    for (const group of groups) group.hidden = !group.querySelector('figure:not([hidden])')
    plots.classList.toggle('metrics-single', !!filter.value)
  }
  filter.onchange = selectMetric
  const grid = gpu ? document.createElement('div') : null
  if (gpu) {
    grid.className = 'metric-grid gpu-grid'
    plots.append(grid)
  }
  info.textContent = gpu ? '正在读取 GPU 采样…' : '正在读取训练指标…'

  function update(series, result) {
    if (gpu) {
      const native = result.native
      if (job.provider === 'modal' && native && Object.keys(native).length) {
        if (filter.hidden) {
          filter.replaceChildren(new Option('优先显示 Modal 原生指标', 'native'), new Option('容器采样 · 每 5 秒', 'samples'))
          filter.hidden = false
        }
        filter.onchange = () => update(series, result)
        if (filter.value === 'native') {
          updateGpuCharts({ ...series, ...native }, grid, cards, native, result.bucket_minutes)
          info.textContent = '原生均值从任务提交起计时，首尾不足整段时可能偏低。其余指标从容器开始采样时计时。查看短时峰值可切换到每 5 秒采样。'
          return
        }
      } else {
        filter.hidden = true
      }
      updateGpuCharts(series, grid, cards)
      info.textContent = cards.size ? '' : running()
        ? '等待 GPU 采样。只有更新后新提交的训练任务会记录性能数据。'
        : '此任务没有 GPU 采样记录。更新后新提交的训练任务会自动采样，旧任务无法补录。'
      return
    }
    const entries = Object.entries(series || {})
      .map(([name, points]) => [name, points.filter(([s, v]) => Number.isFinite(s) && Number.isFinite(v))])
      .filter(([, points]) => points.length)
      .sort(([a], [b]) => metricGroup(a) - metricGroup(b) || priority(a) - priority(b) || a.localeCompare(b))
    const names = entries.map(([name]) => name)
    const changed = names.length !== available.length || names.some((n, i) => n !== available[i])
    if (changed) {
      for (const [name, card] of cards) {
        if (!names.includes(name)) {
          card.remove()
          cards.delete(name)
        }
      }
      const selected = filter.value
      filter.replaceChildren(new Option(`全部指标（${names.length}）`, ''), ...names.map(n => new Option(label(n), n)))
      if (names.includes(selected)) filter.value = selected
      available = names
    }
    let latest = null
    for (const [name, points] of entries) {
      points.sort((a, b) => a[0] - b[0])
      if (metricAxis(name) === 'Step') latest = Math.max(latest ?? 0, points.at(-1)[0])
      if (!cards.has(name)) {
        const group = metricGroup(name)
        const card = metricChart(label(name), group)
        const next = names.slice(names.indexOf(name) + 1).find(n => metricGroup(n) === group && cards.has(n))
        $('.metric-grid', groups[group]).insertBefore(card, cards.get(next) || null)
        cards.set(name, card)
      }
      cards.get(name).draw(points)
    }
    if (changed) selectMetric()
    filter.hidden = !entries.length
    $('#metrics-step').textContent = latest === null ? '' : 'Step ' + latest
    if (entries.length) {
      info.textContent = ''
    } else if (moss) {
      info.textContent = running()
        ? '正在等待 MOSS 第一步训练指标。缓存文本和潜变量期间可在性能监控查看 GPU 数据。'
        : '未收到 MOSS 训练指标。请查看任务日志和 Output 中的 metrics.jsonl。'
    } else if (job.cfg?.advanced?.log_with === 'wandb') {
      info.textContent = '此任务只记录 W&B 日志。下次训练请启用 TensorBoard 日志以查看曲线。'
    } else if (running()) {
      info.textContent = '等待训练器输出首个 TensorBoard 标量。排队、环境准备和缓存阶段暂时没有曲线。'
    } else {
      info.textContent = '未收到 TensorBoard 标量。请查看任务日志，确认训练是否启动，以及任务是否启用了 TensorBoard 指标输出。'
    }
  }

  async function load() {
    if (!active() || refresh.disabled) return
    clearTimeout(session.timer)
    refresh.disabled = true
    try {
      const result = await api((gpu ? 'performance' : 'metrics') + '?ref=' + encodeURIComponent(job.ref))
      if (!active()) return
      state = result.state || state
      $('#metrics-state').innerHTML = tag(state)
      update(result.series, result)
      warning.hidden = !result.warning
      warning.textContent = result.warning || ''
      stamp.textContent = new Date().toLocaleTimeString('zh-CN') + ' 更新' + (running() ? ` · 每 ${interval} 秒刷新` : '')
    } catch (e) {
      if (!active()) return
      if (!cards.size) info.textContent = ''
      warning.textContent = '读取曲线失败，' + e.message + (running() ? `。${interval} 秒后自动重试。` : '')
      warning.hidden = false
    } finally {
      if (active()) {
        refresh.disabled = false
        if (running()) session.timer = setTimeout(load, interval * 1000)
      }
    }
  }
  refresh.onclick = load
  load()
}

// Keep each chart and keyboard cursor in place while the job emits new points.
function metricChart(name, group, unit = '') {
  const axis = unit ? '采样时间' : metricAxis(name)
  const formatX = unit ? elapsed : String
  const card = document.createElement('figure')
  card.className = ['metric-loss', 'metric-lr'][group] || 'metric-other'
  card.innerHTML = `<figcaption>${esc(name)}</figcaption>
    <div class="metric-reading"><strong></strong><span></span></div>
    <div class="metric-plane">
      <div class="metric-y" aria-hidden="true"></div>
      <div>
        <div class="metric-graph" role="slider" tabindex="0" aria-label="${esc(name)} 数据点" aria-valuemin="0">
          <svg aria-hidden="true" viewBox="0 0 1000 240" preserveAspectRatio="none"><polyline/></svg>
          <div class="metric-cursor"></div>
        </div>
        <div class="metric-x" aria-hidden="true"></div>
      </div>
    </div>
    <details><summary>查看数据</summary>
      <div class="metric-table"><table aria-label="${esc(name)} 数据">
        <thead><tr><th scope="col">${axis}</th><th scope="col">值${unit ? ' (' + unit + ')' : ''}</th></tr></thead><tbody></tbody>
      </table></div>
    </details>`
  const graph = $('.metric-graph', card), line = $('polyline', card), cursor = $('.metric-cursor', card)
  const details = $('details', card), table = $('tbody', card)
  const fmt = (v, digits = 6) => Number(v.toPrecision(digits)).toString()
  let data, first, last, low, high, index, tracking = false
  const x = (step) => last === first ? 0.5 : (step - first) / (last - first)
  const y = (value) => high === low ? 0.5 : (high - value) / (high - low)

  function read(i) {
    index = i
    const [step, value] = data[i]
    const reading = fmt(value) + (unit ? ' ' + unit : '')
    $('.metric-reading strong', card).textContent = reading
    $('.metric-reading span', card).textContent = (i === data.length - 1 ? '最新 · ' : '') + axis + ' ' + formatX(step)
    cursor.style.left = 100 * x(step) + '%'
    cursor.style.setProperty('--point', 100 * y(value) + '%')
    graph.setAttribute('aria-valuenow', i)
    graph.setAttribute('aria-valuetext', `${axis} ${formatX(step)}，值 ${reading}`)
  }

  function inspect(event) {
    const box = graph.getBoundingClientRect()
    const step = first + (last - first) * (event.clientX - box.left) / box.width
    let a = 0, b = data.length - 1
    while (a < b) {
      const mid = (a + b) >> 1
      if (data[mid][0] < step) a = mid + 1
      else b = mid
    }
    tracking = true
    read(a > 0 && step - data[a - 1][0] < data[a][0] - step ? a - 1 : a)
  }
  graph.onpointerdown = graph.onpointermove = inspect
  function follow() {
    tracking = false
    read(data.length - 1)
  }
  graph.onpointerleave = (e) => { if (e.pointerType === 'mouse') follow() }
  graph.onblur = follow
  graph.onkeydown = (e) => {
    const target = { ArrowLeft: index - 1, ArrowDown: index - 1, ArrowRight: index + 1,
      ArrowUp: index + 1, Home: 0, End: data.length - 1 }[e.key]
    if (typeof target !== 'number') return
    e.preventDefault()
    tracking = e.key !== 'End'
    read(Math.max(0, Math.min(target, data.length - 1)))
  }

  function showTable() {
    table.innerHTML = details.open
      ? data.map(([s, v]) => `<tr><td>${formatX(s)}</td><td>${v}</td></tr>`).join('')
      : ''
  }
  details.ontoggle = showTable
  card.draw = (points, ceiling, capacity = '') => {
    if (unit) $('figcaption', card).textContent = name + capacity
    data = points
    first = points[0][0]
    last = points.at(-1)[0]
    low = unit ? 0 : points[0][1]
    high = ceiling || points[0][1]
    for (const [, value] of points) {
      low = Math.min(low, value)
      high = Math.max(high, value)
    }
    line.setAttribute('points', points.map(([s, v]) => `${(1000 * x(s)).toFixed(2)},${(240 * y(v)).toFixed(2)}`).join(' '))
    const labels = (selector, values) => {
      const row = $(selector, card)
      row.classList.toggle('metric-flat', values.length === 1)
      row.innerHTML = values.map(v => `<span>${v}</span>`).join('')
    }
    labels('.metric-y', high === low ? [fmt(high, 4)] :
      Array.from({length: 5}, (_, i) => fmt(high - (high - low) * i / 4, unit ? 5 : 4)))
    const ticks = unit ? 3 : 5
    const times = first === last ? [first] : last - first < 4 ? [first, last] :
      Array.from({length: ticks}, (_, i) => Math.round(first + (last - first) * i / (ticks - 1)))
    labels('.metric-x', times.map(formatX))
    graph.setAttribute('aria-valuemax', data.length - 1)
    read(tracking ? Math.min(index, data.length - 1) : data.length - 1)
    if (details.open) showTable()
  }
  return card
}
