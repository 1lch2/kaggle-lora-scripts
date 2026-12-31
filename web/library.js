'use strict'
const scans = {}
function remembered() {
  return JSON.parse(localStorage.getItem(draftKey + '.sources') || '{}')
}
function remember(ref, kind) {
  const saved = remembered()
  saved[ref] = Array.from(new Set([...(saved[ref] || []), kind]))
  localStorage.setItem(draftKey + '.sources', JSON.stringify(saved))
}
function sourceRows(items, kind) {
  const extras = remembered()
  const merged = items.filter(item => !/\/(?:lora-next-runtime|moss-runtime|moss-t4-kernels)-[a-f0-9]{12}$/.test(item.ref))
  merged.sort(
    (a, b) => Number(!!extras[b.ref]?.includes(kind)) - Number(!!extras[a.ref]?.includes(kind)),
  )
  // History ranks owned datasets, but only the live list determines membership.
  for (const [ref, kinds] of Object.entries(extras)) {
    if (ref.split('/')[0].toLowerCase() === account.toLowerCase()) continue
    if (!merged.some((item) => item.ref === ref) && kinds.includes(kind))
      merged.push({ ref, title: ref, external: true })
  }
  return merged
}
function drawSources(container, items, select, kind) {
  if (!items.length) {
    container.innerHTML = `<div class="empty">${icon('cloud')}<strong>还没有 Kaggle Dataset</strong><span>输入已有资源标识，或从本机上传${kind === 'data' ? 'ZIP 或图文对' : '模型权重'}。</span></div>`
    return
  }
  container.innerHTML = items
    .map(
      (item) => `<button type="button" class="pick">${icon('folder')}<span>${esc(item.title)}
    <small class="muted">${esc(item.ref)} · ${item.external ? '外部引用' : (item.private ? '私有' : '公开') + ' · ' + bytes(item.bytes)}</small></span>${icon('right')}</button>`,
    )
    .join('')
  $$('.pick', container).forEach(
    (el, i) => (el.onclick = () => busy(el, () => select(items[i].ref), '读取文件…')),
  )
}
function cleanRef(value) {
  const match = value
    .trim()
    .match(/^(?:https:\/\/(?:www\.)?kaggle\.com\/datasets\/)?([\w-]+\/[\w-]+)\/?(?:[?#].*)?$/)
  if (!match) throw Error('请输入 owner/slug 或 Kaggle Dataset 链接')
  return match[1]
}
function referenceInput() {
  return `<div class="path-row"><label>引用 Kaggle Dataset<input id="reference" placeholder="owner/slug 或 Dataset 链接" spellcheck="false"></label>${btn('read-ref', '读取文件', 'folder')}</div>`
}
async function trainingInputs(ref) {
  const ext = parameterValues.caption_extension || '.txt'
  return api('training-inputs?ref=' + encodeURIComponent(ref) + '&ext=' + encodeURIComponent(ext) +
    '&json=' + (parameterValues.prefer_json_caption ? '1' : '0'))
}
function fillRemote(key, host, onFiles = pickFiles) {
  const kind = key === 'data' ? 'data' : 'model'
  const target = $('.choices', host)
  const select = async (ref) => {
    const {files, choices} = key === 'data' && onFiles === pickFiles
      ? await trainingInputs(ref)
      : {files: await api('files?ref=' + encodeURIComponent(ref))}
    if (host.isConnected && (dialog.contains(host) ? dialog.open : !$('#resources').hidden))
      onFiles(key, ref, files, choices)
  }
  const field = $('#reference', host)
  const read = $('#read-ref', host)
  read.onclick = () => busy(read, () => select(cleanRef(field.value)), '读取中…')
  field.onkeydown = (e) => {
    if (e.key === 'Enter') read.click()
  }
  const reload = $('.reload', host)
  reload.onclick = () => busy(reload, async () => {
    target.innerHTML = '<p class="muted">正在读取云端资源…</p>'
    try {
      const rows = sourceRows(await api('sources'), kind)
      drawSources(target, rows, select, kind)
    } catch (e) {
      target.innerHTML = `<p class="notice">${esc(e.message)}</p>`
    }
  }, '正在刷新…')
  reload.click()
}
function remotePanel() {
  return `<div class="block remote">${referenceInput()}
    <div class="row"><h3>我的 Dataset 与引用</h3><button class="bare reload">${icon('refresh')} 刷新</button></div>
    <div class="choices"></div></div>`
}
function openPicker(key) {
  const kind = key === 'data' ? 'data' : 'model'
  if (provider === 'modal') {
    if (kind === 'data') {
      dialog.close()
      location.hash = 'data'
      return
    }
    modal('选择' + slots[key], '<p class="muted" id="loading-models">正在读取 lora-models…</p>', cancel)
    const loading = $('#loading-models')
    api('files?ref=lora-models').then(files => {
      if (loading.isConnected && dialog.open) pickFiles(key, 'lora-models', files)
    }).catch(err => { loading.textContent = err.message })
    return
  }
  modal('选择' + slots[key], remotePanel(), btn('local', '从本机上传', 'upload') + cancel)
  $('#local').onclick = () => {
    dialog.close()
    location.hash = kind
    if (page === kind) $('#local-path')?.focus()
  }
  const host = $('.remote', body)
  const ref = slotRef(key)
  if (ref) $('#reference', host).value = ref
  fillRemote(key, host)
}

function pickExtraInput(input, field) {
  const key = field.key
  const kind = key === 'reg_data_dir' ? 'data' : 'model'
  modal('选择' + field.label, remotePanel(), cancel)
  const host = $('.remote', body)
  const current = input.value.split('/').slice(0, 2)
  if (current.length === 2) $('#reference', host).value = current.join('/')
  fillRemote(kind, host, (_, ref, files) => {
    let paths = files.map(f => f.path)
    if (kind === 'data') paths = dataChoices(files).map(f => f.path)
    else if (['resume', 't5_tokenizer_path'].includes(key))
      paths = [...new Set(paths.map(p => p.includes('/') ? p.slice(0, p.lastIndexOf('/')) : '.'))]
    else paths = paths.filter(p => key === 'prompt_file' ? /\.txt$/i.test(p) : /\.(safetensors|pt|ckpt)$/i.test(p))
    const list = paths.map(p => `<button type="button" class="pick">${icon('file')}<span>${esc(p === '.' ? '根目录' : p)}</span></button>`).join('')
    modal('选择' + field.label, `<p class="muted">${esc(ref)}</p><div class="choices">${list || '没有匹配的文件或目录'}</div>`,
      btn('back-extra', '返回') + cancel)
    $('#back-extra').onclick = () => pickExtraInput(input, field)
    $$('.pick', body).forEach((el, i) => {
      el.onclick = () => {
        const path = paths[i] === '.' ? ref : ref + '/' + paths[i]
        input.value = key === 'base_weights' && input.value.trim() ? input.value.trim() + '\n' + path : path
        input.dispatchEvent(new Event('input', {bubbles: true}))
        dialog.close()
        input.focus()
      }
    })
  })
}
function dataChoices(files) {
  const byPath = new Set(files.map((f) => f.path)),
    dirs = new Map()
  for (const { path, bytes } of files) {
    if (!/\.(jpg|jpeg|png|webp|bmp)$/i.test(path)) continue
    const dir = path.includes('/') ? path.slice(0, path.lastIndexOf('/')) : '.'
    if (!dirs.has(dir)) dirs.set(dir, { path: dir, count: 0, missing: 0, bytes: 0 })
    const d = dirs.get(dir)
    d.count++
    d.bytes += bytes
    const ext = parameterValues.caption_extension || '.txt'
    if (!byPath.has(path.replace(/\.[^.]+$/, ext)) &&
        !(parameterValues.prefer_json_caption && byPath.has(path.replace(/\.[^.]+$/, '.json')))) d.missing++
  }
  return [...dirs.values()]
}
function pickFiles(key, ref, files, choices, manual = false) {
  const data = key === 'data'
  const isPage = !dialog.open
  const moss = !data && cfg.engine === 'moss'
  const items = data ? choices : files.filter((f) => /\.safetensors$/i.test(f.path))
  if (moss) {
    for (const item of items) {
      const name = item.path.split('/').pop().toLowerCase()
      item.target = Object.keys(mossFiles).find(k => mossFiles[k].includes(name))
    }
  }
  if (key === 'qwen3' && !moss && provider !== 'modal') {
    for (const { path } of files.filter((f) => /(^|\/)config\.json$/.test(f.path))) {
      const prefix = path.slice(0, -11)
      if (items.some((f) => f.path.startsWith(prefix) && !f.path.slice(prefix.length).includes('/')))
        items.push({ path: prefix.slice(0, -1) || '.', dir: true })
    }
  }
  const choose = (field, item) => {
    remember(ref, data ? 'data' : 'model')
    setAsset(field, ref, item.path, item)
    dialog.close()
    if (page !== 'train') location.hash = 'train'
    toast(slots[field] + '已选择')
  }
  if (data && !manual) {
    const groups = items.filter(i => i.groups)
    const archives = items.filter(i => i.archive)
    const dirs = items.filter(i => !i.groups && !i.archive)
    if (groups.length === 1 && groups[0].groups.length === dirs.length && !archives.length && !groups[0].missing)
      return choose(key, groups[0])
    if (archives.length === 1 && !dirs.length) return choose(key, archives[0])
  }
  const selectField =
    isPage && !data && !moss
      ? `<label>用途<select id="model-kind">
    <option value="model">底模</option><option value="vae">VAE</option>
    ${cfg.engine === 'anima' ? '<option value="qwen3">Qwen3 文本编码器</option>' : ''}</select></label>`
      : ''
  modal(
    data ? '选择整组、ZIP 或单个目录' : '选择模型权重',
    `<div class="block"><div class="muted">${esc(ref)} · 共 ${files.length} 个文件</div>
    ${selectField}
    ${moss ? `<p class="notice">MOSS-Image 仅支持 Comfy-Org 的 ${esc(isPage ? Object.values(mossFiles).flat().join('、') : mossFiles[key].join(' 或 '))}。</p>` : ''}
    ${items.length > 6 ? '<label>搜索<input type="search" id="filter" placeholder="输入文件名或路径"></label>' : ''}
    <div class="choices">${
      items.length
        ? items
            .map((item) => {
              const desc = data
                ? item.archive ? 'ZIP · 训练时解压并读取各目录的重复次数'
                : `${item.groups ? '整组 · ' + item.groups.length + ' 个目录 · ' : ''}${item.count} 张图片 · ${item.missing ? '缺少 ' + item.missing + ' 份标签' : '标签齐全'}`
                : item.dir
                  ? '文本模型目录'
                  : bytes(item.bytes)
              const disabled = item.missing || (moss && (!item.target || (!isPage && item.target !== key)))
              return `<button class="pick" ${disabled ? 'disabled' : ''}>${icon(data || item.dir ? 'folder' : 'file')}<span>${esc(item.path === '.' ? '根目录' : item.path)}<small class="muted">${desc}</small></span>${icon('right')}</button>`
            })
            .join('')
        : `<p class="notice">没有找到${data ? '包含图片的目录' : '可用的 .safetensors 权重'}。${provider === 'modal' ? '请先上传模型。' : '若刚上传，请等待 Kaggle 处理完成后刷新。'}</p>`
    }</div>
    ${data ? '<p class="muted">整组使用子目录名称中的重复次数，单个目录使用表单的重复次数。</p>' : ''}
    <details><summary>查看文件清单</summary><pre class="log section-gap" aria-label="文件清单" tabindex="0">${esc(files.map((f) => f.path + '  ' + bytes(f.bytes)).join('\n'))}</pre></details></div>`,
    provider === 'modal' ? btn('back-source', '前往模型库', 'cube') + cancel
      : btn('back-source', '返回') + outLink('https://www.kaggle.com/datasets/' + ref),
    true,
  )
  $('#back-source').onclick = () => {
    if (provider === 'modal') {
      dialog.close()
      location.hash = 'model'
    } else if (isPage) dialog.close()
    else openPicker(key)
  }
  const rows = $$('.pick', body)
  rows.forEach((el, i) => (el.onclick = () => choose(moss ? items[i].target : $('#model-kind')?.value || key, items[i])))
  if ($('#filter'))
    $('#filter').oninput = (e) =>
      rows.forEach(
        (el, i) => (el.hidden = !items[i].path.toLowerCase().includes(e.target.value.toLowerCase())),
      )
}
const deletingDatasets = new Set()
const riskyDataset = item => item.high_risk || item.in_use
const datasetLink = item => outLink('https://www.kaggle.com/datasets/' + item.ref)

function datasetsPage() {
  const host = $('#datasets')
  $('#header-tools').innerHTML = btn('refresh-datasets', '刷新 Dataset', 'refresh')
  const reload = $('#refresh-datasets')
  action('#refresh-datasets', async () => {
    host.innerHTML = '<article class="muted" role="status">正在读取 Dataset…</article>'
    let items
    try {
      items = await api('datasets')
    } catch (err) {
      if (reload.isConnected) host.innerHTML = `<p class="notice" role="alert">${esc(err.message)}</p>`
      return
    }
    if (!reload.isConnected) return
    function draw() {
      host.innerHTML = `<div class="stack">${items.map((item, i) => `
        <article class="dataset-card">
          <div class="task-name">
            <div class="actions"><h2>${esc(item.title)}</h2>
              <span class="tag wait">${esc(item.kind)}</span>
              ${riskyDataset(item) ? '<span class="tag bad">高风险</span>' : ''}
              ${item.in_use ? '<span class="tag">未结束任务引用中</span>' : ''}
            </div>
            <p class="muted">${esc(item.ref)} · ${item.private ? '私有' : '公开'} · ${item.bytes == null ? '大小未知' : bytes(item.bytes)}</p>
            ${item.error ? `<p class="notice">暂不可删除。${esc(item.error)}</p>` : ''}
          </div>
          <div class="actions">${btn('dataset-files-' + i, '查看文件', 'file')}${datasetLink(item)}
            ${btn('delete-dataset-' + i, '删除 Dataset', 'trash', 'danger')}
          </div>
        </article>`).join('') || '<article class="empty">当前账号暂无 Dataset</article>'}</div>`
      items.forEach((item, i) => {
        $('#dataset-files-' + i).onclick = () => viewDatasetFiles(item)
        const remove = $('#delete-dataset-' + i)
        remove.disabled = !!item.error || deletingDatasets.has(item.ref)
        remove.onclick = () => confirmDeleteDataset(item, remove, () => {
          items = items.filter(row => row.ref !== item.ref)
          if (remove.isConnected) draw()
          else if (page === 'datasets') datasetsPage()
        })
      })
    }
    draw()
  }, '正在刷新…')
  reload.click()
}

async function viewDatasetFiles(item) {
  modal('Dataset 文件清单', `<div class="block"><p class="task-name">${esc(item.ref)}</p>
    <pre id="dataset-files" class="log" tabindex="0">正在读取文件…</pre></div>`, datasetLink(item), true)
  const box = $('#dataset-files')
  try {
    const files = await api('files?ref=' + encodeURIComponent(item.ref))
    box.textContent = files.map(f => f.path + '  ' + bytes(f.bytes)).join('\n') || '暂无文件'
  } catch (err) {
    box.textContent = err.message
  }
}

function confirmDeleteDataset(item, remove, onDeleted) {
  const risk = riskyDataset(item)
  modal(
    risk ? '删除高风险 Dataset？' : '删除 Dataset？',
    `<div class="block">
      <dl>${pairs({ 标题: item.title, 类型: item.kind, 'Dataset 标识': item.ref })}</dl>
      <p>将永久删除该 Dataset 的所有版本和文件，无法撤销。引用它的 Notebook 可能无法再次运行。本地文件和训练草稿会保留。</p>
      ${item.in_use ? '<p class="notice">未结束的任务正在引用此 Dataset，删除可能导致任务失败。</p>' : ''}
      ${risk ? '<label>请输入完整 Dataset 标识以确认删除<input id="typed-dataset-ref" placeholder="owner/slug" autocomplete="off" spellcheck="false"></label>' : ''}
    </div>`,
    cancel + btn('confirm-delete-dataset', '确认删除', 'trash'),
  )
  const confirm = $('#confirm-delete-dataset'), input = $('#typed-dataset-ref')
  if (input) {
    confirm.disabled = true
    input.oninput = () => { confirm.disabled = input.value !== item.ref }
  }
  action('#confirm-delete-dataset', async () => {
    deletingDatasets.add(item.ref)
    remove.disabled = true
    if (input) input.disabled = true
    try {
      await api('datasets/delete', { ref: item.ref, confirm: true, typed_ref: input?.value || '' })
    } catch (err) {
      if (!remove.isConnected && page === 'datasets') datasetsPage()
      if (confirm.isConnected) throw err
      return toast(err.message)
    } finally {
      deletingDatasets.delete(item.ref)
      remove.disabled = false
      if (input) input.disabled = false
    }
    if (confirm.isConnected) dialog.close()
    if (runtime.pack?.dataset === item.ref) refreshEnvironment()
    onDeleted()
    const saved = remembered()
    delete saved[item.ref]
    localStorage.setItem(draftKey + '.sources', JSON.stringify(saved))
    toast('已删除 ' + item.ref)
  }, '正在删除…')
}

function libraryPage(kind) {
  const data = kind === 'data'
  const onModal = provider === 'modal'
  const hint = onModal && data
    ? '选择 ZIP 后自动统计图片和重复次数，也可选择带同名 TXT 标签的图片文件夹。确认提交训练后，才会将所选内容上传到工作区。'
    : data ? 'ZIP 整包原样上传，由 Notebook 解压并读取重复次数目录。选择文件夹可预览并勾选有同名 UTF-8 标签的图片。确认后才会上传。'
    : '扫描 .safetensors 权重，支持同时选择底模、VAE 和文本编码器。扫描只读取本地文件。'
  $('#header-tools').innerHTML = btn('return-train', '返回训练配置', 'sliders')
  $('#return-train').onclick = () => (location.hash = 'train')
  $('#resources').innerHTML = `<div class="stack">
    <div class="resource-grid"><article class="block"><h2 data-icon>${icon('folder')}本地${titles[kind]}</h2>
    <label>本机路径<input id="local-path" placeholder="${data ? '粘贴训练集文件夹或 ZIP 路径' : '粘贴文件夹或 .safetensors 文件路径'}"></label>
    <div class="actions">${btn('dir', '选择文件夹', 'folder')}${btn('file', data ? '选择 ZIP' : '选择文件', 'file')}${btn('scan', data && !onModal ? '准备上传' : '扫描预览', 'images', 'primary')}</div>
    <p class="muted">${hint}${data && !onModal
      ? '<small class="param-note">请勿在训练集中包含 NSFW 内容，Kaggle 会删除违规数据集。</small>' : ''}</p>
    </article><article>${onModal ? modalSourcePanel(data) : remotePanel()}</article></div><div id="scanned"></div></div>`
  const input = $('#local-path')
  input.value = scans[kind]?.path || ''
  function clearScan() {
    delete scans[kind]
    $('#scanned').replaceChildren()
  }
  input.oninput = clearScan
  async function prepare() {
    const path = input.value.trim()
    if (!path) throw Error('请先选择本地路径')
    const result = await api('scan', { path, kind })
    if (!input.isConnected || input.value.trim() !== path) return
    scans[kind] = { ...result, path }
    if (page === kind) renderScan(kind)
  }
  for (const mode of ['dir', 'file']) {
    action(
      '#' + mode,
      async () => {
        const result = await api('browse', { mode, kind })
        if (result.path && input.isConnected) {
          clearScan()
          input.value = result.path
          input.focus()
          if (data && mode === 'file') await prepare()
        }
      },
      '等待选择…',
    )
  }
  action('#scan', prepare, data ? '正在准备…' : '正在扫描…')
  input.onkeydown = (e) => {
    if (e.key === 'Enter') $('#scan').click()
  }
  if (scans[kind]) renderScan(kind)
  if (!onModal) fillRemote(kind, $('.remote', $('#resources')))
  else if (!data) {
    const list = $('#modal-files')
    action('#refresh-models', async () => {
      list.textContent = '正在读取权重…'
      try {
        const files = await api('files?ref=lora-models')
        if (!list.isConnected) return
        const models = files.filter(f => /\.safetensors$/i.test(f.path))
        list.innerHTML = models.map(f => `<button class="pick">${icon('cube')}<span>${esc(f.path)}
          <small class="muted">${bytes(f.bytes)}</small></span>${icon('right')}</button>`).join('') || '暂无模型'
        $$('.pick', list).forEach((b, i) => b.onclick = () => pickFiles('model', 'lora-models', [models[i]]))
      } catch (e) {
        list.textContent = e.message
      }
    })
    $('#refresh-models').click()
  }
}
function modalSourcePanel(data) {
  if (data) return `<div class="block"><h2 data-icon>${icon('cloud')}临时训练集</h2>
    <dl>${pairs({ 目标工作区: workspaceName(), 临时存储: 'lora-inputs',
      当前选择: cfg.data_ref ? cfg.data_zip ? cfg.train_data_dir : imageCount + ' 对图文' : '未选择' })}</dl>
    <p class="muted">任务结束后清理训练集。重启工作台或复用任务时需要重新选择本机文件。</p></div>`
  return `<div class="block"><div class="row"><h2 data-icon>${icon('cloud')}lora-models</h2>
    ${btn('refresh-models', '刷新', 'refresh', 'bare')}</div>
    <p class="muted">点击权重以用于当前 ${esc(cfg.engine.toUpperCase())} 训练。</p>
    <div class="choices" id="modal-files"></div></div>`
}

function selectModalFiles(scan, data, files) {
  const selection = { token: scan.token, paths: files.map(f => f.path) }
  if (data) return busy($('#upload'), async () => {
    const selected = await api('select-input', selection)
    if (scans.data !== scan || page !== 'data') return
    setAsset('data', selected.ref, selected.path, selected)
    location.hash = 'train'
    toast('已选择本机训练集，确认提交训练后再上传。')
  })
  confirmAction('上传到 Modal 模型卷',
    `<div class="block"><dl>${pairs({ 目标工作区: workspaceName(), 私有模型卷: 'lora-models',
      权重数量: files.length, 上传大小: bytes(files.reduce((n, f) => n + f.bytes, 0)) })}</dl>
      <pre class="log">${esc(files.map(f => f.path).join('\n'))}</pre>
      <p class="notice">权重将持久保存在工作区。上传期间请保持本机工作台运行。</p></div>`,
    '确认上传', async () => {
      await api('upload', { ...selection, kind: 'model', confirm: true, workspace: account })
      if (scans.model === scan) delete scans.model
      dialog.close()
      if (page === 'model') libraryPage('model')
      toast('已上传至 lora-models')
    })
}

function renderScan(kind) {
  const scan = scans[kind],
    data = kind === 'data'
  const date = new Date().toISOString().slice(0, 10).replaceAll('-', '')
  const suggested = `lora-${kind}-${date}-${scan.token
    .slice(0, 4)
    .toLowerCase()
    .replace(/[^a-z0-9]/g, 'x')}`
  $('#scanned').innerHTML = `<article class="block">
    <div class="row"><h2>${scan.archive ? '已选择 ZIP · ' + esc(scan.files[0].name) : `扫描结果 · ${scan.count} ${data ? '组图文' : '个权重'}`}</h2><span class="muted">${bytes(scan.bytes)}</span></div>
    <p class="muted">${esc(scan.path)}</p>
    ${scan.warnings.length ? `<details><summary>查看 ${scan.warnings.length} 条扫描提示</summary><pre class="log section-gap" tabindex="0" aria-label="扫描提示">${esc(scan.warnings.join('\n'))}</pre></details>` : ''}
    ${
      scan.count && !scan.archive
        ? `<div class="row"><label class="check"><input type="checkbox" id="all" checked>全选</label><span id="checked"></span></div>
    <div id="review" class="${data ? 'preview-grid' : 'choices'}">
    ${scan.files
      .map(
        (f, i) => `<label class="${data ? '' : 'check line'}">
      ${data ? `<img src="/api/thumbnail?token=${scan.token}&amp;path=${encodeURIComponent(f.path)}&amp;provider=${provider}" loading="lazy" width="180" height="133" alt="${esc(f.name)}">` : ''}
      <span class="check"><input type="checkbox" value="${i}" checked>${esc(f.path)}</span>
      <span class="muted">${data ? esc(f.caption) : bytes(f.bytes)}</span>
      ${f.path !== f.name ? `<span class="muted">上传为 ${esc(f.name)}</span>` : ''}
    </label>`,
      )
      .join('')}</div>`
        : ''
    }
    ${scan.count && provider === 'modal' ? `<div class="row line">
      <span class="muted">${data ? scan.archive ? '提交训练时会上传完整 ZIP。' : '只选取勾选的图文对。' : '权重将保存到 lora-models。'}</span>
      ${btn('upload', data ? '用于训练' : '上传选中项', data ? 'check' : 'upload', 'primary')}</div>`
      : scan.count ? `<div class="fields"><label>Dataset 标题<input id="dataset-title" maxlength="50" value="${suggested}"></label>
    <label>标识 · slug<input id="dataset-slug" maxlength="50" value="${suggested}"></label></div>
    <div class="row line"><span class="muted">只新建私有 Dataset。${scan.archive ? '包内所有文件都会上传，包括非训练文件。' : '保留本地原件，上传时合并至根目录。'}</span>${btn('upload', scan.archive ? '上传 ZIP' : '上传选中项', 'upload', 'primary')}</div>`
        : ''
    }
  </article>`
  if (!scan.count) return
  const selected = scan.archive ? () => scan.files : bindFileSelection(scan)
  $('#upload').onclick = () => {
    if (provider === 'modal') return selectModalFiles(scan, data, selected())
    const slug = $('#dataset-slug').value.trim(),
      title = $('#dataset-title').value.trim()
    if (!/^[a-z0-9]+(-[a-z0-9]+)*$/.test(slug) || slug.length < 6 || title.length < 6)
      return toast('标题和标识至少 6 个字符，标识使用小写字母、数字和单词间短横线')
    const files = selected()
    confirmAction(
      '上传到 Kaggle',
      `<div class="block"><dl>${pairs({ '新建私有 Dataset': account + '/' + slug, 标题: title, 上传内容: scan.archive ? files[0].name : files.length + (data ? ' 对图片和标签' : ' 个权重文件'), 大小: bytes(files.reduce((n, f) => n + f.bytes, 0)) })}</dl>
      <p class="notice">${scan.archive ? '原始 ZIP 将完整发送到 Kaggle，包内文件不会经过筛选。' : '选中的文件会发送到 Kaggle。'}请确认你有权上传这些内容，传输完成前请保持本地服务运行。</p></div>`,
      '确认私密上传',
      async () => {
        const result = await api('upload', {
          token: scan.token,
          slug,
          title,
          paths: files.map((f) => f.path),
          confirm: 'private',
        })
        remember(result.ref, kind)
        delete scans[kind]
        dialog.close()
        if (page === kind) libraryPage(kind)
        toast('已上传 ' + result.ref + '，Kaggle 处理完成后即可选择')
      },
    )
  }
}
function bindFileSelection(scan) {
  const checkboxes = $$('#review input'),
    all = $('#all')
  if (scan.checked) checkboxes.forEach(c => { c.checked = scan.checked.has(c.value) })
  const selected = () => checkboxes.filter((c) => c.checked).map((c) => scan.files[c.value])
  function selection() {
    const files = selected()
    if (provider === 'modal') scan.checked = new Set(checkboxes.filter(c => c.checked).map(c => c.value))
    all.checked = files.length === scan.count
    all.indeterminate = !all.checked && files.length > 0
    $('#checked').textContent =
      `已选 ${files.length} / ${scan.count} · ${bytes(files.reduce((n, f) => n + f.bytes, 0))}`
    $('#upload').disabled = !files.length
  }
  all.onchange = () => {
    checkboxes.forEach((c) => (c.checked = all.checked))
    selection()
  }
  $('#review').onchange = selection
  selection()
  return selected
}
