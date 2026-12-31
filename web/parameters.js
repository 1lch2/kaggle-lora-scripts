'use strict'
// The server uses the same ordered conditions when compiling the active training branch.
let schemas, remoteWeights, parameterValues = {}, engineDrafts = {}
const weightKeys = ['pretrained_model_name_or_path', 'model_ref', 'vae', 'vae_ref', 'qwen3', 'qwen3_ref']
const defaultParameter = (f) => f.defaultValue ?? (f.type === 'boolean' ? false : '')
const parameterValue = (f) => cfg.advanced[f.key] ?? defaultParameter(f)

function optionMarkup(f, value) {
  const blank = !f.options.some(o => o.value === '') && !f.defaultValue
  return (blank ? '<option value="">使用训练器默认值</option>' : '') + f.options.map(o =>
    `<option value="${esc(o.value)}" ${value === o.value ? 'selected' : ''} ${o.disabled ? 'disabled' : ''}>${esc(o.label)}${o.disabled ? '（当前不可用）' : ''}</option>`
  ).join('')
}

function parameterField(f, index, basic = false) {
  const value = parameterValue(f)
  const id = 'param-' + index
  const key = esc(f.key)
  const attr = `name="${key}" id="${id}" data-option="${index}" ${basic ? '' : 'aria-describedby="hint-' + index + '"'} ${f.disabled ? 'disabled' : ''}`
  let label = `<label for="${id}">${esc(f.label)}</label>`
  if (provider !== 'modal' && (f.role === 'filepicker' && f.key !== 'output_dir' || ['prompt_file', 'base_weights'].includes(f.key)))
    label = `<div class="row">${label}<button type="button" class="bare link" data-pick="${index}">选择 Dataset</button></div>`
  let control, wide = false
  if (f.options) {
    control = label + `<select ${attr}>${optionMarkup(f, value)}</select>`
  } else if (f.type === 'boolean') {
    control = `<div class="toggle-option"><input type="checkbox" ${attr} ${value ? 'checked' : ''}>${label}</div>`
  } else if (f.type === 'array' || f.role === 'textarea') {
    wide = true
    control = label + `<textarea spellcheck="false" ${attr}>${esc(Array.isArray(value) ? value.join('\n') : value)}</textarea>`
  } else {
    const number = f.type === 'number'
    const limit = (k) => f[k] != null ? `${k}="${f[k]}"` : ''
    const type = number ? `type="number" ${limit('min')} ${limit('max')} step="${f.step < 1 ? 'any' : '1'}"` : 'type="text" spellcheck="false"'
    wide = f.role === 'filepicker' || f.role === 'folder'
    control = label + `<input ${attr} ${type} value="${esc(value)}">`
  }
  if (basic) return control
  return `<div class="option-field${wide ? ' span' : ''}" data-row="${index}">
    ${control}<small class="param-note" id="hint-${index}"><code>${key}</code>${esc(f.description || '')}</small></div>`
}

let definitions = []
$('#parameter-groups').onclick = e => {
  const i = e.target.closest('[data-pick]')?.dataset.pick
  if (i != null) pickExtraInput($('#param-' + i), definitions[i])
}
function drawParameters() {
  const groups = schemas[cfg.engine]
  definitions = groups.flatMap(g => g.fields)
  const moss = cfg.engine === 'moss'
  $('#resolution-label').textContent = moss ? '目标分辨率' : '分辨率 · 宽'
  fields.namedItem('resolution').max = moss ? 1024 : 2048
  for (const [key, value] of Object.entries(mossDefaults)) {
    if (key === 'resolution' || key === 'lr_scheduler' || key === 'modal') continue
    if (provider === 'modal' && key === 'train_batch_size') continue
    if (moss) cfg[key] = value
    const control = fields.namedItem(key)
    control.disabled = moss
    if (control.closest('.parameters')) control.closest('label').hidden = moss
  }
  for (const key of ['optimizer_type', 'lr_scheduler']) {
    fields.namedItem(key).innerHTML = optionMarkup(definitions.find(f => f.key === key), cfg[key])
  }
  const basicKey = {anima: 'lora_type', sdxl: 'network_module', moss: 'max_train_steps'}[cfg.engine]
  const basic = definitions.findIndex(f => f.key === basicKey)
  $('#adapter').innerHTML = parameterField(definitions[basic], basic, true)
  const opened = new Set($$('#parameter-groups details[open]').map(d => d.dataset.title))
  $('#parameter-groups').innerHTML = groups.map(g => {
    const rows = g.fields.filter(f => !f.hidden && !f.managed && f.key !== basicKey)
    if (!rows.length) return ''
    return `<details data-title="${esc(g.title)}" ${opened.has(g.title) ? 'open' : ''}>
      <summary><span>${esc(g.title)}</span><small></small></summary>
      <div class="fields">${rows.map(f => parameterField(f, definitions.indexOf(f))).join('')}</div>
    </details>`
  }).join('')
  const defaults = provider === 'modal' ? modelDefaults[cfg.engine] : cfg.engine === 'anima' && remoteWeights
  $('#anima-defaults').hidden = !defaults?.pretrained_model_name_or_path
  $('#anima-defaults').textContent = provider === 'modal' ? '填入默认权重' : '填入 Anima v1.0 权重'
  syncParameters()
}
function syncParameters() {
  const values = {optimizer_type: cfg.optimizer_type, lr_scheduler: cfg.lr_scheduler, model_train_type: cfg.engine + '-lora'}
  definitions.forEach((f, i) => {
    if (f.managed || (f.hidden && f.type !== 'const')) return
    const active = f.conditions.every(c => Array.isArray(c.value)
      ? c.value.includes(values[c.key]) : c.value === values[c.key])
    if (active && !f.disabled) values[f.key] = f.type === 'const' ? f.constValue : parameterValue(f)
    const input = $('#param-' + i)
    if (input) {
      input.disabled = !active || !!f.disabled
      if (cfg.engine === 'moss') {
        input.required = !!f.required
        if (f.key === 'lr_warmup_steps') input.max = Math.max(0, values.max_train_steps - 1)
      }
      const row = input.closest('[data-row]')
      if (row) row.dataset.active = String(active)
    }
  })
  parameterValues = values
  filterParameters()
}
function filterParameters() {
  const query = $('#parameter-query').value.trim().toLowerCase()
  let count = 0
  for (const group of $$('#parameter-groups details')) {
    let matches = 0, changed = 0
    for (const row of $$('[data-row]', group)) {
      const f = definitions[row.dataset.row]
      row.hidden = row.dataset.active !== 'true' ||
        (query && ![group.dataset.title, f.key, f.label, f.description].join(' ').toLowerCase().includes(query))
      if (row.hidden) continue
      matches++
      if (Object.hasOwn(cfg.advanced, f.key)) changed++
    }
    group.hidden = matches === 0
    if (query) group.open = matches > 0
    $('summary small', group).textContent = (changed ? changed + ' 项已改 · ' : '') + matches + ' 项'
    count += matches
  }
  $('#parameter-count').textContent = count ? count + ' 项' : '无匹配项'
  updateToggle()
}
function updateToggle() {
  $('#toggle-groups').textContent = $('#parameter-groups details:not([hidden]):not([open])') ? '全部展开' : '全部收起'
}
$('#parameter-groups').addEventListener('toggle', updateToggle, true)
$('#toggle-groups').onclick = () => {
  const expand = $('#toggle-groups').textContent === '全部展开'
  for (const group of $$('#parameter-groups details:not([hidden])')) group.open = expand
}
$('#parameter-query').onkeydown = e => {
  if (e.key === 'Enter') e.preventDefault()
}
form.addEventListener('invalid', e => {
  const group = e.target.closest('#parameter-groups details')
  if (!group) return
  $('#parameter-query').value = ''
  filterParameters()
  group.open = true
}, true)
function readParameter(el) {
  const f = definitions[el.dataset.option]
  let value = el.value
  if (f.type === 'boolean') value = el.checked
  else if (f.type === 'number' && value !== '') value = el.valueAsNumber
  else if (f.type === 'array') value = value.split(/\r?\n/).map(s => s.trim()).filter(Boolean)
  if (value === defaultParameter(f) || (Array.isArray(value) && !value.length)) delete cfg.advanced[f.key]
  else cfg.advanced[f.key] = value
}
function switchEngine(old) {
  const saved = Object.fromEntries(weightKeys.map(k => [k, cfg[k]]))
  engineDrafts[old] = { ...saved, advanced: cfg.advanced }
  // Anima and SDXL share the basic controls. Keep their values when trying MOSS.
  if (old === 'moss' || cfg.engine === 'moss') {
    const previous = old === 'moss' ? engineDrafts.moss : (engineDrafts.kohya = {})
    const next = old === 'moss' ? engineDrafts.kohya : mossDefaults
    for (const key of [...Object.keys(mossDefaults), 'network_dim', 'network_alpha', 'learning_rate', 'seed', 'use_pack', 'internet']) {
      previous[key] = cfg[key]
      cfg[key] = next?.[key] ?? defaultCfg[key]
    }
  }
  const empty = Object.fromEntries(weightKeys.map(k => [k, '']))
  const weights = provider === 'modal' ? modelDefaults[cfg.engine] : cfg.engine === 'anima' && remoteWeights
  Object.assign(cfg, engineDrafts[cfg.engine] || { ...empty, ...weights, advanced: {} })
  renderConfig()
}
$('#anima-defaults').onclick = () => {
  Object.assign(cfg, provider === 'modal' ? modelDefaults[cfg.engine] : remoteWeights)
  renderSlots()
  cacheDraft()
}
