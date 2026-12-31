'use strict'

// Match sd-scripts make_bucket_resolutions and BucketManager.select_bucket at 26863d6df9e7.
function animaBuckets(sizes, cfg, p) {
  const width = cfg.resolution, height = cfg.height || width
  const area = width * height
  const step = p.bucket_reso_steps || 64
  // sd-scripts rounds the lower bound down and the upper bound up before building buckets.
  const min = Math.floor((p.min_bucket_reso || 256) / step) * step
  const max = Math.ceil((p.max_bucket_reso || Math.max(width, height) * 2) / step) * step
  if (!(width > 0 && width <= 2048 && height > 0 && height <= 2048 && step > 0 && step % 16 === 0 &&
        min >= 1 && min <= Math.min(width, height) && max >= Math.max(width, height))) return null

  const candidates = []
  if (!p.bucket_no_upscale) {
    const side = Math.floor(Math.sqrt(area) / step) * step
    if (!side) return null
    candidates.push([side, side])
    for (let w = min; w <= max; w += step) {
      const h = Math.min(max, Math.floor(area / w / step) * step)
      if (h < min) break
      candidates.push([w, h], [h, w])
    }
    // The trainer resolves equal aspect-ratio errors in width/height order.
    candidates.sort(([w, h], [x, y]) => w - x || h - y)
  }

  const align = n => Math.floor(Math.round(n) / step) * step
  const counts = new Map()
  for (const [w, h, fixed, adjustable] of sizes) {
    const ratio = w / h
    let bw, bh
    if (!p.bucket_no_upscale) {
      let error = Infinity
      for (const [x, y] of candidates) {
        const distance = Math.abs(x / y - ratio)
        const exact = x === w && y === h
        if (exact || distance < error) {
          bw = x
          bh = y
          error = distance
        }
        if (exact) break
      }
    } else if (w * h <= area) {
      bw = align(w)
      bh = align(h)
    } else {
      // Try aligning each axis first, then keep the closer aspect ratio.
      const scaled = Math.sqrt(area * ratio)
      const x = align(scaled), y = align(area / scaled)
      const fromX = align(x / ratio), fromY = align(y * ratio)
      const useWidth = Math.abs(x / fromX - ratio) < Math.abs(fromY / y - ratio)
      bw = useWidth ? x : fromY
      bh = useWidth ? fromX : y
    }
    if (!bw || !bh) return null
    const key = `${bw}×${bh}`
    counts.set(key, (counts.get(key) || 0) + fixed + adjustable * cfg.dataset_repeats)
  }
  return counts
}
