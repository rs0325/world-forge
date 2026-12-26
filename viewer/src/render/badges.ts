import type { Camera, Vector3 } from 'three'

export interface Marker { point: Vector3; text: string; color: string }

/** 同じ位置の違反と生成元を上下に分けて表示する。 */
export function drawBadges(canvas: HTMLCanvasElement, camera: Camera, markers: Marker[], pixelRatio = 1) {
  const ctx = canvas.getContext('2d')!
  const width = canvas.width / pixelRatio
  const height = canvas.height / pixelRatio
  ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0)
  ctx.clearRect(0, 0, width, height)
  ctx.font = 'bold 17px system-ui'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  const placed: { x: number; y: number; w: number }[] = []
  for (const { point, text, color } of markers) {
    const p = point.clone().project(camera)
    if (Math.max(Math.abs(p.x), Math.abs(p.y), Math.abs(p.z)) > 1) continue
    const w = Math.ceil(ctx.measureText(text).width / 2) + 9
    const px = (1 + p.x) * width / 2, py = (1 - p.y) * height / 2
    const x = Math.max(w + 3, Math.min(width - w - 3, px))
    let y = Math.max(18, Math.min(height - 18, py))
    for (let i = 1; placed.some(a => Math.abs(a.x - x) < w + a.w + 4 && Math.abs(a.y - y) < 32); i++) {
      if (i > height / 16) break
      y = Math.max(18, Math.min(height - 18, py + (i % 2 ? 34 : -34) * Math.ceil(i / 2)))
    }
    placed.push({ x, y, w })
    ctx.strokeStyle = '#10151d'
    ctx.lineWidth = 3
    ctx.beginPath()
    ctx.moveTo(px, py)
    ctx.lineTo(x, y)
    ctx.stroke()
    ctx.beginPath()
    ctx.roundRect(x - w, y - 14, w * 2, 28, 7)
    ctx.fillStyle = color
    ctx.fill()
    ctx.stroke()
    ctx.fillStyle = '#080b10'
    ctx.fillText(text, x, y)
  }
}
