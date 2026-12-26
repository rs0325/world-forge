/* mc-blueprint-viewer (MIT) より移植。 */
import { DataTexture, NearestFilter, NearestMipmapLinearFilter, RGBAFormat, SRGBColorSpace } from 'three'
import type { Texture } from 'three'
import { fetchAsset } from '../scene/api'
import { assetPath } from './models'

export type Layer = 'opaque' | 'cutout' | 'translucent'
export interface Tile { u: number; v: number; width: number; height: number; layer: Layer }
export interface Atlas { texture: Texture; tiles: Map<string, Tile>; bytes: number }

export interface TileSource {
  id: string
  size: number
  data: Uint8Array | Uint8ClampedArray
  layer?: Layer
}

export interface MipLevel {
  data: Uint8Array
  width: number
  height: number
}

export interface AtlasMipmaps {
  width: number
  height: number
  maxLevel: number
  pad: number
  mipmaps: MipLevel[]
  tiles: Map<string, Tile>
}

export const MAX_MIP_LEVEL = 4

const ALPHA_GAMMA = 2.2
const SRGB_TO_LINEAR = new Float32Array(256)
const ALPHA_TO_LINEAR = new Float32Array(256)
for (let i = 0; i < 256; i++) {
  const s = i / 255
  SRGB_TO_LINEAR[i] = s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4
  ALPHA_TO_LINEAR[i] = s ** ALPHA_GAMMA
}

function linearToSrgbByte(value: number): number {
  const clamped = Math.max(0, Math.min(1, value))
  const srgb = clamped <= 0.0031308 ? clamped * 12.92 : 1.055 * (clamped ** (1 / 2.4)) - 0.055
  return Math.round(Math.max(0, Math.min(1, srgb)) * 255)
}

function detectLayer(pixels: Uint8Array | Uint8ClampedArray): Layer {
  let layer: Layer = 'opaque'
  for (let p = 3; p < pixels.length; p += 4) {
    if (pixels[p] > 0 && pixels[p] < 255) return 'translucent'
    if (pixels[p] === 0) layer = 'cutout'
  }
  return layer
}

function copyGutter(data: Uint8Array, atlasWidth: number, tx: number, ty: number, ts: number, tp: number): void {
  const minX = tx - tp, maxX = tx + ts + tp - 1
  const minY = ty - tp, maxY = ty + ts + tp - 1
  const clampMaxX = tx + ts - 1, clampMaxY = ty + ts - 1
  for (let py = minY; py <= maxY; py++) {
    const cy = Math.max(ty, Math.min(clampMaxY, py))
    for (let px = minX; px <= maxX; px++) {
      if (px >= tx && px <= clampMaxX && py >= ty && py <= clampMaxY) continue
      const cx = Math.max(tx, Math.min(clampMaxX, px))
      const src = (cy * atlasWidth + cx) * 4
      const dst = (py * atlasWidth + px) * 4
      data[dst] = data[src]
      data[dst + 1] = data[src + 1]
      data[dst + 2] = data[src + 2]
      data[dst + 3] = data[src + 3]
    }
  }
}

function trailingZeros(value: number): number {
  let n = value
  let count = 0
  while (n > 0 && (n & 1) === 0) {
    n >>= 1
    count++
  }
  return count
}

/** タイル独立の CPU ミップマップピラミッドと各段ガター複製を生成する。 */
export function buildAtlasMipmaps(sources: TileSource[], maxSize: number): AtlasMipmaps {
  const maxLevel = sources.length > 0
    ? Math.min(MAX_MIP_LEVEL, ...sources.map(source => trailingZeros(Math.max(1, source.size))))
    : MAX_MIP_LEVEL
  const pad = 1 << maxLevel
  const maxImageWidth = sources.length > 0 ? Math.max(...sources.map(source => source.size)) : 16
  const cell = Math.ceil(maxImageWidth / pad) * pad + pad * 2
  const columns = Math.max(1, Math.ceil(Math.sqrt(sources.length)))
  const rows = Math.max(1, Math.ceil(sources.length / columns))
  const width = columns * cell
  const height = rows * cell
  if (width > maxSize || height > maxSize) throw new Error(`テクスチャアトラスが GPU の上限 (${maxSize}px) を超えています`)

  const mipmaps: MipLevel[] = []
  for (let level = 0; level <= maxLevel; level++) {
    const mw = width >> level
    const mh = height >> level
    mipmaps.push({ data: new Uint8Array(mw * mh * 4), width: mw, height: mh })
  }

  const tiles = new Map<string, Tile>()
  const baseData = mipmaps[0].data

  for (const [i, source] of sources.entries()) {
    const x0 = (i % columns) * cell + pad
    const y0 = Math.floor(i / columns) * cell + pad
    const size = source.size
    const layer = source.layer ?? detectLayer(source.data)

    for (let row = 0; row < size; row++) {
      const srcOffset = row * size * 4
      const dstOffset = ((y0 + row) * width + x0) * 4
      baseData.set(source.data.subarray(srcOffset, srcOffset + size * 4), dstOffset)
    }
    copyGutter(baseData, width, x0, y0, size, pad)

    for (let level = 1; level <= maxLevel; level++) {
      const prev = mipmaps[level - 1]
      const curr = mipmaps[level]
      const ptx = x0 >> (level - 1)
      const pty = y0 >> (level - 1)
      const tx = x0 >> level
      const ty = y0 >> level
      const ts = size >> level
      const tp = pad >> level
      const prevData = prev.data
      const currData = curr.data

      for (let dy = 0; dy < ts; dy++) {
        const sy0 = pty + dy * 2
        const sy1 = sy0 + 1
        for (let dx = 0; dx < ts; dx++) {
          const sx0 = ptx + dx * 2
          const sx1 = sx0 + 1
          const i00 = (sy0 * prev.width + sx0) * 4
          const i10 = (sy0 * prev.width + sx1) * 4
          const i01 = (sy1 * prev.width + sx0) * 4
          const i11 = (sy1 * prev.width + sx1) * 4
          const a0 = prevData[i00 + 3]
          const a1 = prevData[i10 + 3]
          const a2 = prevData[i01 + 3]
          const a3 = prevData[i11 + 3]
          const sumA = a0 + a1 + a2 + a3
          const dst = ((ty + dy) * curr.width + (tx + dx)) * 4

          if (sumA > 0) {
            currData[dst] = linearToSrgbByte((SRGB_TO_LINEAR[prevData[i00]] * a0 + SRGB_TO_LINEAR[prevData[i10]] * a1 + SRGB_TO_LINEAR[prevData[i01]] * a2 + SRGB_TO_LINEAR[prevData[i11]] * a3) / sumA)
            currData[dst + 1] = linearToSrgbByte((SRGB_TO_LINEAR[prevData[i00 + 1]] * a0 + SRGB_TO_LINEAR[prevData[i10 + 1]] * a1 + SRGB_TO_LINEAR[prevData[i01 + 1]] * a2 + SRGB_TO_LINEAR[prevData[i11 + 1]] * a3) / sumA)
            currData[dst + 2] = linearToSrgbByte((SRGB_TO_LINEAR[prevData[i00 + 2]] * a0 + SRGB_TO_LINEAR[prevData[i10 + 2]] * a1 + SRGB_TO_LINEAR[prevData[i01 + 2]] * a2 + SRGB_TO_LINEAR[prevData[i11 + 2]] * a3) / sumA)
          } else {
            currData[dst] = linearToSrgbByte((SRGB_TO_LINEAR[prevData[i00]] + SRGB_TO_LINEAR[prevData[i10]] + SRGB_TO_LINEAR[prevData[i01]] + SRGB_TO_LINEAR[prevData[i11]]) / 4)
            currData[dst + 1] = linearToSrgbByte((SRGB_TO_LINEAR[prevData[i00 + 1]] + SRGB_TO_LINEAR[prevData[i10 + 1]] + SRGB_TO_LINEAR[prevData[i01 + 1]] + SRGB_TO_LINEAR[prevData[i11 + 1]]) / 4)
            currData[dst + 2] = linearToSrgbByte((SRGB_TO_LINEAR[prevData[i00 + 2]] + SRGB_TO_LINEAR[prevData[i10 + 2]] + SRGB_TO_LINEAR[prevData[i01 + 2]] + SRGB_TO_LINEAR[prevData[i11 + 2]]) / 4)
          }

          if (layer === 'opaque') {
            currData[dst + 3] = 255
          } else if (layer === 'translucent') {
            currData[dst + 3] = Math.round(sumA / 4)
          } else {
            const avgGamma = (ALPHA_TO_LINEAR[a0] + ALPHA_TO_LINEAR[a1] + ALPHA_TO_LINEAR[a2] + ALPHA_TO_LINEAR[a3]) / 4
            currData[dst + 3] = Math.round((avgGamma ** (1 / ALPHA_GAMMA)) * 255)
          }
        }
      }
      copyGutter(currData, curr.width, tx, ty, ts, tp)
    }

    tiles.set(source.id, { u: x0 / width, v: y0 / height, width: size / width, height: size / height, layer })
  }

  return { width, height, maxLevel, pad, mipmaps, tiles }
}

/** PNG の先頭フレームを使い、タイル独立のミップマップピラミッドとガターを構築する。 */
export async function createAtlas(ids: string[], version: string, maxSize: number): Promise<Atlas> {
  const images = await Promise.all(ids.map(async id => createImageBitmap(await (await fetchAsset(version, assetPath(id, 'textures', 'png'))).blob())))
  try {
    const canvas = document.createElement('canvas')
    const context = canvas.getContext('2d', { willReadFrequently: true })!
    const sources: TileSource[] = images.map((image, i) => {
      const size = image.width
      if (canvas.width < size || canvas.height < size) {
        canvas.width = Math.max(canvas.width, size)
        canvas.height = Math.max(canvas.height, size)
      }
      context.clearRect(0, 0, size, size)
      context.drawImage(image, 0, 0, size, Math.min(size, image.height), 0, 0, size, size)
      const data = context.getImageData(0, 0, size, size).data
      return { id: ids[i], size, data }
    })
    const { width, height, maxLevel, mipmaps, tiles } = buildAtlasMipmaps(sources, maxSize)
    const texture = new DataTexture(mipmaps[0].data, width, height, RGBAFormat)
    texture.mipmaps = mipmaps
    texture.generateMipmaps = false
    texture.flipY = false
    texture.colorSpace = SRGBColorSpace
    // NearestFilter 時は Three.js が異方性フィルタを適用しないため、バニラ既定の独立ミップマップを維持する。
    texture.magFilter = NearestFilter
    texture.minFilter = maxLevel > 0 ? NearestMipmapLinearFilter : NearestFilter
    texture.needsUpdate = true
    const bytes = mipmaps.reduce((sum, level) => sum + level.data.byteLength, 0)
    return { texture, tiles, bytes }
  } finally {
    images.forEach(image => image.close())
  }
}
