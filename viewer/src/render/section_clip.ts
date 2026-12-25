import { Box3, Plane, Vector3 } from 'three'
import type { DecodedChunk, LoadedScene, Vec3 } from '../scene/types'

/** WorldForge のブロック座標。両端を含む。 */
export type Bounds = [Vec3, Vec3]

export function localBox(bounds: Bounds, origin: Vec3) {
  const [min, max] = bounds.map(point => new Vector3(...point).sub(new Vector3(...origin)))
  const box = new Box3(min, max)
  if (box.isEmpty() || !bounds.every(p => p.length === 3 && p.every(Number.isInteger))) {
    throw new Error('断面・ROI は両端を含む整数の範囲で指定してください')
  }
  return box
}

export const CLIP_PLANE_EPSILON = 1e-3

export function clipPlanes(box: Box3 | null) {
  if (!box) return []
  return [0, 1, 2].flatMap(i => [
    new Plane(new Vector3().setComponent(i, 1), -box.min.getComponent(i) + CLIP_PLANE_EPSILON),
    new Plane(new Vector3().setComponent(i, -1), box.max.getComponent(i) + 1 + CLIP_PLANE_EPSILON),
  ])
}

export function intersectsChunk(box: Box3, chunk: DecodedChunk) {
  return chunk.at.every((v, i) => v <= box.max.getComponent(i) && v + chunk.size[i] > box.min.getComponent(i))
}

/** 空気を除いた外接箱と、各生成元の実在セルを一度の走査で取得する。 */
export function inspectCells(scene: LoadedScene, region: Box3) {
  const occupied = new Box3()
  const sources = new Map(scene.document.sources.map(s => [s.id, s.sourceId]))
  const anchors = new Map<string, Vector3>()
  const point = new Vector3()
  for (const chunk of scene.chunks) {
    if (!intersectsChunk(region, chunk)) continue
    const [sx, , sz] = chunk.size
    const [x, y, z] = chunk.at
    chunk.blocks.forEach((id, i) => {
      if (!id || scene.document.palette[id].render === 'invisible') return
      point.set(x + i % sx, y + Math.floor(i / (sx * sz)), z + Math.floor(i / sx) % sz)
      if (!region.containsPoint(point)) return
      occupied.expandByPoint(point)
      const source = sources.get(chunk.sources[i])
      if (source && !anchors.has(source)) anchors.set(source, point.clone().addScalar(0.5))
    })
  }
  if (!occupied.isEmpty()) occupied.max.addScalar(1)
  return { occupied, anchors }
}
