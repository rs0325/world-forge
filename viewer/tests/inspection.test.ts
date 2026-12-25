import { expect, it } from 'vitest'
import { Box3, PerspectiveCamera, Vector3 } from 'three'
import { decodeScene } from '../src/scene/load'
import { CLIP_PLANE_EPSILON, inspectCells, clipPlanes, localBox, type Bounds } from '../src/render/section_clip'
import { Overlays } from '../src/render/overlays'
import { frameBounds, type View } from '../src/render/still'
import { initialQuality } from '../src/render/quality'
import sample from './data/upstream-scene.json'

const scene = { ...decodeScene({ ...sample, minecraftVersion: '26.4.1',
  sources: [{ id: 7, sourceId: 'house.wall_9' }] }), sha256: '' }
const origin = scene.document.origin
const bounds: Bounds = [[1, 0, 0], [1, 0, 0]]

it('26.4.1 の scene v1 から空気を除き、生成元を実セルに対応付ける', () => {
  const { occupied, anchors } = inspectCells(scene, localBox([[1, -3, -4], [4, 3, 4]], origin))
  expect(occupied.min.toArray()).toEqual([1, 0, 0])
  expect(occupied.max.toArray()).toEqual([2, 1, 1])
  expect(anchors.get('house.wall_9')?.toArray()).toEqual([1.5, 0.5, 0.5])
})

it('両端を含む clipBox を原点補正し、全軸の外側を切る', () => {
  const planes = clipPlanes(localBox(bounds, [1, 0, 0]))
  expect(planes).toHaveLength(6)
  for (const axis of [0, 1, 2]) for (const v of [-0.1, 0, 1, 1.1]) {
    const p = new Vector3().setComponent(axis, v)
    expect(planes.every(plane => plane.distanceToPoint(p) >= 0)).toBe(v >= 0 && v <= 1)
  }
  expect(clipPlanes(null)).toEqual([])
})

it('境界面の微小な丸め誤差でクリップ破棄されないよう正のオフセットを保つ', () => {
  expect(CLIP_PLANE_EPSILON).toBe(1e-3)
  const planes = clipPlanes(localBox(bounds, [1, 0, 0]))
  const eps = 1e-5
  for (const axis of [0, 1, 2]) {
    for (const v of [0 - eps, 0, 0 + eps, 1 - eps, 1, 1 + eps]) {
      const p = new Vector3().setComponent(axis, v)
      expect(planes.every(plane => plane.distanceToPoint(p) > 0)).toBe(true)
    }
    for (const v of [-0.1, 1.1]) {
      const p = new Vector3().setComponent(axis, v)
      expect(planes.some(plane => plane.distanceToPoint(p) < 0)).toBe(true)
    }
  }
})

it('同じ座標の違反と不変 ID を凡例で区別し、断面外の情報を消す', () => {
  const overlays = new Overlays()
  const region = localBox(bounds, origin)
  const spec = { shotId: 'a', revision: 3, violations: [{ violationId: '123', badge: 'V1',
    code: 'TEST', severity: 'error' as const, sourceId: 'house.wall_9', bounds }] }
  overlays.update(spec, origin, region, inspectCells(scene, region).anchors)
  expect(overlays.getLegend(2)).toEqual({ shotId: 'a', revision: 3, pendingChunkCount: 2,
    badges: spec.violations, sourceLabels: [{ label: '[S1]', sourceId: 'house.wall_9' }] })
  expect(overlays.markers.map(m => m.text)).toEqual(['V1', '[S1]'])
  overlays.update(spec, origin, new Box3(), new Map())
  expect(overlays.markers).toHaveLength(0)
  expect(overlays.group.children).toHaveLength(0)
})

it('検査照明では影と AO を無効にする', () => {
  expect(initialQuality({ ...scene.document.preview, shader: 'inspection_edge', shadows: true }))
    .toMatchObject({ shadows: false, ao: false, distance: 1 })
})

it.each<View>(['north', 'south', 'east', 'west', 'north_east', 'north_west', 'south_east', 'south_west', 'top', 'eave_upward'])('%s で細長い ROI 全体を収める', view => {
  const camera = new PerspectiveCamera(50, 0.6, 0.1, 10)
  const box = new Box3(new Vector3(-3, 4, 1), new Vector3(5, 7, 32))
  const target = new Vector3()
  frameBounds(camera, target, box, view)
  if (view === 'eave_upward') expect(camera.position.y).toBeLessThan(target.y)
  for (const x of [-3, 5]) for (const y of [4, 7]) for (const z of [1, 32]) {
    expect(new Vector3(x, y, z).project(camera).toArray().every(n => Math.abs(n) < 1)).toBe(true)
  }
})
