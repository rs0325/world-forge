/* mc-blueprint-viewer (MIT) より移植。 */
import { MathUtils, Vector3 } from 'three'
import type { Box3, PerspectiveCamera } from 'three'
import type { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import type { ShaderPreset } from './quality'

/** 静止画URLを検証する。未指定時は通常表示、不正な指定は起動エラーとする。 */
export function stillOptions(params: URLSearchParams) {
  const view = params.get('still')
  if (view === null) return undefined
  if (view !== 'iso' && view !== 'front' && view !== 'top') throw new Error(`不明な静止画視点: ${view}`)
  const preset = params.get('preset') ?? 'vanilla'
  if (preset !== 'vanilla' && preset !== 'soft' && preset !== 'cinematic' && preset !== 'inspection_edge') throw new Error(`不明なプリセット: ${preset}`)
  return { view, preset: preset as ShaderPreset }
}

/** scene全体の外接球を画角内に収める。frontは北側（-Z）、topは北を画面上に固定する。 */
export function frameStill(camera: PerspectiveCamera, controls: Pick<OrbitControls, 'target' | 'update'>, size: Vector3, view: string) {
  controls.target.copy(size).multiplyScalar(0.5)
  const direction = view === 'iso' ? new Vector3(1, 0.8, -1) : view === 'front' ? new Vector3(0, 0, -1) : new Vector3(0, 1, 0)
  const halfFov = Math.atan(Math.tan(MathUtils.degToRad(camera.fov / 2)) * Math.min(1, camera.aspect))
  camera.up.set(0, view === 'top' ? 0 : 1, view === 'top' ? -1 : 0)
  camera.position.copy(controls.target).addScaledVector(direction.normalize(), size.length() / 2 / Math.sin(halfFov) * 1.05)
  controls.update()
}

const directions = {
  north: [0, 0, -1], south: [0, 0, 1], east: [1, 0, 0], west: [-1, 0, 0],
  north_east: [1, 0.8, -1], north_west: [-1, 0.8, -1],
  south_east: [1, 0.8, 1], south_west: [-1, 0.8, 1],
  top: [0, 1, 0], eave_upward: [0, -0.55, -1],
}
export type View = keyof typeof directions

/** 八頂点の投影が画角に収まる最短距離に余白を加える。 */
export function frameBounds(camera: PerspectiveCamera, target: Vector3, box: Box3, view: View) {
  if (box.isEmpty()) throw new Error('撮影範囲に表示可能なセルがありません')
  box.getCenter(target)
  const back = new Vector3(...directions[view]).normalize()
  camera.up.set(0, view === 'top' ? 0 : 1, view === 'top' ? -1 : 0)
  const right = camera.up.clone().cross(back).normalize()
  const up = back.clone().cross(right)
  const slope = Math.tan(MathUtils.degToRad(camera.getEffectiveFOV() / 2))
  let distance = 0
  for (const x of [box.min.x, box.max.x]) for (const y of [box.min.y, box.max.y]) for (const z of [box.min.z, box.max.z]) {
    const p = new Vector3(x, y, z).sub(target)
    const span = Math.max(Math.abs(p.dot(right)) / camera.aspect, Math.abs(p.dot(up)))
    distance = Math.max(distance, p.dot(back) + Math.max(camera.near * 2, span * 1.12 / slope))
  }
  camera.position.copy(target).addScaledVector(back, distance)
  camera.lookAt(target)
  camera.far = Math.max(camera.far, distance + box.getSize(new Vector3()).length())
  camera.updateProjectionMatrix()
  camera.updateMatrixWorld()
}
