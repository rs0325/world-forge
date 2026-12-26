/* mc-blueprint-viewer (MIT) より移植。 */
import { Float32BufferAttribute } from 'three'
import type { BufferGeometry } from 'three'
import { inSlice, type Slice } from '../mesh/chunk'
import type { LightVolume } from './propagation'

/** 新規 geometry の light=[sky,block,ao] と非遮蔽 ambientLight=[openSky,openBlock] を更新し、AO 対角分割を整える。 */
export function lightVertices(geometry: BufferGeometry, volume: LightVolume, slice: Slice): void {
  const positions = geometry.getAttribute('position')
  const normals = geometry.getAttribute('normal')
  const owners = geometry.getAttribute('blockPosition')
  const light = geometry.getAttribute('light')
  let ambientLight = geometry.getAttribute('ambientLight')
  if (!ambientLight) {
    ambientLight = new Float32BufferAttribute(new Float32Array(positions.count * 2), 2)
    geometry.setAttribute('ambientLight', ambientLight)
  }
  const [width, height, depth] = volume.size
  const index = (p: number[]) => (p[1] * depth + Math.max(0, Math.min(depth - 1, p[2]))) * width + Math.max(0, Math.min(width - 1, p[0]))
  const sample = (values: Uint8Array, p: number[]) => p[1] >= height ? (values === volume.sky ? 15 : 0) : p[1] < 0 ? 0 : values[index(p)]
  const outsideHorizontal = (p: number[]) => p[0] < 0 || p[0] >= width || p[2] < 0 || p[2] >= depth
  const sampleOpen = (values: Uint8Array, p: number[]) => p[1] < 0 ? 0 : (p[1] >= height || outsideHorizontal(p)) ? (values === volume.sky ? 15 : 0) : values[index(p)]
  const solid = (p: number[]) => p[0] >= 0 && p[0] < width && p[1] >= 0 && p[1] < height && p[2] >= 0 && p[2] < depth && inSlice(slice, p[0], p[1], p[2]) && volume.opacity[index(p)] === 15
  for (let i = 0; i < positions.count; i++) {
    const p = [positions.getX(i), positions.getY(i), positions.getZ(i)]
    const normal = [normals.getX(i), normals.getY(i), normals.getZ(i)]
    const owner = [owners.getX(i), owners.getY(i), owners.getZ(i)]
    const axis = Math.abs(normal[0]) > Math.abs(normal[1]) ? (Math.abs(normal[0]) > Math.abs(normal[2]) ? 0 : 2) : (Math.abs(normal[1]) > Math.abs(normal[2]) ? 1 : 2)
    const tangent = [0, 1, 2].filter(a => a !== axis)
    const base = [...owner]
    base[axis] += Math.sign(normal[axis])
    const side1 = [...base], side2 = [...base], corner = [...base]
    tangent.forEach((a, j) => { corner[a] += p[a] < owner[a] + 0.5 ? -1 : 1; (j === 0 ? side1 : side2)[a] = corner[a] })
    const a = Number(solid(side1)), b = Number(solid(side2)), c = Number(solid(corner))
    const ao = 1 - 0.2 * (a && b ? 3 : a + b + c)
    const baseSky = sampleOpen(volume.sky, base)
    const baseBlock = sampleOpen(volume.block, base)
    const low = tangent.map(ax => Math.floor(p[ax] - 0.5))
    const fraction = tangent.map((ax, j) => p[ax] - 0.5 - low[j])
    let sky = 0, block = 0, openSky = 0, openBlock = 0
    for (let u = 0; u < 2; u++) for (let v = 0; v < 2; v++) {
      const at = [...base]
      at[tangent[0]] = low[0] + u
      at[tangent[1]] = low[1] + v
      const weight = (u ? fraction[0] : 1 - fraction[0]) * (v ? fraction[1] : 1 - fraction[1])
      sky += sample(volume.sky, at) * weight
      block += sample(volume.block, at) * weight
      const isCorner = at[0] === corner[0] && at[1] === corner[1] && at[2] === corner[2]
      const occluded = solid(at) || (Boolean(a && b) && isCorner)
      openSky += (occluded ? baseSky : sampleOpen(volume.sky, at)) * weight
      openBlock += (occluded ? baseBlock : sampleOpen(volume.block, at)) * weight
    }
    const ownerBlock = sample(volume.block, owner)
    light.setXYZ(i, sky, Math.max(block, ownerBlock), ao)
    ambientLight.setXY(i, openSky, Math.max(openBlock, ownerBlock))
  }
  light.needsUpdate = true
  ambientLight.needsUpdate = true
  const indices = geometry.getIndex()
  if (indices && positions.count % 4 === 0 && indices.count === (positions.count / 4) * 6) {
    for (let v = 0, idx = 0; v < positions.count; v += 4, idx += 6) {
      const s0 = light.getZ(v) * (ambientLight.getX(v) + ambientLight.getY(v) + 1)
      const s1 = light.getZ(v + 1) * (ambientLight.getX(v + 1) + ambientLight.getY(v + 1) + 1)
      const s2 = light.getZ(v + 2) * (ambientLight.getX(v + 2) + ambientLight.getY(v + 2) + 1)
      const s3 = light.getZ(v + 3) * (ambientLight.getX(v + 3) + ambientLight.getY(v + 3) + 1)
      if (s0 + s2 < s1 + s3) {
        indices.setX(idx, v)
        indices.setX(idx + 1, v + 1)
        indices.setX(idx + 2, v + 3)
        indices.setX(idx + 3, v + 1)
        indices.setX(idx + 4, v + 2)
        indices.setX(idx + 5, v + 3)
      } else {
        indices.setX(idx, v)
        indices.setX(idx + 1, v + 1)
        indices.setX(idx + 2, v + 2)
        indices.setX(idx + 3, v)
        indices.setX(idx + 4, v + 2)
        indices.setX(idx + 5, v + 3)
      }
    }
    indices.needsUpdate = true
  }
}
