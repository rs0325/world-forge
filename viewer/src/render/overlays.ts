import { Box3Helper, Group, Vector3 } from 'three'
import type { Box3 } from 'three'
import type { Vec3 } from '../scene/types'
import { localBox, type Bounds } from './section_clip'
import type { Marker } from './badges'

const colors = { error: '#FF3B30', warning: '#FF9500', notice: '#AF52DE', clear: '#AF52DE', purple: '#AF52DE' }
interface Violation {
  violationId: string
  badge: string
  code: string
  severity: keyof typeof colors
  sourceId: string | null
  bounds: Bounds
}
export interface OverlaySpec {
  shotId: string
  revision: number
  violations?: Violation[]
  labelSourceIds?: string[]
}
export interface OverlayLegend {
  shotId: string
  revision: number
  pendingChunkCount: number
  badges: Violation[]
  sourceLabels: { label: string; sourceId: string }[]
}

export class Overlays {
  readonly group = new Group()
  readonly markers: Marker[] = []
  private boxes: Box3Helper[] = []
  private legend: OverlayLegend = { shotId: '', revision: 0, pendingChunkCount: 0, badges: [], sourceLabels: [] }

  update(spec: OverlaySpec, origin: Vec3, region: Box3, anchors: Map<string, Vector3>) {
    this.boxes.forEach(box => box.dispose())
    this.boxes = []
    this.group.clear()
    this.markers.length = 0
    const { shotId, revision, violations = [], labelSourceIds } = spec
    const badges = []
    for (const violation of violations) {
      const box = localBox(violation.bounds, origin).intersect(region)
      if (box.isEmpty()) continue
      box.max.addScalar(1)
      const color = colors[violation.severity]
      const wire = new Box3Helper(box, color)
      Object.assign(wire.material, { transparent: true, depthTest: false, depthWrite: false })
      wire.renderOrder = 10
      this.group.add(wire)
      this.boxes.push(wire)
      this.markers.push({ text: violation.badge, point: box.getCenter(new Vector3()), color })
      badges.push(violation)
    }
    const sourceLabels: OverlayLegend['sourceLabels'] = []
    const badgeSources = badges.map(v => v.sourceId).filter((id): id is string => typeof id === 'string' && id.length > 0)
    const ids = new Set(labelSourceIds ?? [...badgeSources, ...anchors.keys()])
    for (const sourceId of ids) {
      if (!labelSourceIds && sourceLabels.length === 8) break
      const point = anchors.get(sourceId)
      if (!point) continue
      const label = `[S${sourceLabels.length + 1}]`
      this.markers.push({ text: label, point, color: '#7DE4FF' })
      sourceLabels.push({ label, sourceId })
    }
    this.legend = { shotId, revision, pendingChunkCount: 0, badges, sourceLabels }
  }

  getLegend(pendingChunkCount: number): OverlayLegend {
    return { ...this.legend, pendingChunkCount }
  }
}
