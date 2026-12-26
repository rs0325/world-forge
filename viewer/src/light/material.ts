/* mc-blueprint-viewer (MIT) より移植。 */
import { MeshLambertMaterial } from 'three'
import type { DataTexture, MeshLambertMaterialParameters } from 'three'

/** アトラスの色・アルファは標準マテリアルへ任せ、光属性と太陽の影だけを合成する。 */
export function lightMaterial(parameters: MeshLambertMaterialParameters, texture: DataTexture, ao: { value: number; inspection?: { value: boolean } } = { value: 1 }): MeshLambertMaterial {
  const material = new MeshLambertMaterial(parameters)
  material.onBeforeCompile = shader => {
    shader.uniforms.voxelLightMap = { value: texture }
    shader.uniforms.voxelAO = ao
    shader.uniforms.inspection = ao.inspection ?? { value: false }
    shader.vertexShader = shader.vertexShader.replace('#include <common>', `#include <common>
attribute vec3 light;
attribute vec2 ambientLight;
varying vec3 vVoxelLight;
varying float vHemisphere;
varying float vFaceShade;`).replace('#include <begin_vertex>', `#include <begin_vertex>
vVoxelLight = light;
vVoxelLight.xy = ambientLight;
vec3 n = normalize(mat3(modelMatrix) * normal);
vHemisphere = mix(0.84, 1.0, n.y * 0.5 + 0.5);
vFaceShade = dot(n * n, vec3(0.6, n.y > 0.0 ? 1.0 : 0.5, 0.8));`)
    shader.fragmentShader = shader.fragmentShader.replace('#include <common>', `#include <common>
uniform sampler2D voxelLightMap;
uniform float voxelAO;
uniform bool inspection;
varying float vHemisphere;
varying vec3 vVoxelLight;
varying float vFaceShade;
vec3 toSrgb(vec3 c) {
  vec3 clamped = clamp(c, 0.0, 1.0);
  return mix(clamped * 12.92, 1.055 * pow(clamped, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), clamped));
}
vec3 toLinear(vec3 c) {
  vec3 clamped = clamp(c, 0.0, 1.0);
  return mix(clamped / 12.92, pow((clamped + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), clamped));
}`).replace('#include <shadowmap_pars_fragment>', '#include <shadowmap_pars_fragment>\n#include <shadowmask_pars_fragment>')
      .replace('#include <lights_lambert_fragment>', '').replace('#include <lights_fragment_begin>', '')
      .replace('#include <lights_fragment_maps>', '').replace('#include <lights_fragment_end>', '')
      .replace('vec3 outgoingLight = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse + totalEmissiveRadiance;', `
vec2 levels = clamp(vVoxelLight.xy, 0.0, 15.0);
levels.x *= mix(0.55, 1.0, getShadowMask());
vec3 illumination = texture2D(voxelLightMap, (levels + 0.5) / 16.0).rgb;
float shade = mix(1.0, vVoxelLight.z, voxelAO) * vFaceShade;
vec3 outgoingLight = toLinear(toSrgb(diffuseColor.rgb) * toSrgb(illumination) * shade);
if (inspection) {
  outgoingLight = diffuseColor.rgb * vHemisphere * (0.65 + 0.35 * vFaceShade);
}`)
  }
  material.customProgramCacheKey = () => 'voxel-light-v2'
  return material
}
