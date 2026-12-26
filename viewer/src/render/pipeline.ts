/* mc-blueprint-viewer (MIT) より移植。 */
import { ACESFilmicToneMapping, Color, Fog, LinearToneMapping, NoToneMapping, Vector2 } from 'three'
import type { PerspectiveCamera, Scene, WebGLRenderer } from 'three'
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js'
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js'
import { SSAOPass } from 'three/addons/postprocessing/SSAOPass.js'
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js'
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js'
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js'
import type { RenderQuality } from './quality'

/** vanilla は直接描画。後処理は必要なプリセットだけ確保し、切替時にGPU資源を解放する。 */
export class RenderPipeline {
  private composer?: EffectComposer
  private width = 1
  private height = 1
  constructor(private renderer: WebGLRenderer, private world: Scene, private camera: PerspectiveCamera, private extent: number) {}

  configure(quality: RenderQuality) {
    this.dispose()
    const cinematic = quality.shader === 'cinematic'
    this.renderer.toneMapping = cinematic ? ACESFilmicToneMapping : quality.shader === 'soft' ? LinearToneMapping : NoToneMapping
    const fogColor = this.world.background instanceof Color
      ? this.world.background.clone()
      : (this.world.userData.fogColor as Color).clone()
    this.world.fog = cinematic ? new Fog(fogColor, this.extent * 2, this.extent * 6) : null
    if (quality.shader === 'vanilla') return
    const composer = new EffectComposer(this.renderer)
    composer.addPass(new RenderPass(this.world, this.camera))
    if (quality.shader === 'inspection_edge') {
      composer.addPass(new ShaderPass({
        uniforms: { tDiffuse: { value: null } },
        vertexShader: `varying vec2 vUv;
          void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
        fragmentShader: `uniform sampler2D tDiffuse;
          varying vec2 vUv;
          void main() {
            vec2 d = 1.0 / vec2(textureSize(tDiffuse, 0));
            vec4 c = texture2D(tDiffuse, vUv);
            vec3 dx = abs(c.rgb - texture2D(tDiffuse, vUv + vec2(d.x, 0.0)).rgb);
            vec3 dy = abs(c.rgb - texture2D(tDiffuse, vUv + vec2(0.0, d.y)).rgb);
            gl_FragColor = vec4(c.rgb * (1.0 - min(0.48, 2.0 * length(max(dx, dy)))), c.a);
          }`,
      }))
    } else if (cinematic && quality.ao) {
      const ssao = new SSAOPass(this.world, this.camera, 1, 1, 16)
      ssao.kernelRadius = 4
      ssao.minDistance = 0.001
      ssao.maxDistance = 0.03
      composer.addPass(ssao)
    }
    if (quality.shader !== 'inspection_edge') composer.addPass(new UnrealBloomPass(new Vector2(1, 1), cinematic ? 0.4 : 0.15, cinematic ? 0.4 : 0.2, 0.65))
    composer.addPass(new OutputPass())
    this.composer = composer
    this.setSize(this.width, this.height)
  }

  setSize(width: number, height: number) {
    this.width = width
    this.height = height
    this.composer?.setSize(width, height)
  }

  render() {
    if (this.composer) this.composer.render()
    else this.renderer.render(this.world, this.camera)
  }

  dispose() {
    this.composer?.passes.forEach(pass => {
      pass.dispose()
      if (pass instanceof SSAOPass) {
        // r187のdisposeではこの2つが解放されない。
        pass.ssaoMaterial.dispose()
        pass.noiseTexture.dispose()
      }
    })
    this.composer?.dispose()
    this.composer = undefined
  }
}
