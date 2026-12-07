import React, { Suspense, useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { Environment, Float, Html, Lightformer } from '@react-three/drei'
import * as THREE from 'three'

// ============================================================================
// OPTIONAL SPLINE DROP-IN:
// Flip USE_SPLINE = true and paste any @splinetool/react-spline scene URL
// to swap the Three.js 3D scene with a Spline scene in 1 line.
// ============================================================================
export const USE_SPLINE = false
export const SPLINE_SCENE_URL = 'https://prod.spline.design/6Wq1Q7YGyM-iab9i/scene.splinecode'

const Spline = React.lazy(() => import('@splinetool/react-spline'))

interface PointerState {
  x: number
  y: number
}

/** Build one half (front +1 or back -1) of the flared-seal pillow snack foil bag so it can peel open cleanly. */
function createSnackHalfGeometry(sign: 1 | -1): THREE.BufferGeometry {
  const segU = 64
  const segV = 80
  const width = 1.74
  const height = 2.38

  const positions: number[] = []
  const uvs: number[] = []
  const indices: number[] = []

  for (let j = 0; j <= segV; j++) {
    const vNorm = j / segV
    const v = vNorm * 2 - 1
    const y = v * (height / 2)

    // Classic Lay's pillow silhouette: wider flared seals top/bottom, gentle inward side taper
    const waist = 1.0 - 0.105 * Math.sin(vNorm * Math.PI)
    const sealBlend = Math.min(1, Math.max(0, (Math.abs(v) - 0.85) / 0.05))

    for (let i = 0; i <= segU; i++) {
      const uNorm = i / segU
      const u = uNorm * 2 - 1
      const x = u * (width / 2) * waist

      const vClamped = Math.max(-0.88, Math.min(0.88, v))
      const vInner = (vClamped + 0.88) / 1.76
      const envV = Math.pow(Math.sin(vInner * Math.PI), 0.78)
      const envU = Math.pow(Math.max(0, Math.cos(u * (Math.PI / 2))), 0.62)
      const sidePinch = Math.max(0, 1 - Math.pow(Math.abs(u), 10))
      const crease1 = 0.02 * Math.sin((u * 2.1 + v * 2.4) * Math.PI) * Math.pow(Math.abs(u * v), 0.75) * sidePinch
      const crease2 = 0.015 * Math.sin((u * -2.4 + v * 1.9) * Math.PI) * Math.pow(Math.abs(u * v), 0.8) * sidePinch
      const pillowZ = 0.31 * envV * envU + crease1 + crease2
      const crimpZ = (0.002 + Math.abs(Math.sin(u * 64) * 0.0035) * (1 - u * u * 0.6)) * sidePinch
      const z = sign * (pillowZ * (1 - sealBlend) + crimpZ * sealBlend)

      positions.push(x, y, z)
      uvs.push(sign === 1 ? uNorm : 1 - uNorm, vNorm)
    }
  }

  for (let j = 0; j < segV; j++) {
    for (let i = 0; i < segU; i++) {
      const a = j * (segU + 1) + i
      const b = a + 1
      const c = a + (segU + 1)
      const d = c + 1
      if (sign === 1) {
        indices.push(a, b, d, a, d, c)
      } else {
        indices.push(a, d, b, a, c, d)
      }
    }
  }

  const geom = new THREE.BufferGeometry()
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
  geom.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2))
  geom.setIndex(indices)
  geom.computeVertexNormals()
  return geom
}

/** Crisp triangle wave for authentic crinkle-cut potato chip ridges. */
function chipTriWave(t: number): number {
  const frac = t / (Math.PI * 2)
  return 2.0 * Math.abs(2.0 * (frac - Math.floor(frac + 0.5))) - 1.0
}

/** Build 10 varied solid-beveled Lay's chip shapes (whole, snapped diagonal, corner wedge, deep curl, crunch shard) with distinct UV crops. */
function createPotatoChipGeometry(variant = 0): THREE.BufferGeometry {
  const rings = 14
  const segs = 44
  const positions: number[] = []
  const uvs: number[] = []
  const indices: number[] = []

  const seed = variant * 2.17 + 0.35
  const shapeKind = variant % 6
  const uvFlip = variant % 2 === 1
  const uvOffU = (variant % 3) * 0.19
  const uvOffV = Math.floor(variant / 3) * 0.17

  const outerRadiusAt = (theta: number) => {
    let rx = 0.225
    let ry = 0.168
    let rMod =
      1.0 +
      0.065 * Math.sin(2 * theta + seed) +
      0.048 * Math.cos(3 * theta - seed * 1.2) +
      0.028 * Math.sin(5 * theta + seed * 0.6)

    if (shapeKind === 1) {
      const proj = Math.cos(theta - 0.55 - variant * 0.2)
      if (proj > 0.18) {
        rMod = Math.min(rMod, (0.24 + 0.03 * Math.sin(14 * theta)) / proj)
      }
      rx = 0.235
      ry = 0.175
    } else if (shapeKind === 2) {
      const p1 = Math.cos(theta - 0.7)
      const p2 = Math.cos(theta + 1.55)
      if (p1 > 0.22) rMod = Math.min(rMod, (0.28 + 0.026 * Math.sin(16 * theta)) / p1)
      if (p2 > 0.28) rMod = Math.min(rMod, (0.34 + 0.026 * Math.cos(14 * theta)) / p2)
      rx = 0.22
      ry = 0.178
    } else if (shapeKind === 3) {
      rx = 0.205
      ry = 0.155
      rMod += 0.035 * Math.sin(2 * theta + 0.8)
    } else if (shapeKind === 4) {
      const p1 = Math.cos(theta - 2.35)
      const p2 = Math.cos(theta - 0.15)
      if (p1 > 0.2) rMod = Math.min(rMod, (0.26 + 0.024 * Math.sin(15 * theta)) / p1)
      if (p2 > 0.45) rMod = Math.min(rMod, (0.5 + 0.022 * Math.cos(13 * theta)) / p2)
      rx = 0.22
      ry = 0.165
    } else if (shapeKind === 5) {
      const proj = Math.cos(theta - 1.35)
      if (proj > 0.48) {
        rMod = Math.min(rMod, (0.5 + 0.026 * Math.cos(14 * theta)) / proj)
      }
      rx = 0.23
      ry = 0.172
    }
    return { rx, ry, rMod }
  }

  const pointAt = (rn: number, sn: number) => {
    const theta = sn * Math.PI * 2
    const { rx, ry, rMod } = outerRadiusAt(theta)
    const radScale = rn * rMod
    const x = Math.cos(theta) * rx * radScale
    const y = Math.sin(theta) * ry * radScale

    const ridgeFreq = 86.0 + (variant % 3) * 6.0
    const ridgePhase = y * ridgeFreq + seed * 0.4 + 0.35 * Math.sin(x * 8.0)
    const ridge = 0.0074 * (0.72 * chipTriWave(ridgePhase) + 0.28 * Math.sin(ridgePhase))

    let curvature = 1.25 * (x * x - 0.75 * y * y) + 0.018 * Math.sin(x * 11.0 + seed) * Math.cos(y * 9.0)
    if (shapeKind === 3) {
      curvature = 2.75 * y * y - 0.55 * x * x + 0.022 * Math.sin(x * 9.0)
    } else if (shapeKind === 2 || shapeKind === 4) {
      curvature = 0.95 * (x * x + 0.45 * y * y) + 0.016 * x * y * 12.0
    }

    const zBase = curvature + ridge
    const halfThick = 0.0056 * (0.55 + 0.45 * Math.sqrt(Math.max(0, 1 - rn * rn * 0.7)))
    const baseU = x / 0.48 + 0.5
    const baseV = y / 0.4 + 0.5
    const u = (uvFlip ? 1.0 - baseU : baseU) * 0.76 + uvOffU
    const v = baseV * 0.76 + uvOffV
    return { x, y, zBase, halfThick, u, v }
  }

  // Top face (+Z)
  const topOffset = 0
  for (let r = 0; r <= rings; r++) {
    const rn = r / rings
    for (let s = 0; s <= segs; s++) {
      const p = pointAt(rn, s / segs)
      positions.push(p.x, p.y, p.zBase + p.halfThick)
      uvs.push(p.u, p.v)
    }
  }
  for (let r = 0; r < rings; r++) {
    for (let s = 0; s < segs; s++) {
      const a = topOffset + r * (segs + 1) + s
      const b = a + 1
      const c = a + (segs + 1)
      const d = c + 1
      indices.push(a, c, b, b, c, d)
    }
  }

  // Bottom face (-Z)
  const botOffset = positions.length / 3
  for (let r = 0; r <= rings; r++) {
    const rn = r / rings
    for (let s = 0; s <= segs; s++) {
      const p = pointAt(rn, s / segs)
      positions.push(p.x, p.y, p.zBase - p.halfThick)
      uvs.push(p.u, p.v)
    }
  }
  for (let r = 0; r < rings; r++) {
    for (let s = 0; s < segs; s++) {
      const a = botOffset + r * (segs + 1) + s
      const b = a + 1
      const c = a + (segs + 1)
      const d = c + 1
      indices.push(a, b, c, b, d, c)
    }
  }

  // Outer perimeter bevel rim
  const topEdgeStart = topOffset + rings * (segs + 1)
  const botEdgeStart = botOffset + rings * (segs + 1)
  for (let s = 0; s < segs; s++) {
    const t0 = topEdgeStart + s
    const t1 = topEdgeStart + s + 1
    const b0 = botEdgeStart + s
    const b1 = botEdgeStart + s + 1
    indices.push(t0, b0, t1, t1, b0, b1)
  }

  const geom = new THREE.BufferGeometry()
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
  geom.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2))
  geom.setIndex(indices)
  geom.computeVertexNormals()
  return geom
}

/** Build a continuous hourglass peanut LatheGeometry. */
function createPeanutGeometry(): THREE.BufferGeometry {
  const pts: THREE.Vector2[] = []
  const steps = 28
  for (let i = 0; i <= steps; i++) {
    const t = i / steps
    const y = (t - 0.5) * 1.4
    const s = Math.sin(t * Math.PI)
    const waist = 1.0 - 0.42 * Math.exp(-Math.pow((t - 0.5) * 4.2, 2))
    const r = Math.max(0.001, 0.38 * s * waist)
    pts.push(new THREE.Vector2(r, y))
  }
  return new THREE.LatheGeometry(pts, 20)
}

/** Soft circular amber volumetric glow sprite texture. */
function createSparkSpriteTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas')
  canvas.width = 128
  canvas.height = 128
  const ctx = canvas.getContext('2d')!
  const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64)
  g.addColorStop(0, 'rgba(255, 244, 210, 1)')
  g.addColorStop(0.22, 'rgba(255, 165, 40, 0.92)')
  g.addColorStop(0.55, 'rgba(255, 102, 0, 0.38)')
  g.addColorStop(1, 'rgba(255, 70, 0, 0)')
  ctx.fillStyle = g
  ctx.fillRect(0, 0, 128, 128)
  return new THREE.CanvasTexture(canvas)
}

/** Wide soft fiery amber volumetric aura texture for background & bag-opening bloom. */
function createGlowAuraTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas')
  canvas.width = 256
  canvas.height = 256
  const ctx = canvas.getContext('2d')!
  const g = ctx.createRadialGradient(128, 128, 0, 128, 128, 128)
  g.addColorStop(0, 'rgba(255, 195, 85, 0.9)')
  g.addColorStop(0.32, 'rgba(255, 118, 20, 0.44)')
  g.addColorStop(0.68, 'rgba(190, 58, 0, 0.14)')
  g.addColorStop(1, 'rgba(0, 0, 0, 0)')
  ctx.fillStyle = g
  ctx.fillRect(0, 0, 256, 256)
  return new THREE.CanvasTexture(canvas)
}

/** Dark brushed metallic liner: reflective enough to read as foil, never a white lightbox. */
function createInnerSilverFoilTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas')
  canvas.width = 640
  canvas.height = 880
  const ctx = canvas.getContext('2d')!

  const bg = ctx.createRadialGradient(320, 290, 30, 320, 440, 500)
  bg.addColorStop(0, '#7f8a98')
  bg.addColorStop(0.38, '#4c5868')
  bg.addColorStop(0.76, '#293340')
  bg.addColorStop(1, '#111820')
  ctx.fillStyle = bg
  ctx.fillRect(0, 0, 640, 880)

  // Fine brushed aluminum grain
  ctx.strokeStyle = 'rgba(220, 228, 238, 0.075)'
  ctx.lineWidth = 1
  for (let y = 56; y < 824; y += 6) {
    ctx.beginPath()
    ctx.moveTo(0, y)
    ctx.lineTo(640, y)
    ctx.stroke()
  }

  // Silver heat-seal crimp ridges
  for (let y = 12; y < 56; y += 6) {
    ctx.strokeStyle = y % 12 === 0 ? 'rgba(214, 224, 235, 0.26)' : 'rgba(24, 32, 43, 0.5)'
    ctx.lineWidth = 2
    ctx.beginPath()
    ctx.moveTo(0, y)
    ctx.lineTo(640, y)
    ctx.stroke()

    ctx.beginPath()
    ctx.moveTo(0, 880 - y)
    ctx.lineTo(640, 880 - y)
    ctx.stroke()
  }

  const tex = new THREE.CanvasTexture(canvas)
  tex.colorSpace = THREE.SRGBColorSpace
  return tex
}

/**
 * Custom Glossy Metallized Packaging Foil ShaderMaterial
 * Preserves authentic vibrant product artwork (Lay's yellow/red, Coca-Cola crimson/white)
 * with anisotropic foil glare, subtle grazing amber rim lighting, GPU opening peel, & laser sweep.
 */
function createPackagingMaterial(
  texture: THREE.Texture,
  options: {
    opacity: number
    fresnelPower: number
    specularPower: number
    sideSign?: number
    rimColor?: THREE.Color
    innerTexture?: THREE.Texture
  }
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: true,
    side: THREE.DoubleSide,
    uniforms: {
      uMap: { value: texture },
      uInnerMap: { value: options.innerTexture ?? texture },
      uHasInner: { value: options.innerTexture ? 1.0 : 0.0 },
      uLightDir1: { value: new THREE.Vector3(-0.72, 0.72, 0.7).normalize() },
      uLightDir2: { value: new THREE.Vector3(0.85, -0.25, 0.6).normalize() },
      uRimColor: { value: options.rimColor ?? new THREE.Color('#ff9d2e') },
      uScanY: { value: -5.0 },
      uHighlight: { value: 0.0 },
      uOpenProgress: { value: 0.0 },
      uSideSign: { value: options.sideSign ?? 0.0 },
      uFade: { value: 1.0 },
      uOpacity: { value: options.opacity },
      uFresnelPower: { value: options.fresnelPower },
      uSpecularPower: { value: options.specularPower },
    },
    vertexShader: `
      uniform float uOpenProgress;
      uniform float uSideSign;
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vViewDir;
      varying vec3 vLocalPos;

      void main() {
        vUv = uv;
        vec3 pos = position;

        // Smooth oval foil-pouch mouth opening: side seams (uEdge = 1.0) remain sealed cleanly together!
        if (abs(uSideSign) > 0.1 && uOpenProgress > 0.001) {
          float upper = smoothstep(0.22, 0.96, uv.y);
          float uEdge = clamp(abs(uv.x * 2.0 - 1.0), 0.0, 1.0);
          float oval = pow(max(0.0, 1.0 - uEdge * uEdge), 0.56);
          float peel = uOpenProgress * upper * upper;
          pos.z += uSideSign * peel * 0.96 * oval;
          pos.y -= peel * 0.08 * oval;
          pos.x *= 1.0 - peel * 0.10;
        }

        vLocalPos = pos;
        vec4 mvPos = modelViewMatrix * vec4(pos, 1.0);
        vNormal = normalize(normalMatrix * normal);
        vViewDir = normalize(-mvPos.xyz);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      uniform sampler2D uMap;
      uniform sampler2D uInnerMap;
      uniform float uHasInner;
      uniform vec3 uLightDir1;
      uniform vec3 uLightDir2;
      uniform vec3 uRimColor;
      uniform float uScanY;
      uniform float uHighlight;
      uniform float uOpenProgress;
      uniform float uFade;
      uniform float uOpacity;
      uniform float uFresnelPower;
      uniform float uSpecularPower;
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vViewDir;
      varying vec3 vLocalPos;

      void main() {
        vec3 N = normalize(vNormal);
        if (!gl_FrontFacing) N = -N;
        vec3 V = normalize(vViewDir);

        vec4 tex = (uHasInner > 0.5 && !gl_FrontFacing)
          ? texture2D(uInnerMap, vUv)
          : texture2D(uMap, vUv);

        vec3 H1 = normalize(uLightDir1 + V);
        vec3 H2 = normalize(uLightDir2 + V);
        float spec1 = pow(max(dot(N, H1), 0.0), uSpecularPower);
        float spec2 = pow(max(dot(N, H2), 0.0), uSpecularPower * 0.65);
        float fresnel = pow(1.0 - clamp(abs(dot(N, V)), 0.0, 1.0), uFresnelPower);
        float diff = max(dot(N, uLightDir1), 0.0) * 0.30 + max(dot(N, uLightDir2), 0.0) * 0.16 + 0.60;

        // Crisp metallized foil / aluminum clearcoat highlights with uniform silver interior rim
        vec3 color = tex.rgb * diff;
        vec3 effectiveRim = (uHasInner > 0.5 && !gl_FrontFacing) ? vec3(0.86, 0.84, 0.80) : uRimColor;
        color += effectiveRim * fresnel * (0.28 + uHighlight * 0.55);
        color += vec3(1.0, 0.98, 0.94) * (spec1 * 0.32 + spec2 * 0.16);

        // Restrained silver-foil bounce from the opened cavity.
        float lipGlow = smoothstep(0.55, 1.0, vUv.y) * uOpenProgress;
        color += vec3(0.78, 0.82, 0.88) * lipGlow * 0.13;

        // Interactive sweeping laser scan line across surface on click / double-click
        float scanDist = abs(vLocalPos.y - uScanY);
        float scanLine = exp(-scanDist * scanDist * 140.0);
        color += vec3(1.0, 0.86, 0.45) * scanLine * 1.15;

        float alpha = clamp((uOpacity + fresnel * 0.1 + scanLine * 0.2) * uFade, 0.0, 1.0);
        gl_FragColor = vec4(color, alpha);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `,
  })
}

/** Interactive 3D wireframe Peanut hologram prop. */
function Peanut3D({
  geometry,
  position,
  rotation,
  scale = 0.2,
  highlighted,
  onHover,
  onClick,
}: {
  geometry: THREE.BufferGeometry
  position: [number, number, number]
  rotation: [number, number, number]
  scale?: number
  highlighted: boolean
  onHover: (active: boolean) => void
  onClick: () => void
}) {
  const meshRef = useRef<THREE.Group>(null)
  useFrame((_, delta) => {
    if (meshRef.current && highlighted) {
      meshRef.current.rotation.y += delta * 1.4
    }
  })

  return (
    <group
      ref={meshRef}
      position={position}
      rotation={rotation}
      scale={highlighted ? scale * 1.22 : scale}
      onPointerOver={(e) => {
        e.stopPropagation()
        onHover(true)
        document.body.style.cursor = 'pointer'
      }}
      onPointerOut={() => {
        onHover(false)
        document.body.style.cursor = 'auto'
      }}
      onClick={(e) => {
        e.stopPropagation()
        onClick()
      }}
    >
      <mesh geometry={geometry}>
        <meshStandardMaterial
          color={highlighted ? '#fff2cc' : '#ffcf80'}
          emissive="#ff991f"
          emissiveIntensity={highlighted ? 2.4 : 1.15}
          wireframe
          transparent
          opacity={highlighted ? 0.95 : 0.72}
        />
      </mesh>
      <mesh geometry={geometry} scale={0.96}>
        <meshBasicMaterial
          color="#ff941a"
          transparent
          opacity={highlighted ? 0.28 : 0.14}
          blending={THREE.AdditiveBlending}
          depthWrite={false}
        />
      </mesh>
    </group>
  )
}

/** Interactive glowing 3D Wheat Stalk hologram. */
function WheatStalk3D({
  position,
  rotation,
  scale = 0.42,
  highlighted,
  onHover,
  onClick,
}: {
  position: [number, number, number]
  rotation: [number, number, number]
  scale?: number
  highlighted: boolean
  onHover: (active: boolean) => void
  onClick: () => void
}) {
  const grains = [0, 1, 2, 3, 4, 5]
  return (
    <group
      position={position}
      rotation={rotation}
      scale={highlighted ? scale * 1.16 : scale}
      onPointerOver={(e) => {
        e.stopPropagation()
        onHover(true)
        document.body.style.cursor = 'pointer'
      }}
      onPointerOut={() => {
        onHover(false)
        document.body.style.cursor = 'auto'
      }}
      onClick={(e) => {
        e.stopPropagation()
        onClick()
      }}
    >
      <mesh position={[0, -0.05, 0]}>
        <cylinderGeometry args={[0.012, 0.016, 1.45, 8]} />
        <meshBasicMaterial color={highlighted ? '#ffffff' : '#ffe3a3'} toneMapped={false} />
      </mesh>
      {grains.map((g) => (
        <React.Fragment key={g}>
          <mesh position={[-0.075, -0.22 + g * 0.145, 0]} rotation={[0, 0, 0.42]}>
            <capsuleGeometry args={[0.032, 0.085, 6, 8]} />
            <meshBasicMaterial color={highlighted ? '#fff6d6' : '#ffe4ad'} toneMapped={false} />
          </mesh>
          <mesh position={[0.075, -0.15 + g * 0.145, 0]} rotation={[0, 0, -0.42]}>
            <capsuleGeometry args={[0.032, 0.085, 6, 8]} />
            <meshBasicMaterial color={highlighted ? '#fff6d6' : '#ffe4ad'} toneMapped={false} />
          </mesh>
        </React.Fragment>
      ))}
    </group>
  )
}

/** Interactive 3D Real Lay's Packet + Coca-Cola Tin with Smooth Scroll-to-Open Transition. */
function SnackScannerAssembly({
  pointerRef,
  scrollProgressRef,
}: {
  pointerRef: React.MutableRefObject<PointerState>
  scrollProgressRef: React.MutableRefObject<number>
}) {
  const { camera, size } = useThree()
  const isCompact = size.width < 640
  const rootRef = useRef<THREE.Group>(null)
  const pouchGroupRef = useRef<THREE.Group>(null)
  const canGroupRef = useRef<THREE.Group>(null)
  const canSpinRef = useRef<THREE.Group>(null)
  const canTabRef = useRef<THREE.Group>(null)
  const canScoreTabRef = useRef<THREE.Mesh>(null)
  const canOverflowRef = useRef<THREE.Mesh>(null)
  const canFizzRef = useRef<THREE.Points>(null)
  const canDropsRef = useRef<Array<THREE.Mesh | null>>([])
  const peanutsGroupRef = useRef<THREE.Group>(null)
  const chipsGroupRef = useRef<THREE.Group>(null)
  const innerGlowRef = useRef<THREE.Mesh>(null)
  const cavityLightRef = useRef<THREE.PointLight>(null)
  const particlesRef = useRef<THREE.Points>(null)
  const chipRefs = useRef<Array<THREE.Mesh | null>>([])
  const leftHudRef = useRef<HTMLDivElement>(null)
  const rightHudRef = useRef<HTMLDivElement>(null)

  const [hoveredPart, setHoveredPart] = useState<'none' | 'pouch' | 'can' | 'peanut' | 'wheat'>('none')
  const [lockedFocus, setLockedFocus] = useState<'none' | 'pouch' | 'can' | 'sweep'>('none')
  const [zoomScale, setZoomScale] = useState(0.84)

  const dragState = useRef({
    active: false,
    lastX: 0,
    lastY: 0,
    targetYaw: 0,
    targetPitch: 0,
    sweepTimer: -1,
    smoothedScroll: 0,
  })

  // One continuous, physically readable path: establish the product, rise over
  // the open seal, then settle inside the foil cavity. Curves avoid the hard
  // direction changes that make a scroll camera feel synthetic.
  const cameraPath = useMemo(
    () =>
      new THREE.CatmullRomCurve3(
        [
          new THREE.Vector3(0, 0.02, 5.15),
          new THREE.Vector3(0, 0.12, 4.55),
          new THREE.Vector3(0, 1.35, 2.85),
          new THREE.Vector3(0, 1.82, 1.18),
          new THREE.Vector3(0, 1.25, 0.62),
          new THREE.Vector3(0, 0.62, 0.34),
          new THREE.Vector3(0, 0.22, 0.18),
        ],
        false,
        'centripetal',
        0.35
      ),
    []
  )
  const focusPath = useMemo(
    () =>
      new THREE.CatmullRomCurve3(
        [
          new THREE.Vector3(0, 0, 0),
          new THREE.Vector3(0, 0.18, 0),
          new THREE.Vector3(0, 0.68, 0),
          new THREE.Vector3(0, 0.82, -0.04),
          new THREE.Vector3(0, 0.28, -0.12),
          new THREE.Vector3(0, -0.08, -0.26),
          new THREE.Vector3(0, -0.34, -0.34),
        ],
        false,
        'centripetal',
        0.35
      ),
    []
  )
  const cameraPoint = useMemo(() => new THREE.Vector3(), [])
  const focusPoint = useMemo(() => new THREE.Vector3(), [])

  const frontPouchGeom = useMemo(() => createSnackHalfGeometry(1), [])
  const backPouchGeom = useMemo(() => createSnackHalfGeometry(-1), [])
  const peanutGeom = useMemo(() => createPeanutGeometry(), [])
  const chipGeoms = useMemo(
    () => [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((variant) => createPotatoChipGeometry(variant)),
    []
  )
  const pouchTex = useMemo(() => {
    const loader = new THREE.TextureLoader()
    const tex = loader.load('/textures/lays_magic_masala.png?v=3')
    tex.colorSpace = THREE.SRGBColorSpace
    tex.anisotropy = 16
    tex.wrapS = THREE.ClampToEdgeWrapping
    tex.wrapT = THREE.ClampToEdgeWrapping
    tex.minFilter = THREE.LinearMipmapLinearFilter
    tex.magFilter = THREE.LinearFilter
    return tex
  }, [])
  const innerFoilTex = useMemo(() => createInnerSilverFoilTexture(), [])
  const chipTex = useMemo(() => {
    const loader = new THREE.TextureLoader()
    const tex = loader.load('/textures/chip_albedo.png?v=2')
    tex.colorSpace = THREE.SRGBColorSpace
    tex.anisotropy = 16
    tex.wrapS = THREE.RepeatWrapping
    tex.wrapT = THREE.RepeatWrapping
    return tex
  }, [])
  const chipBumpTex = useMemo(() => {
    const loader = new THREE.TextureLoader()
    const tex = loader.load('/textures/chip_bump.png?v=2')
    tex.colorSpace = THREE.NoColorSpace
    tex.anisotropy = 16
    tex.wrapS = THREE.RepeatWrapping
    tex.wrapT = THREE.RepeatWrapping
    return tex
  }, [])
  const chipMats = useMemo(
    () =>
      ['#fffdf8', '#e8d7b6', '#beaa88'].map(
        (tint, i) =>
          new THREE.MeshStandardMaterial({
            map: chipTex,
            bumpMap: chipBumpTex,
            bumpScale: 0.024,
            color: tint,
            roughness: 0.82 + i * 0.03,
            metalness: 0.01,
            emissive: new THREE.Color('#000000'),
            emissiveIntensity: 0,
          })
      ),
    [chipTex, chipBumpTex]
  )
  const canTex = useMemo(() => {
    const loader = new THREE.TextureLoader()
    const tex = loader.load('/textures/monster_ultra_wrap.png')
    tex.colorSpace = THREE.SRGBColorSpace
    tex.anisotropy = 16
    tex.wrapS = THREE.ClampToEdgeWrapping
    tex.wrapT = THREE.ClampToEdgeWrapping
    tex.minFilter = THREE.LinearMipmapLinearFilter
    tex.magFilter = THREE.LinearFilter
    return tex
  }, [])
  const sparkTex = useMemo(() => createSparkSpriteTexture(), [])
  const auraTex = useMemo(() => createGlowAuraTexture(), [])

  const chipItems = useMemo(() => {
    const rand = (n: number) => {
      const s = Math.sin(n * 127.1 + 311.7) * 43758.5453123
      return s - Math.floor(s)
    }

    const items: Array<{
      pos: [number, number, number]
      corridorTarget?: [number, number, number]
      rot: [number, number, number]
      sc: number
      g: number
      m: number
    }> = []

    // Dense, non-uniform fill through the lower three quarters of the pouch.
    // Only a slim centre corridor is reserved for the camera in the final move.
    const total = 140
    for (let i = 0; i < total; i++) {
      const rowNorm = Math.pow(rand(i * 2 + 17), 0.85)
      const xRaw = rand(i * 5 + 2) * 2 - 1

      // Leave the upper quarter clear at the seal, with a naturally uneven fill line.
      const yMaxLocal = 0.62 + 0.12 * Math.sin(xRaw * 2.5 + 0.7) + 0.07 * Math.cos(xRaw * 4.4 - 0.5)
      const y = -1.04 + rowNorm * (yMaxLocal - -1.04) + (rand(i * 3 + 1) - 0.5) * 0.065

      const vNorm = Math.min(0.92, Math.max(0.14, (y + 1.19) / 2.38))
      const waist = 1.0 - 0.105 * Math.sin(vNorm * Math.PI)
      const upper = Math.min(1, Math.max(0, (vNorm - 0.22) / 0.74))
      const openScaleX = 1.0 - 0.1 * upper * upper

      // Natural wild size mix, scaled safely narrower down in the tight bottom pinch
      const sizeRoll = rand(i * 23 + 8)
      const rawSc =
        sizeRoll < 0.24
          ? 0.44 + sizeRoll * 0.8
          : sizeRoll > 0.72
            ? 0.92 + (sizeRoll - 0.72) * 1.15
            : 0.66 + sizeRoll * 0.34
      const heightCap = y < -0.35 ? 0.66 : y < -0.1 ? 0.82 : 1.24
      const sc = Math.min(rawSc, heightCap) * 0.8
      const chipRadius = sc * 0.22

      // Lateral boundary strictly inside side heat-seal seams
      const halfW = Math.max(0.16, 0.87 * waist * openScaleX - chipRadius - 0.06)
      let x = xRaw * halfW

      // Exact pillow + vertex-shader peel depth minus tilted chip radius safety buffer
      const u = Math.min(0.95, Math.abs(x) / Math.max(0.2, 0.87 * waist))
      const envU = Math.pow(Math.max(0, Math.cos(u * (Math.PI / 2))), 0.62)
      const vClamp = Math.min(0.99, Math.max(0.04, (y / 1.19 + 0.88) / 1.76))
      const envV = Math.pow(Math.sin(vClamp * Math.PI), 0.78)
      const oval = Math.pow(Math.max(0, 1 - u * u), 0.56)

      const closedZ = 0.31 * envV * envU
      const openDeltaZ = upper * upper * 0.96 * oval
      const zSafe = Math.max(0.0, closedZ + openDeltaZ - chipRadius - 0.08)

      // Tuck lower-belly chips safely behind the closed front graphic until the mouth peels wide
      const zFrontMax = Math.max(0.0, closedZ * 0.52 + openDeltaZ * 0.34 - chipRadius - 0.1)
      const zBackMin = -zSafe
      let z = zBackMin + rand(i * 7 + 3) * Math.max(0.02, zFrontMax - zBackMin)

      // Preserve a narrow optical corridor down the middle of the opened pouch.
      // Chips remain close enough to create foreground parallax, but the camera
      // never collides with a random mesh during the final descent.
      const inCameraCorridor = Math.abs(x) < 0.3 && y > -0.18 && y < 0.76 && z > -0.55
      let corridorTarget: [number, number, number] | undefined
      if (inCameraCorridor) {
        const side = x === 0 ? (i % 2 === 0 ? -1 : 1) : Math.sign(x)
        corridorTarget = [side * Math.max(0.38, Math.abs(x)), y, Math.min(z, -0.24)]
      }

      // Free 360-degree natural tumbling; keep lowest tight-belly chips flatter so edges don't pierce Z
      const tiltLimit = y < -0.3 ? 0.45 : Math.PI * 0.82
      const rx = (rand(i * 11 + 4) * 2 - 1) * tiltLimit
      const ry = (rand(i * 13 + 5) * 2 - 1) * (y < -0.3 ? 0.45 : Math.PI * 0.75)
      const rz = rand(i * 17 + 6) * Math.PI * 2
      const g = Math.floor(rand(i * 19 + 7) * 10) % 10
      const m = y < -0.24 || z < -zSafe * 0.45 ? 2 : y < 0.14 && z < zFrontMax * 0.35 ? 1 : 0

      items.push({ pos: [x, y, z], corridorTarget, rot: [rx, ry, rz], sc, g, m })
    }
    return items
  }, [])

  const frontPouchMat = useMemo(
    () =>
      createPackagingMaterial(pouchTex, {
        opacity: 0.99,
        fresnelPower: 2.6,
        specularPower: 38.0,
        sideSign: 1,
        rimColor: new THREE.Color('#60a5fa'),
        innerTexture: innerFoilTex,
      }),
    [pouchTex, innerFoilTex]
  )
  const backPouchMat = useMemo(
    () =>
      createPackagingMaterial(innerFoilTex, {
        opacity: 0.99,
        fresnelPower: 2.5,
        specularPower: 42.0,
        sideSign: -1,
        rimColor: new THREE.Color('#ffd394'),
      }),
    [innerFoilTex]
  )
  const canMat = useMemo(
    () =>
      createPackagingMaterial(canTex, {
        opacity: 0.99,
        fresnelPower: 2.5,
        specularPower: 38.0,
        rimColor: new THREE.Color('#bae6fd'),
      }),
    [canTex]
  )

  const particlePositions = useMemo(() => {
    const count = 150
    const arr = new Float32Array(count * 3)
    for (let i = 0; i < count; i++) {
      const angle = (i / count) * Math.PI * 2
      const spread = ((i * 37) % 100) / 100
      arr[i * 3] = Math.cos(angle) * 0.42 + (spread - 0.5) * 0.65
      arr[i * 3 + 1] = (((i * 53) % 100) / 100 - 0.5) * 2.5
      arr[i * 3 + 2] = Math.sin(angle) * 0.38 + 0.1
    }
    return arr
  }, [])

  const canFizzSeeds = useMemo(() => {
    const count = 90
    const positions = new Float32Array(count * 3)
    const seeds: Array<{ vx: number; vy: number; vz: number; delay: number }> = []
    for (let i = 0; i < count; i++) {
      const a = ((i * 137.5) % 360) * (Math.PI / 180)
      const r = 0.04 + ((i * 29) % 100) / 100 * 0.24
      seeds.push({
        vx: Math.cos(a) * r + 0.12,
        vy: 0.42 + ((i * 43) % 100) / 100 * 0.55,
        vz: Math.sin(a) * r + 0.18,
        delay: ((i * 17) % 100) / 100 * 0.35,
      })
    }
    return { count, positions, seeds }
  }, [])

  const canDropSeeds = useMemo(() => {
    const items: Array<{ vx: number; vy: number; vz: number; sc: number; delay: number }> = []
    for (let i = 0; i < 36; i++) {
      const spread = ((i * 53) % 100) / 100 - 0.5
      items.push({
        vx: 0.12 + spread * 0.28,
        vy: 0.26 + ((i * 31) % 100) / 100 * 0.45,
        vz: 0.20 + ((i * 19) % 100) / 100 * 0.28,
        sc: 0.024 + ((i * 13) % 10) * 0.0028,
        delay: (i / 36) * 0.42,
      })
    }
    return items
  }, [])

  useEffect(() => {
    const onPointerUp = () => {
      dragState.current.active = false
    }
    const onPointerMove = (e: PointerEvent) => {
      if (!dragState.current.active) return
      const dx = e.clientX - dragState.current.lastX
      const dy = e.clientY - dragState.current.lastY
      dragState.current.lastX = e.clientX
      dragState.current.lastY = e.clientY
      dragState.current.targetYaw += dx * 0.009
      dragState.current.targetPitch = THREE.MathUtils.clamp(dragState.current.targetPitch + dy * 0.006, -0.55, 0.55)
    }
    const onDoubleClick = () => {
      dragState.current.targetYaw = 0
      dragState.current.targetPitch = 0
      dragState.current.sweepTimer = 1.4
      setZoomScale(0.84)
      setLockedFocus('sweep')
    }
    window.addEventListener('pointerup', onPointerUp)
    window.addEventListener('pointermove', onPointerMove)
    window.addEventListener('dblclick', onDoubleClick)
    return () => {
      window.removeEventListener('pointerup', onPointerUp)
      window.removeEventListener('pointermove', onPointerMove)
      window.removeEventListener('dblclick', onDoubleClick)
    }
  }, [])

  useEffect(() => {
    if (lockedFocus === 'sweep') {
      const id = setTimeout(() => setLockedFocus('none'), 2200)
      return () => clearTimeout(id)
    }
  }, [lockedFocus])

  useFrame((state, delta) => {
    const dt = Math.min(delta, 0.05)
    const smooth = 1 - Math.exp(-7.0 * dt)

    dragState.current.smoothedScroll = THREE.MathUtils.lerp(
      dragState.current.smoothedScroll,
      scrollProgressRef.current,
      1 - Math.exp(-10.0 * dt)
    )
    const sp = dragState.current.smoothedScroll
    const hudOpacity = 1 - THREE.MathUtils.smoothstep(sp, 0.02, 0.14)
    if (leftHudRef.current) {
      leftHudRef.current.style.opacity = hudOpacity.toFixed(3)
      leftHudRef.current.style.visibility = hudOpacity < 0.02 ? 'hidden' : 'visible'
    }
    if (rightHudRef.current) {
      rightHudRef.current.style.opacity = hudOpacity.toFixed(3)
      rightHudRef.current.style.visibility = hudOpacity < 0.02 ? 'hidden' : 'visible'
    }

    // A single continuous inspection journey: centre the pack, peel the seal,
    // travel over the foil lip and through the chips, then arrive at the workspace.
    const alignP = THREE.MathUtils.smoothstep(sp, 0.0, 0.18)
    const openP = THREE.MathUtils.smoothstep(sp, 0.12, 0.46)
    const interiorP = THREE.MathUtils.smoothstep(sp, 0.68, 0.94)

    const journeyP = THREE.MathUtils.smoothstep(sp, 0.0, 0.96)
    cameraPath.getPointAt(journeyP, cameraPoint)
    focusPath.getPointAt(journeyP, focusPoint)
    const perspectiveCamera = camera as THREE.PerspectiveCamera
    const targetFov = THREE.MathUtils.lerp(40, 42, interiorP)
    if (Math.abs(perspectiveCamera.fov - targetFov) > 0.01) {
      perspectiveCamera.fov = targetFov
      perspectiveCamera.updateProjectionMatrix()
    }

    camera.position.copy(cameraPoint)
    camera.lookAt(focusPoint)

    if (rootRef.current) {
      const cursorScale = 1 - alignP * 0.9
      const targetY = pointerRef.current.x * 0.34 * cursorScale + dragState.current.targetYaw * cursorScale
      const targetX = -pointerRef.current.y * 0.2 * cursorScale + dragState.current.targetPitch * cursorScale
      rootRef.current.rotation.y = THREE.MathUtils.lerp(rootRef.current.rotation.y, targetY, smooth)
      rootRef.current.rotation.x = THREE.MathUtils.lerp(rootRef.current.rotation.x, targetX, smooth)
      const responsiveScale = isCompact ? zoomScale * 0.62 : zoomScale
      const s = THREE.MathUtils.lerp(rootRef.current.scale.x, responsiveScale + alignP * 0.1, smooth)
      rootRef.current.scale.setScalar(s)
      rootRef.current.position.y = THREE.MathUtils.lerp(
        rootRef.current.position.y,
        isCompact ? 0.16 * (1 - alignP) : 0,
        smooth
      )
    }

    if (pouchGroupRef.current) {
      pouchGroupRef.current.position.x = THREE.MathUtils.lerp(-0.34, 0.0, alignP)
      pouchGroupRef.current.position.z = THREE.MathUtils.lerp(-0.14, 0.0, alignP)
      pouchGroupRef.current.position.y = THREE.MathUtils.lerp(0.05, 0.0, alignP)
      pouchGroupRef.current.rotation.z = THREE.MathUtils.lerp(-0.19, 0.0, alignP)
      pouchGroupRef.current.rotation.y = THREE.MathUtils.lerp(0.14, 0.0, alignP)
      pouchGroupRef.current.rotation.x = THREE.MathUtils.lerp(0.04, 0.0, openP)
    }

    if (canGroupRef.current) {
      const idlePhase = state.clock.elapsedTime * 0.95
      const idleRoll = Math.sin(idlePhase) * (1 - alignP)
      const canTiltP = THREE.MathUtils.smoothstep(sp, 0.0, 0.28)
      const canMoveP = THREE.MathUtils.smoothstep(sp, 0.02, 0.48)

      canGroupRef.current.position.x = THREE.MathUtils.lerp(0.48, 2.15, canMoveP) + idleRoll * 0.02
      canGroupRef.current.position.y = THREE.MathUtils.lerp(-0.02, -0.04, canMoveP)
      canGroupRef.current.rotation.x = THREE.MathUtils.lerp(0.08, 0.14, canTiltP)
      canGroupRef.current.rotation.z = THREE.MathUtils.lerp(-0.22 - idleRoll * 0.025, 0.0, canTiltP)

      if (canSpinRef.current) {
        canSpinRef.current.rotation.y = idleRoll * 0.18 - canMoveP * 0.18
      }

      const canScale = Math.max(0.001, 1.0 - THREE.MathUtils.smoothstep(sp, 0.34, 0.54))

      // 1) Stay-on pull-tab pops open & depresses the scored drinking flap
      const openCanP = THREE.MathUtils.smoothstep(sp, 0.03, 0.22)
      if (canTabRef.current) {
        const liftUp = THREE.MathUtils.smoothstep(openCanP, 0.0, 0.55)
        const snapBack = THREE.MathUtils.smoothstep(openCanP, 0.55, 1.0)
        canTabRef.current.rotation.x = liftUp * 0.62 - snapBack * 0.52
      }
      if (canScoreTabRef.current) {
        const flapP = THREE.MathUtils.smoothstep(openCanP, 0.18, 0.72)
        canScoreTabRef.current.rotation.x = -flapP * 1.05
        canScoreTabRef.current.position.y = -0.004 - flapP * 0.042
        canScoreTabRef.current.position.z = 0.11 - flapP * 0.02
      }

      // 2) Carbonated juice wells up, overflows the rim, and spills in a cascade
      const spillP = THREE.MathUtils.smoothstep(sp, 0.05, 0.48)
      if (canOverflowRef.current) {
        const swell = Math.sin(Math.min(1, spillP) * Math.PI)
        canOverflowRef.current.visible = swell > 0.02 && canScale > 0.05
        canOverflowRef.current.scale.set(
          0.65 + swell * 0.95,
          0.45 + swell * 0.85,
          0.75 + swell * 1.1
        )
        canOverflowRef.current.position.set(
          0.02 * swell,
          1.06 + swell * 0.028,
          0.14 + swell * 0.045
        )
      }
      if (canFizzRef.current) {
        const posAttr = canFizzRef.current.geometry.attributes.position as THREE.BufferAttribute
        const arr = posAttr.array as Float32Array
        const active = spillP > 0.01 && canScale > 0.05
        canFizzRef.current.visible = active
        if (active) {
          const mat = canFizzRef.current.material as THREE.PointsMaterial
          mat.opacity = Math.sin(Math.min(1, spillP) * Math.PI) * 0.95 * canScale
          for (let i = 0; i < canFizzSeeds.count; i++) {
            const s = canFizzSeeds.seeds[i]
            const t = Math.max(0, (spillP - s.delay) / (1 - s.delay))
            const loopT = t * 1.5
            arr[i * 3] = s.vx * loopT
            arr[i * 3 + 1] = s.vy * loopT - 0.72 * loopT * loopT
            arr[i * 3 + 2] = s.vz * loopT
          }
          posAttr.needsUpdate = true
        }
      }

      canDropSeeds.forEach((d, idx) => {
        const drop = canDropsRef.current[idx]
        if (!drop) return
        const t = Math.max(0, (spillP - d.delay) / (1 - d.delay))
        const active = t > 0.01 && spillP < 0.98 && canScale > 0.05
        drop.visible = active
        if (active) {
          const arcT = t * 1.65
          drop.position.set(
            d.vx * arcT,
            1.06 + d.vy * arcT - 0.95 * arcT * arcT,
            0.14 + d.vz * arcT
          )
          const fadeScale = d.sc * (0.65 + 0.55 * Math.sin(Math.min(1, t) * Math.PI))
          drop.scale.set(
            Math.max(0.001, fadeScale * 0.92),
            Math.max(0.001, fadeScale * 1.35),
            Math.max(0.001, fadeScale * 0.92)
          )
        }
      })

      canGroupRef.current.scale.setScalar(canScale)
      canGroupRef.current.visible = canScale > 0.02
      canMat.uniforms.uFade.value = canScale
    }

    if (peanutsGroupRef.current) {
      peanutsGroupRef.current.position.y = openP * 0.35
      const pScale = Math.max(0.001, 1.0 - THREE.MathUtils.smoothstep(sp, 0.25, 0.55))
      peanutsGroupRef.current.scale.setScalar(pScale)
      peanutsGroupRef.current.visible = pScale > 0.02
    }

    if (chipsGroupRef.current) {
      chipsGroupRef.current.visible = openP > 0.2
      const mouthOpen = THREE.MathUtils.smoothstep(openP, 0.28, 0.88)
      const chipScale = 0.86 + mouthOpen * 0.14
      chipsGroupRef.current.scale.set(
        chipScale,
        chipScale,
        chipScale
      )
      chipsGroupRef.current.position.y = -0.04 * (1 - mouthOpen)
    }

    // Keep the packet convincingly full while it opens. The small route for the
    // camera is made only as the lens reaches the interior, so chips appear to
    // naturally part instead of revealing a permanent empty tunnel.
    for (let i = 0; i < chipItems.length; i++) {
      const chipMesh = chipRefs.current[i]
      const chip = chipItems[i]
      if (!chipMesh || !chip.corridorTarget) continue
      chipMesh.position.set(
        THREE.MathUtils.lerp(chip.pos[0], chip.corridorTarget[0], interiorP),
        chip.pos[1],
        THREE.MathUtils.lerp(chip.pos[2], chip.corridorTarget[2], interiorP)
      )
    }

    if (cavityLightRef.current) {
      cavityLightRef.current.intensity = openP * 1.05
    }

    frontPouchMat.uniforms.uOpenProgress.value = openP
    backPouchMat.uniforms.uOpenProgress.value = openP

    if (innerGlowRef.current) {
      const mat = innerGlowRef.current.material as THREE.MeshBasicMaterial
      mat.opacity = (0.01 + openP * 0.08) * (1 - interiorP * 0.55)
      innerGlowRef.current.scale.set(1.0 + openP * 0.62, 0.7 + openP * 0.42, 1)
      innerGlowRef.current.position.y = 0.58 - interiorP * 0.42
      innerGlowRef.current.rotation.x = -Math.PI / 2
    }

    if (dragState.current.sweepTimer > 0) {
      dragState.current.sweepTimer = Math.max(0, dragState.current.sweepTimer - dt)
      const progress = 1.0 - dragState.current.sweepTimer / 1.4
      const scanY = 1.2 - progress * 2.4
      frontPouchMat.uniforms.uScanY.value = scanY
      backPouchMat.uniforms.uScanY.value = scanY
      canMat.uniforms.uScanY.value = scanY * 0.85
    } else {
      frontPouchMat.uniforms.uScanY.value = -5.0
      backPouchMat.uniforms.uScanY.value = -5.0
      canMat.uniforms.uScanY.value = -5.0
    }

    const hl = hoveredPart === 'pouch' || lockedFocus === 'pouch' ? 1.0 : 0.0
    frontPouchMat.uniforms.uHighlight.value = THREE.MathUtils.lerp(frontPouchMat.uniforms.uHighlight.value, hl, smooth)
    backPouchMat.uniforms.uHighlight.value = THREE.MathUtils.lerp(backPouchMat.uniforms.uHighlight.value, hl, smooth)
    canMat.uniforms.uHighlight.value = THREE.MathUtils.lerp(
      canMat.uniforms.uHighlight.value,
      hoveredPart === 'can' || lockedFocus === 'can' ? 1.0 : 0.0,
      smooth
    )

    const t = state.clock.elapsedTime
    if (particlesRef.current) {
      particlesRef.current.rotation.y = t * (0.08 + openP * 0.12)
      particlesRef.current.position.y = openP * 0.28
      const material = particlesRef.current.material as THREE.PointsMaterial
      material.opacity = 0.22 * (1 - interiorP)
    }
  })

  const activeMode = hoveredPart !== 'none' ? hoveredPart : lockedFocus
  const badgeTitle =
    activeMode === 'peanut'
      ? 'PEANUT FACILITY • TRACE RISK'
      : activeMode === 'wheat'
        ? 'BARLEY / WHEAT • GLUTEN'
        : activeMode === 'pouch'
          ? "LAY'S MAGIC MASALA • MILK TRACE"
          : activeMode === 'can'
            ? 'MONSTER ULTRA • ZERO SUGAR'
            : activeMode === 'sweep'
              ? 'DIAGNOSTIC SCAN COMPLETE'
              : 'UNABLE TO VERIFY'

  const ingredientsDisplay =
    activeMode === 'can' || activeMode === 'wheat'
      ? 'Carbonated Water, Citric Acid, Erythritol, Taurine, Caffeine (160mg)...'
      : activeMode === 'pouch' || activeMode === 'peanut'
        ? 'Potatoes, Palmolein Oil, Onion, Chilli, Milk Solids, Soya...'
        : 'Potatoes, Spices, Milk Solids • Taurine, Caffeine, Zero Sugar...'

  const isWarningMode = activeMode === 'peanut' || activeMode === 'wheat' || activeMode === 'pouch' || activeMode === 'can'

  return (
    <Float speed={1.2} rotationIntensity={0.03} floatIntensity={0.09}>
      <group
        ref={rootRef}
        position={[0, 0.04, 0]}
        scale={0.84}
        onPointerDown={(e) => {
          e.stopPropagation()
          dragState.current.active = true
          dragState.current.lastX = e.clientX
          dragState.current.lastY = e.clientY
        }}
      >
        {/* 1. Real 3D Lay's India's Magic Masala Foil Snack Pouch (Opens Smoothly on Scroll!) */}
        <group
          ref={pouchGroupRef}
          position={[-0.34, 0.05, -0.14]}
          rotation={[0.04, 0.14, -0.19]}
          onPointerOver={(e) => {
            e.stopPropagation()
            setHoveredPart('pouch')
            document.body.style.cursor = 'grab'
          }}
          onPointerOut={() => {
            setHoveredPart('none')
            document.body.style.cursor = 'auto'
          }}
          onClick={(e) => {
            e.stopPropagation()
            dragState.current.sweepTimer = 1.4
            setLockedFocus((prev) => (prev === 'pouch' ? 'none' : 'pouch'))
          }}
        >
          <mesh geometry={frontPouchGeom} material={frontPouchMat} />
          <mesh geometry={backPouchGeom} material={backPouchMat} />

          {/* Soft neutral light reflected by the inner foil. */}
          <pointLight ref={cavityLightRef} position={[0, 1.55, 0.72]} intensity={0} distance={4.5} color="#e9eef6" />

          {/* Glowing Inner Core Light emerging from inside the opening Lay's pouch */}
          <mesh ref={innerGlowRef} position={[0, 0.82, 0.0]} scale={[1.0, 0.7, 1]}>
            <planeGeometry args={[1, 1]} />
            <meshBasicMaterial
              map={auraTex}
              transparent
              opacity={0.01}
              side={THREE.DoubleSide}
              blending={THREE.AdditiveBlending}
              depthWrite={false}
            />
          </mesh>

          {/* Realistic Sculpted Solid 3D Masala Potato Chips Nestled Inside the Bag */}
          <group ref={chipsGroupRef} visible={false}>
            {chipItems.map((chip, idx) => (
              <mesh
                key={idx}
                ref={(mesh) => {
                  chipRefs.current[idx] = mesh
                }}
                geometry={chipGeoms[chip.g]}
                material={chipMats[chip.m]}
                position={chip.pos as [number, number, number]}
                rotation={chip.rot as [number, number, number]}
                scale={chip.sc}
                receiveShadow
              />
            ))}
          </group>

          {/* Subtle Side Allergen Hologram Indicators */}
          <group ref={peanutsGroupRef}>
            <Peanut3D
              geometry={peanutGeom}
              position={[-0.78, -0.68, 0.16]}
              rotation={[0.15, 0.1, -0.7]}
              scale={0.18}
              highlighted={hoveredPart === 'peanut' || lockedFocus === 'pouch'}
              onHover={(a) => setHoveredPart(a ? 'peanut' : 'none')}
              onClick={() => {
                dragState.current.sweepTimer = 1.4
                setLockedFocus('pouch')
              }}
            />
          </group>
        </group>

        {/* 2. Real 3D Monster Energy Zero Ultra 500mL Aluminum Can */}
        <group
          ref={canGroupRef}
          position={[0.48, -0.02, 0.24]}
          rotation={[0.08, -0.14, -0.22]}
          onPointerOver={(e) => {
            e.stopPropagation()
            setHoveredPart('can')
            document.body.style.cursor = 'grab'
          }}
          onPointerOut={() => {
            setHoveredPart('none')
            document.body.style.cursor = 'auto'
          }}
          onClick={(e) => {
            e.stopPropagation()
            dragState.current.sweepTimer = 1.4
            setLockedFocus((prev) => (prev === 'can' ? 'none' : 'can'))
          }}
        >
          <group ref={canSpinRef}>
            {/* Tall slender 500mL silver-white embossed aluminum body */}
            <mesh rotation={[0, Math.PI, 0]} material={canMat}>
              <cylinderGeometry args={[0.365, 0.365, 1.88, 64, 1, true]} />
            </mesh>

            {/* Spun brushed silver aluminum tapered neck shoulder */}
            <mesh position={[0, 0.995, 0]}>
              <cylinderGeometry args={[0.31, 0.365, 0.11, 56]} />
              <meshStandardMaterial color="#e2e8f0" metalness={0.94} roughness={0.18} />
            </mesh>

            {/* Rolled brushed silver double-seam top rim */}
            <mesh position={[0, 1.055, 0]} rotation={[Math.PI / 2, 0, 0]}>
              <torusGeometry args={[0.31, 0.015, 16, 56]} />
              <meshStandardMaterial color="#f8fafc" metalness={0.96} roughness={0.14} />
            </mesh>

            {/* Recessed silver aluminum lid top */}
            <mesh position={[0, 1.05, 0]}>
              <cylinderGeometry args={[0.30, 0.30, 0.016, 56]} />
              <meshStandardMaterial color="#cbd5e1" metalness={0.9} roughness={0.22} />
            </mesh>

            {/* 3D Silver Stay-On Pull-Tab & Scored Drinking Opening */}
            <group position={[0, 1.06, 0.03]}>
              {/* Dark interior hole revealed when scored flap bends inward */}
              <mesh position={[0, -0.007, 0.11]}>
                <cylinderGeometry args={[0.056, 0.056, 0.008, 24]} />
                <meshBasicMaterial color="#05070b" />
              </mesh>
              {/* Rivet */}
              <mesh position={[0, 0.006, -0.025]}>
                <cylinderGeometry args={[0.02, 0.024, 0.014, 16]} />
                <meshStandardMaterial color="#e2e8f0" metalness={0.95} roughness={0.18} />
              </mesh>
              {/* Pivoting pull-tab lever */}
              <group ref={canTabRef} position={[0, 0.008, -0.025]}>
                <mesh position={[0, 0.002, -0.075]} rotation={[Math.PI / 2, 0, 0]}>
                  <torusGeometry args={[0.05, 0.011, 10, 24]} />
                  <meshStandardMaterial color="#f8fafc" metalness={0.96} roughness={0.15} />
                </mesh>
                <mesh position={[0, 0, 0.06]}>
                  <boxGeometry args={[0.064, 0.008, 0.085]} />
                  <meshStandardMaterial color="#e2e8f0" metalness={0.95} roughness={0.18} />
                </mesh>
              </group>
              {/* Scored aluminum flap that bends down into the can */}
              <mesh ref={canScoreTabRef} position={[0, -0.004, 0.11]}>
                <cylinderGeometry args={[0.06, 0.06, 0.008, 24]} />
                <meshStandardMaterial color="#94a3b8" metalness={0.88} roughness={0.28} />
              </mesh>
            </group>

            {/* Overflowing carbonated juice foam dome at the opened mouth */}
            <mesh ref={canOverflowRef} position={[0, 1.06, 0.14]} visible={false}>
              <sphereGeometry args={[0.075, 20, 16]} />
              <meshStandardMaterial
                color="#ecfeff"
                emissive="#bae6fd"
                emissiveIntensity={0.55}
                roughness={0.12}
                metalness={0.1}
                transparent
                opacity={0.92}
              />
            </mesh>

            {/* Carbonated Fizz Mist & Liquid Droplets Spilling from Opened Can */}
            <points ref={canFizzRef} position={[0, 1.06, 0.14]} visible={false}>
              <bufferGeometry>
                <bufferAttribute
                  attach="attributes-position"
                  count={canFizzSeeds.count}
                  array={canFizzSeeds.positions}
                  itemSize={3}
                />
              </bufferGeometry>
              <pointsMaterial
                map={sparkTex}
                color="#f0f9ff"
                size={0.085}
                transparent
                opacity={0}
                blending={THREE.AdditiveBlending}
                depthWrite={false}
                sizeAttenuation
              />
            </points>
            {canDropSeeds.map((_, idx) => (
              <mesh
                key={idx}
                ref={(el) => {
                  canDropsRef.current[idx] = el
                }}
                visible={false}
              >
                <sphereGeometry args={[1, 12, 12]} />
                <meshStandardMaterial
                  color="#e0f2fe"
                  emissive="#bae6fd"
                  emissiveIntensity={0.45}
                  roughness={0.08}
                  metalness={0.15}
                  transparent
                  opacity={0.88}
                />
              </mesh>
            ))}

            {/* Brushed silver aluminum tapered bottom heel */}
            <mesh position={[0, -0.995, 0]}>
              <cylinderGeometry args={[0.365, 0.305, 0.11, 56]} />
              <meshStandardMaterial color="#cbd5e1" metalness={0.94} roughness={0.2} />
            </mesh>
            <mesh position={[0, -1.052, 0]} rotation={[Math.PI / 2, 0, 0]}>
              <torusGeometry args={[0.305, 0.013, 14, 56]} />
              <meshStandardMaterial color="#f1f5f9" metalness={0.96} roughness={0.16} />
            </mesh>
          </group>

          <WheatStalk3D
            position={[-0.44, -0.78, 0.25]}
            rotation={[0.1, -0.1, -0.42]}
            scale={0.34}
            highlighted={hoveredPart === 'wheat' || lockedFocus === 'can'}
            onHover={(a) => setHoveredPart(a ? 'wheat' : 'none')}
            onClick={() => {
              dragState.current.sweepTimer = 1.4
              setLockedFocus('can')
            }}
          />
        </group>

        {/* Subtle Atmospheric Volumetric Backlight Behind Products */}
        <mesh position={[-0.02, -0.05, -0.42]} scale={[2.75, 2.95, 1]}>
          <planeGeometry args={[1, 1]} />
          <meshBasicMaterial
            map={auraTex}
            transparent
            opacity={0.44}
            blending={THREE.AdditiveBlending}
            depthWrite={false}
          />
        </mesh>

        {/* 5. Left Crisp Corner-Bracket Wireframe HUD Reticle (desktop/tablet only) */}
        {!isCompact && (
        <Html position={[-1.36, 0.12, 0.08]} center zIndexRange={[5, 12]} style={{ pointerEvents: 'none' }}>
          <div
            ref={leftHudRef}
            style={{
              position: 'relative',
              width: '134px',
              padding: '8px 10px',
              background: 'rgba(6, 6, 8, 0.65)',
              color: '#cbd5e1',
              fontFamily: 'JetBrains Mono, monospace',
              fontSize: '7.5px',
              lineHeight: 1.45,
              backdropFilter: 'blur(6px)',
            }}
          >
            <span style={{ position: 'absolute', top: 0, left: 0, width: 10, height: 10, borderTop: '1px solid rgba(255,255,255,0.45)', borderLeft: '1px solid rgba(255,255,255,0.45)' }} />
            <span style={{ position: 'absolute', top: 0, right: 0, width: 10, height: 10, borderTop: '1px solid rgba(255,255,255,0.45)', borderRight: '1px solid rgba(255,255,255,0.45)' }} />
            <span style={{ position: 'absolute', bottom: 0, left: 0, width: 10, height: 10, borderBottom: '1px solid rgba(255,255,255,0.45)', borderLeft: '1px solid rgba(255,255,255,0.45)' }} />
            <span style={{ position: 'absolute', bottom: 0, right: 0, width: 10, height: 10, borderBottom: '1px solid rgba(255,255,255,0.45)', borderRight: '1px solid rgba(255,255,255,0.45)' }} />

            <div style={{ display: 'flex', gap: '3px', marginBottom: '4px' }}>
              <span style={{ width: 22, height: 4, border: '1px solid rgba(255,255,255,0.38)' }} />
              <span style={{ width: 32, height: 4, border: '1px solid rgba(255,255,255,0.24)' }} />
            </div>
            <div style={{ color: isWarningMode ? '#ffd280' : '#f1f5f9', fontWeight: 600, letterSpacing: '0.09em', marginBottom: '2px' }}>
              INGREDIENTS
            </div>
            <div style={{ opacity: 0.82 }}>{ingredientsDisplay}</div>
          </div>
        </Html>
        )}

        {/* 6. Right Frosted HUD Status Badge (desktop/tablet only) */}
        {!isCompact && (
        <Html position={[0.82, -0.34, 0.52]} center zIndexRange={[5, 12]} style={{ pointerEvents: 'none' }}>
          <div ref={rightHudRef} style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <div
              style={{
                padding: '6px 12px',
                borderRadius: '4px',
                background: isWarningMode ? 'rgba(46, 22, 4, 0.88)' : 'rgba(18, 18, 22, 0.78)',
                border: isWarningMode ? '1px solid rgba(255, 185, 68, 0.85)' : '1px solid rgba(255, 255, 255, 0.35)',
                backdropFilter: 'blur(8px)',
                color: isWarningMode ? '#ffe3ad' : '#f1f5f9',
                fontFamily: 'Space Grotesk, sans-serif',
                fontSize: '9.5px',
                fontWeight: 500,
                letterSpacing: '0.1em',
                whiteSpace: 'nowrap',
                boxShadow: '0 4px 20px rgba(0,0,0,0.8)',
                transition: 'all 0.2s ease',
              }}
            >
              {badgeTitle}
            </div>
            <span style={{ width: 4, height: 4, background: '#ffffff', borderRadius: '1px', opacity: 0.85 }} />
          </div>
        </Html>
        )}
      </group>
    </Float>
  )
}

export const GuardianCanvas: React.FC<{
  scrollProgressRef: React.MutableRefObject<number>
  paused?: boolean
}> = React.memo(({ scrollProgressRef, paused = false }) => {
  const pointerRef = useRef<PointerState>({ x: 0, y: 0 })

  useEffect(() => {
    const handlePointerMove = (e: PointerEvent) => {
      const nx = (e.clientX / window.innerWidth) * 2 - 1
      const ny = -(e.clientY / window.innerHeight) * 2 + 1
      pointerRef.current = { x: nx, y: ny }
    }
    window.addEventListener('pointermove', handlePointerMove, { passive: true })
    return () => window.removeEventListener('pointermove', handlePointerMove)
  }, [])

  if (USE_SPLINE) {
    return (
      <div style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', backgroundColor: '#000000', zIndex: 1 }}>
        <Suspense fallback={<div style={{ width: '100%', height: '100%', backgroundColor: '#000000' }} />}>
          <Spline scene={SPLINE_SCENE_URL} />
        </Suspense>
      </div>
    )
  }

  return (
    <div style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', backgroundColor: '#000000', zIndex: 1 }}>
      <Canvas
        shadows
        frameloop={paused ? 'never' : 'always'}
        style={{ width: '100%', height: '100%', display: 'block' }}
        dpr={[1, 1.5]}
        camera={{ position: [0, 0.02, 5.15], fov: 40, near: 0.05 }}
        gl={{ antialias: true, toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: 1.14 }}
      >
        <color attach="background" args={['#000000']} />
        <ambientLight intensity={0.44} />
        <Suspense fallback={null}>
          <Environment resolution={256} frames={1}>
            <Lightformer form="rect" intensity={2.6} color="#ffffff" position={[0, 5, 2]} rotation={[Math.PI / 2, 0, 0]} scale={[8, 4, 1]} />
            <Lightformer form="rect" intensity={1.9} color="#fff3dc" position={[-5, 2, 3]} rotation={[0, Math.PI / 2, 0]} scale={[6, 5, 1]} />
            <Lightformer form="rect" intensity={1.5} color="#dbeafe" position={[5, 1, 2]} rotation={[0, -Math.PI / 2, 0]} scale={[5, 5, 1]} />
            <Lightformer form="ring" intensity={1.2} color="#ffd080" position={[0, -4, 1]} rotation={[-Math.PI / 2, 0, 0]} scale={[6, 6, 1]} />
          </Environment>
        </Suspense>
        <directionalLight
          position={[1.4, 4.6, 3.6]}
          intensity={1.65}
          color="#ffffff"
          castShadow
          shadow-mapSize={[1024, 1024]}
          shadow-camera-near={0.5}
          shadow-camera-far={10}
          shadow-camera-left={-1.2}
          shadow-camera-right={1.2}
          shadow-camera-top={1.2}
          shadow-camera-bottom={-1.2}
          shadow-bias={-0.0005}
          shadow-normalBias={0.015}
        />
        <spotLight position={[-4.0, 4.2, 3.8]} angle={0.5} penumbra={0.85} intensity={60} color="#fff5df" />
        <spotLight position={[4.2, 2.4, 2.2]} angle={0.52} penumbra={0.9} intensity={46} color="#ffcf8c" />

        <SnackScannerAssembly pointerRef={pointerRef} scrollProgressRef={scrollProgressRef} />
      </Canvas>
    </div>
  )
})
