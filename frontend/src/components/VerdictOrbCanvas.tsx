import React, { useMemo, useRef } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import * as THREE from 'three'

export type VerdictState = 'POTENTIAL_ALLERGEN_DETECTED' | 'NO_MATCH_IN_EXTRACTED_TEXT' | 'UNABLE_TO_VERIFY'

function createGlassCoreMaterial(baseColorHex: string, rimColorHex: string): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    uniforms: {
      uBaseColor: { value: new THREE.Color(baseColorHex) },
      uRimColor: { value: new THREE.Color(rimColorHex) },
      uTime: { value: 0 },
      uPulse: { value: 0 },
    },
    vertexShader: `
      varying vec3 vNormal;
      varying vec3 vViewDir;
      void main() {
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vNormal = normalize(normalMatrix * normal);
        vViewDir = normalize(-mvPos.xyz);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      uniform vec3 uBaseColor;
      uniform vec3 uRimColor;
      uniform float uTime;
      uniform float uPulse;
      varying vec3 vNormal;
      varying vec3 vViewDir;
      void main() {
        vec3 N = normalize(vNormal);
        vec3 V = normalize(vViewDir);
        vec3 L = normalize(vec3(0.55, 0.78, 0.65));
        vec3 H = normalize(L + V);

        float fresnel = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 2.8);
        float diffuse = clamp(dot(N, L), 0.0, 1.0);
        float spec = pow(clamp(dot(N, H), 0.0, 1.0), 42.0);
        float breathe = 1.0 + sin(uTime * 2.8) * 0.16 * uPulse;

        vec3 obsidian = mix(vec3(0.03, 0.03, 0.045), uBaseColor * 0.65, diffuse * 0.6 + 0.25);
        vec3 rimGlow = uRimColor * fresnel * 1.15 * breathe;
        vec3 highlight = vec3(1.0) * spec * 0.32;

        vec3 col = obsidian + rimGlow + highlight;
        float alpha = clamp(0.84 + fresnel * 0.16, 0.0, 1.0);
        gl_FragColor = vec4(col, alpha);
      }
    `,
  })
}

function PrecisionVerdictArtifact({ verdict }: { verdict: VerdictState }) {
  const groupRef = useRef<THREE.Group>(null)
  const outerRingRef = useRef<THREE.Mesh>(null)
  const innerRingRef = useRef<THREE.Mesh>(null)
  const glitchWireRef = useRef<THREE.Mesh>(null)

  const dangerMat = useMemo(() => createGlassCoreMaterial('#2A0C04', '#F97316'), [])
  const safeMat = useMemo(() => createGlassCoreMaterial('#05231B', '#34D399'), [])
  const uncertainMat = useMemo(() => createGlassCoreMaterial('#261804', '#FBBF24'), [])

  const activeMat =
    verdict === 'POTENTIAL_ALLERGEN_DETECTED'
      ? dangerMat
      : verdict === 'NO_MATCH_IN_EXTRACTED_TEXT'
        ? safeMat
        : uncertainMat

  useFrame((state, delta) => {
    const t = state.clock.elapsedTime
    activeMat.uniforms.uTime.value = t
    activeMat.uniforms.uPulse.value = verdict === 'POTENTIAL_ALLERGEN_DETECTED' ? 1.0 : 0.15

    if (groupRef.current) {
      if (verdict === 'UNABLE_TO_VERIFY') {
        const microJitter = Math.sin(t * 24.0) > 0.88 ? Math.sin(t * 89.0) * 0.045 : 0.0
        groupRef.current.position.set(microJitter, Math.sin(t * 1.6) * 0.025, 0)
        groupRef.current.rotation.y += delta * 0.5
        groupRef.current.rotation.x = Math.sin(t * 1.9) * 0.15
        groupRef.current.scale.setScalar(1.0)
      } else if (verdict === 'POTENTIAL_ALLERGEN_DETECTED') {
        const pulse = 1.0 + Math.pow(Math.max(0, Math.sin(t * 3.0)), 4.0) * 0.045
        groupRef.current.scale.setScalar(pulse)
        groupRef.current.position.set(0, Math.sin(t * 1.2) * 0.02, 0)
        groupRef.current.rotation.y += delta * 0.35
      } else {
        groupRef.current.scale.setScalar(1.0)
        groupRef.current.position.set(0, Math.sin(t * 1.0) * 0.02, 0)
        groupRef.current.rotation.y += delta * 0.25
      }
    }

    if (outerRingRef.current) {
      outerRingRef.current.rotation.z += delta * (verdict === 'NO_MATCH_IN_EXTRACTED_TEXT' ? 0.28 : 0.6)
      outerRingRef.current.rotation.x = Math.PI / 2.25 + Math.sin(t * 0.9) * 0.12
    }

    if (innerRingRef.current) {
      innerRingRef.current.rotation.z -= delta * 0.4
      innerRingRef.current.rotation.y = Math.cos(t * 0.8) * 0.35
    }

    if (glitchWireRef.current && verdict === 'UNABLE_TO_VERIFY') {
      glitchWireRef.current.rotation.y -= delta * 0.9
      glitchWireRef.current.rotation.z += delta * 0.55
    }
  })

  const accentHex =
    verdict === 'POTENTIAL_ALLERGEN_DETECTED'
      ? '#F97316'
      : verdict === 'NO_MATCH_IN_EXTRACTED_TEXT'
        ? '#34D399'
        : '#FBBF24'

  return (
    <group ref={groupRef}>
      {verdict === 'UNABLE_TO_VERIFY' ? (
        <>
          <mesh material={uncertainMat}>
            <icosahedronGeometry args={[0.72, 1]} />
          </mesh>
          <mesh ref={glitchWireRef} scale={1.15}>
            <icosahedronGeometry args={[0.72, 0]} />
            <meshBasicMaterial color="#FBBF24" wireframe transparent opacity={0.48} />
          </mesh>
        </>
      ) : (
        <mesh material={activeMat}>
          <sphereGeometry args={[0.76, 56, 56]} />
        </mesh>
      )}

      {/* Primary precision brushed gimbal ring */}
      <mesh ref={outerRingRef}>
        <torusGeometry args={[1.12, 0.011, 20, 120]} />
        <meshBasicMaterial color={accentHex} transparent opacity={0.78} />
      </mesh>

      {/* Subtle secondary hair-thin equatorial ring */}
      <mesh ref={innerRingRef} rotation={[Math.PI / 3.2, 0.4, 0]}>
        <torusGeometry args={[0.96, 0.006, 16, 96]} />
        <meshBasicMaterial color="#FFFFFF" transparent opacity={0.18} />
      </mesh>
    </group>
  )
}

export const VerdictOrbCanvas: React.FC<{ verdict: VerdictState }> = ({ verdict }) => {
  const glowColor =
    verdict === 'POTENTIAL_ALLERGEN_DETECTED'
      ? 'rgba(249, 115, 22, 0.14)'
      : verdict === 'NO_MATCH_IN_EXTRACTED_TEXT'
        ? 'rgba(52, 211, 153, 0.12)'
        : 'rgba(251, 191, 36, 0.12)'

  return (
    <div className="w-full h-40 relative flex items-center justify-center">
      {/* Subtle architectural radial glow behind floating 3D core — no harsh inner border */}
      <div
        className="absolute inset-0 pointer-events-none transition-all duration-700"
        style={{
          background: `radial-gradient(circle at 50% 50%, ${glowColor} 0%, transparent 66%)`,
        }}
      />
      <Canvas camera={{ position: [0, 0, 3.15], fov: 38 }} dpr={[1, 2]} gl={{ alpha: true, antialias: true }}>
        <ambientLight intensity={0.45} />
        <directionalLight position={[2.5, 3, 2.5]} intensity={1.8} color="#FFFFFF" />
        <pointLight
          position={[-2, -1.5, 2]}
          intensity={8}
          color={
            verdict === 'POTENTIAL_ALLERGEN_DETECTED'
              ? '#F97316'
              : verdict === 'NO_MATCH_IN_EXTRACTED_TEXT'
                ? '#34D399'
                : '#FBBF24'
          }
        />
        <PrecisionVerdictArtifact verdict={verdict} />
      </Canvas>
    </div>
  )
}
