
import React, { useMemo, useRef } from "react";
import * as THREE from "three";
import { Canvas, useFrame } from "@react-three/fiber";
import "./App.css";

// Create a curved turbine blade
function TurbineBlade() {
  const bladeRef = useRef();

  const geometry = useMemo(() => {
    const vertices = [];
    const indices = [];

    const sections = 30;
    const points = 42;

    for (let i = 0; i <= sections; i++) {
      const t = i / sections;

      const height = t * 4;
      const chord = 1.25 - t * 0.75;
      const sweep = t * 0.65;
      const twist = t * 0.45;

      const profile = [];

      // Upper airfoil surface
      for (let j = 0; j <= points / 2; j++) {
        const x = j / (points / 2);

        const thickness =
          0.12 *
          (0.2969 * Math.sqrt(x)
          - 0.1260 * x
          - 0.3516 * x ** 2
          + 0.2843 * x ** 3
          - 0.1015 * x ** 4);

        profile.push([x, thickness]);
      }

      // Lower airfoil surface
      for (let j = points / 2; j >= 0; j--) {
        const x = j / (points / 2);

        const thickness =
          0.12 *
          (0.2969 * Math.sqrt(x)
          - 0.1260 * x
          - 0.3516 * x ** 2
          + 0.2843 * x ** 3
          - 0.1015 * x ** 4);

        profile.push([x, -thickness]);
      }

      profile.forEach(([x, z]) => {
        const localX = (x - 0.5) * chord;
        const localZ = z * chord * 3;

        const rotatedX =
          localX * Math.cos(twist) +
          localZ * Math.sin(twist);

        const rotatedZ =
          -localX * Math.sin(twist) +
          localZ * Math.cos(twist);

        vertices.push(
          rotatedX + sweep,
          height,
          rotatedZ
        );
      });
    }

    const ringSize = points + 2;

    for (let i = 0; i < sections; i++) {
      for (let j = 0; j < ringSize - 1; j++) {
        const a = i * ringSize + j;
        const b = a + ringSize;

        indices.push(a, b, a + 1);
        indices.push(b, b + 1, a + 1);
      }

      const a = i * ringSize + ringSize - 1;
      const b = (i + 1) * ringSize + ringSize - 1;

      indices.push(a, b, i * ringSize);
      indices.push(b, (i + 1) * ringSize, i * ringSize);
    }

    const geo = new THREE.BufferGeometry();

    geo.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(vertices, 3)
    );

    geo.setIndex(indices);
    geo.computeVertexNormals();

    return geo;
  }, []);

  // Slowly rotate the blade
  useFrame((state, delta) => {
    if (bladeRef.current) {
      bladeRef.current.rotation.y += delta * 0.3;
    }
  });

  return (
    <mesh
      ref={bladeRef}
      geometry={geometry}
      castShadow
      receiveShadow
    >
      <meshStandardMaterial
        color="#bfc8d2"
        metalness={0.9}
        roughness={0.22}
        side={THREE.DoubleSide}
      />
    </mesh>
  );
}

// Main application
function App() {
  return (
    <div className="app">

      <h1>AEROTWIN PROJECT</h1>

      <h2>3D Turbine Blade Visualization</h2>

      <div className="viewer">

        <Canvas
          camera={{
            position: [5, 2.5, 7],
            fov: 45
          }}
          shadows
        >
          <ambientLight intensity={0.7} />

          <directionalLight
            position={[5, 8, 5]}
            intensity={2}
            castShadow
          />

          <pointLight
            position={[-5, 2, -5]}
            intensity={1}
          />

          <TurbineBlade />

          <gridHelper
            args={[12, 12, "#444444", "#222222"]}
          />

        </Canvas>

      </div>

      <p>Interactive 3D Turbine Blade Model</p>

    </div>
  );
}

export default App;
