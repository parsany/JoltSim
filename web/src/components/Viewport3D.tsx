import React, { useEffect, useRef } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import { Grid, OrbitControls, TransformControls } from "@react-three/drei";
import * as THREE from "three";
import { SceneMetadata, SimFrame } from "../types/protocol";
import { SceneMeshes } from "./SceneMeshes";
import { Overlays3D } from "./Overlays3D";

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

export type CameraPreset = "persp" | "top" | "front" | "side";

interface CameraControllerProps {
  preset: CameraPreset;
  presetNonce: number;
}

const CameraController: React.FC<CameraControllerProps> = ({ preset, presetNonce }) => {
  const { camera } = useThree();
  useEffect(() => {
    if (preset === "persp") camera.position.set(2.2, -2.2, 1.6);
    else if (preset === "top") camera.position.set(0, -0.01, 4.0);
    else if (preset === "front") camera.position.set(0, -3.2, 0.9);
    else if (preset === "side") camera.position.set(3.2, 0, 0.9);
    camera.lookAt(0, 0, 0.4);
    camera.updateProjectionMatrix();
  }, [preset, presetNonce, camera]);
  return null;
};

interface Viewport3DProps {
  metadata: SceneMetadata | null;
  latestFrameRef: React.MutableRefObject<SimFrame | null>;
  selectedBodyIdx: number | null;
  onSelectBody: (idx: number | null) => void;
  showContacts: boolean;
  showRays: boolean;
  showSoftWireframe: boolean;
  ikEnabled: boolean;
  ikLinkIdx: number;
  onSolveIK: (artIdx: number, linkIdx: number, pos: [number, number, number]) => void;
  preset: CameraPreset;
  presetNonce: number;
  canvasRef: React.MutableRefObject<HTMLCanvasElement | null>;
}

export const Viewport3D: React.FC<Viewport3DProps> = ({
  metadata,
  latestFrameRef,
  selectedBodyIdx,
  onSelectBody,
  showContacts,
  showRays,
  showSoftWireframe,
  ikEnabled,
  ikLinkIdx,
  onSolveIK,
  preset,
  presetNonce,
  canvasRef,
}) => {
  const ikTargetRef = useRef<THREE.Mesh | null>(null);

  return (
    <div className="relative w-full h-full bg-[var(--background)]">
      <Canvas
        shadows
        camera={{ position: [2.2, -2.2, 1.6], fov: 45, up: [0, 0, 1], near: 0.02, far: 200 }}
        onCreated={({ gl }) => {
          canvasRef.current = gl.domElement;
        }}
        onPointerMissed={() => onSelectBody(null)}
      >
        <color attach="background" args={["#181A20"]} />
        <ambientLight intensity={0.45} />
        <directionalLight
          position={[4, -4, 7]}
          intensity={1.3}
          castShadow
          shadow-mapSize-width={2048}
          shadow-mapSize-height={2048}
          shadow-camera-near={0.5}
          shadow-camera-far={25}
          shadow-camera-left={-4}
          shadow-camera-right={4}
          shadow-camera-top={4}
          shadow-camera-bottom={-4}
        />
        <hemisphereLight args={["#93c5fd", "#1e293b", 0.35]} />

        <Grid
          rotation={[Math.PI / 2, 0, 0]}
          position={[0, 0, 0.001]}
          args={[20, 20]}
          cellSize={0.5}
          cellThickness={0.6}
          cellColor="#23253A"
          sectionSize={2}
          sectionThickness={1.2}
          sectionColor="#3A3D4D"
          fadeDistance={18}
        />

        <CameraController preset={preset} presetNonce={presetNonce} />
        <OrbitControls makeDefault target={[0, 0, 0.4]} />

        {metadata && (
          <SceneMeshes
            metadata={metadata}
            latestFrameRef={latestFrameRef}
            selectedBodyIdx={selectedBodyIdx}
            onSelectBody={onSelectBody}
            showSoftWireframe={showSoftWireframe}
          />
        )}

        <Overlays3D
          latestFrameRef={latestFrameRef}
          showContacts={showContacts}
          showRays={showRays}
        />

        {ikEnabled && (
          <TransformControls
            mode="translate"
            onObjectChange={() => {
              if (ikTargetRef.current) {
                const p = ikTargetRef.current.position;
                onSolveIK(0, ikLinkIdx, [p.x, p.y, p.z]);
              }
            }}
          >
            <mesh ref={ikTargetRef} position={[0.45, 0.0, 0.55]}>
              <sphereGeometry args={[0.04, 16, 16]} />
              <meshStandardMaterial color="#1CB0F6" emissive="#1CB0F6" emissiveIntensity={0.4} />
            </mesh>
          </TransformControls>
        )}
      </Canvas>
    </div>
  );
};
