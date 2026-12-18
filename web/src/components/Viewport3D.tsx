import React, { useEffect, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Grid, OrbitControls, TransformControls } from "@react-three/drei";
import * as THREE from "three";
import { SceneMetadata, SimFrame } from "../types/protocol";
import { SceneMeshes } from "./SceneMeshes";
import { Overlays3D, PerturbArrow } from "./Overlays3D";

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

interface PerturbControllerProps {
  metadata: SceneMetadata | null;
  latestFrameRef: React.MutableRefObject<SimFrame | null>;
  dragRef: React.MutableRefObject<{
    active: boolean;
    bodyIdx: number;
    hitPoint: THREE.Vector3;
    plane: THREE.Plane;
  }>;
  perturbArrowRef: React.MutableRefObject<PerturbArrow>;
  onApplyForce: (bodyIdx: number, force: [number, number, number], pos: [number, number, number]) => void;
  onEndDrag: () => void;
}

const PerturbController: React.FC<PerturbControllerProps> = ({
  metadata,
  latestFrameRef,
  dragRef,
  perturbArrowRef,
  onApplyForce,
  onEndDrag,
}) => {
  const { camera, gl } = useThree();
  const targetRef = useRef(new THREE.Vector3());
  const prevPosRef = useRef(new THREE.Vector3());
  const velRef = useRef(new THREE.Vector3());
  const lastFrameIdRef = useRef<number>(-1);
  const lastSimTimeRef = useRef<number>(0);
  const hasTargetRef = useRef(false);

  useEffect(() => {
    const dom = gl.domElement;
    const raycaster = new THREE.Raycaster();
    const ndc = new THREE.Vector2();
    const hit = new THREE.Vector3();

    const onMove = (ev: PointerEvent) => {
      const d = dragRef.current;
      if (!d.active) return;
      const rect = dom.getBoundingClientRect();
      ndc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      ndc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(ndc, camera);
      if (raycaster.ray.intersectPlane(d.plane, hit)) {
        hit.z = Math.max(0.02, hit.z);
        if (!hasTargetRef.current) {
          prevPosRef.current.copy(d.hitPoint);
          hasTargetRef.current = true;
        }
        targetRef.current.copy(hit);
      }
    };

    const onUp = () => {
      if (dragRef.current.active) {
        dragRef.current.active = false;
        hasTargetRef.current = false;
        perturbArrowRef.current.active = false;
        onEndDrag();
      }
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [camera, gl, dragRef, perturbArrowRef, onEndDrag]);

  useFrame(() => {
    const d = dragRef.current;
    if (!d.active) {
      hasTargetRef.current = false;
      lastFrameIdRef.current = -1;
      velRef.current.set(0, 0, 0);
      return;
    }
    const target = hasTargetRef.current ? targetRef.current : d.hitPoint;
    const frame = latestFrameRef.current;
    const curPos =
      frame && d.bodyIdx * 3 + 2 < frame.bodyPos.length
        ? new THREE.Vector3(
            frame.bodyPos[d.bodyIdx * 3],
            frame.bodyPos[d.bodyIdx * 3 + 1],
            frame.bodyPos[d.bodyIdx * 3 + 2]
          )
        : d.hitPoint.clone();

    if (!hasTargetRef.current) {
      prevPosRef.current.copy(curPos);
      targetRef.current.copy(d.hitPoint);
      hasTargetRef.current = true;
      lastFrameIdRef.current = frame ? frame.frameId : -1;
      lastSimTimeRef.current = frame ? frame.simTime : 0;
      velRef.current.set(0, 0, 0);
    }

    // Only update velocity estimate and send force when a new simulation frame arrives
    if (!frame || frame.frameId === lastFrameIdRef.current) {
      perturbArrowRef.current = {
        active: true,
        start: [curPos.x, curPos.y, curPos.z],
        end: [target.x, target.y, target.z],
      };
      return;
    }

    const simDt = Math.max(frame.simTime - lastSimTimeRef.current, 1.0 / 120.0);
    velRef.current.copy(curPos).sub(prevPosRef.current).divideScalar(simDt);
    prevPosRef.current.copy(curPos);
    lastFrameIdRef.current = frame.frameId;
    lastSimTimeRef.current = frame.simTime;

    const mass = Math.max(0.05, metadata?.bodies[d.bodyIdx]?.mass ?? 1.0);
    const delta = target.clone().sub(curPos);
    const k = 18.0 * mass;
    const c = 6.0 * mass;
    const maxF = 25.0 * mass;
    const f = delta.multiplyScalar(k).sub(velRef.current.clone().multiplyScalar(c));
    if (f.length() > maxF) f.setLength(maxF);

    onApplyForce(d.bodyIdx, [f.x, f.y, f.z], [curPos.x, curPos.y, curPos.z]);
    perturbArrowRef.current = {
      active: true,
      start: [curPos.x, curPos.y, curPos.z],
      end: [target.x, target.y, target.z],
    };
  });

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
  showFrames: boolean;
  showJointAxes: boolean;
  showInertiaBoxes: boolean;
  showSites: boolean;
  ikEnabled: boolean;
  ikLinkIdx: number;
  onSolveIK: (artIdx: number, linkIdx: number, pos: [number, number, number]) => void;
  onApplyForce: (bodyIdx: number, force: [number, number, number], pos: [number, number, number]) => void;
  preset: CameraPreset;
  presetNonce: number;
  canvasRef: React.MutableRefObject<HTMLCanvasElement | null>;
  theme: "dark" | "light";
}

export const Viewport3D: React.FC<Viewport3DProps> = ({
  metadata,
  latestFrameRef,
  selectedBodyIdx,
  onSelectBody,
  showContacts,
  showRays,
  showSoftWireframe,
  showFrames,
  showJointAxes,
  showInertiaBoxes,
  showSites,
  ikEnabled,
  ikLinkIdx,
  onSolveIK,
  onApplyForce,
  preset,
  presetNonce,
  canvasRef,
  theme,
}) => {
  const ikTargetRef = useRef<THREE.Mesh | null>(null);
  const [orbitEnabled, setOrbitEnabled] = useState(true);
  const camRef = useRef<THREE.Camera | null>(null);
  const dragRef = useRef({
    active: false,
    bodyIdx: 0,
    hitPoint: new THREE.Vector3(),
    plane: new THREE.Plane(),
  });
  const perturbArrowRef = useRef<PerturbArrow>({
    active: false,
    start: [0, 0, 0],
    end: [0, 0, 0],
  });

  useEffect(() => {
    if (!ikEnabled) {
      setOrbitEnabled(true);
    }
  }, [ikEnabled]);

  const handleStartPerturb = (bodyIdx: number, hit: [number, number, number]) => {
    const cam = camRef.current;
    if (!cam) return;
    const normal = new THREE.Vector3();
    cam.getWorldDirection(normal).negate();
    const hp = new THREE.Vector3(hit[0], hit[1], hit[2]);
    dragRef.current = {
      active: true,
      bodyIdx,
      hitPoint: hp,
      plane: new THREE.Plane().setFromNormalAndCoplanarPoint(normal, hp),
    };
    perturbArrowRef.current = { active: true, start: hit, end: hit };
    setOrbitEnabled(false);
  };

  return (
    <div className="relative w-full h-full bg-[var(--background)]">
      <Canvas
        shadows
        camera={{ position: [2.2, -2.2, 1.6], fov: 45, up: [0, 0, 1], near: 0.02, far: 200 }}
        onCreated={({ gl, camera }) => {
          canvasRef.current = gl.domElement;
          camRef.current = camera;
        }}
        onPointerMissed={() => onSelectBody(null)}
      >
        <color attach="background" args={[theme === "light" ? "#F1F5F9" : "#182234"]} />
        <fog attach="fog" args={[theme === "light" ? "#F1F5F9" : "#182234", theme === "light" ? 9 : 8, theme === "light" ? 24 : 22]} />
        <ambientLight intensity={0.55} />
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
        <hemisphereLight args={["#FFFFFF", "#CBD5E1", 0.55]} />

        <Grid
          rotation={[Math.PI / 2, 0, 0]}
          position={[0, 0, 0.001]}
          args={[20, 20]}
          cellSize={0.5}
          cellThickness={0.6}
          cellColor="#CBD5E1"
          sectionSize={2}
          sectionThickness={1.2}
          sectionColor={theme === "light" ? "#94A3B8" : "#64748B"}
          fadeDistance={22}
        />

        <CameraController preset={preset} presetNonce={presetNonce} />
        <OrbitControls makeDefault enabled={orbitEnabled} target={[0, 0, 0.4]} />
        <PerturbController
          metadata={metadata}
          latestFrameRef={latestFrameRef}
          dragRef={dragRef}
          perturbArrowRef={perturbArrowRef}
          onApplyForce={onApplyForce}
          onEndDrag={() => setOrbitEnabled(true)}
        />

        {metadata && (
          <SceneMeshes
            metadata={metadata}
            latestFrameRef={latestFrameRef}
            selectedBodyIdx={selectedBodyIdx}
            onSelectBody={onSelectBody}
            onStartPerturb={handleStartPerturb}
            showSoftWireframe={showSoftWireframe}
          />
        )}

        <Overlays3D
          metadata={metadata}
          latestFrameRef={latestFrameRef}
          showContacts={showContacts}
          showRays={showRays}
          showFrames={showFrames}
          showJointAxes={showJointAxes}
          showInertiaBoxes={showInertiaBoxes}
          showSites={showSites}
          perturbArrowRef={perturbArrowRef}
        />

        {ikEnabled && (
          <TransformControls
            mode="translate"
            onMouseDown={() => setOrbitEnabled(false)}
            onMouseUp={() => setOrbitEnabled(true)}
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
