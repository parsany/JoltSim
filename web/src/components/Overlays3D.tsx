import React, { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { SceneMetadata, SimFrame } from "../types/protocol";

export interface PerturbArrow {
  active: boolean;
  start: [number, number, number];
  end: [number, number, number];
}

interface Overlays3DProps {
  metadata: SceneMetadata | null;
  latestFrameRef: React.MutableRefObject<SimFrame | null>;
  showContacts: boolean;
  showRays: boolean;
  showFrames: boolean;
  showJointAxes: boolean;
  showInertiaBoxes: boolean;
  showSites: boolean;
  perturbArrowRef: React.MutableRefObject<PerturbArrow>;
}

const MAX_CONTACTS = 512;
const MAX_RAYS = 512;
const MAX_FRAMES = 256;
const MAX_SITES = 128;

export const Overlays3D: React.FC<Overlays3DProps> = ({
  metadata,
  latestFrameRef,
  showContacts,
  showRays,
  showFrames,
  showJointAxes,
  showInertiaBoxes,
  showSites,
  perturbArrowRef,
}) => {
  const contactLinesRef = useRef<THREE.LineSegments | null>(null);
  const rayLinesRef = useRef<THREE.LineSegments | null>(null);
  const frameXRef = useRef<THREE.LineSegments | null>(null);
  const frameYRef = useRef<THREE.LineSegments | null>(null);
  const frameZRef = useRef<THREE.LineSegments | null>(null);
  const jointLinesRef = useRef<THREE.LineSegments | null>(null);
  const siteLinesRef = useRef<THREE.LineSegments | null>(null);
  const perturbLineRef = useRef<THREE.LineSegments | null>(null);
  const inertiaGroupRef = useRef<THREE.Group | null>(null);

  const contactGeo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAX_CONTACTS * 6), 3));
    g.setDrawRange(0, 0);
    return g;
  }, []);

  const rayGeo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAX_RAYS * 6), 3));
    g.setDrawRange(0, 0);
    return g;
  }, []);

  const [frameXGeo, frameYGeo, frameZGeo] = useMemo(() => {
    const mk = () => {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAX_FRAMES * 6), 3));
      g.setDrawRange(0, 0);
      return g;
    };
    return [mk(), mk(), mk()];
  }, []);

  const jointGeo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAX_FRAMES * 6), 3));
    g.setDrawRange(0, 0);
    return g;
  }, []);

  const siteGeo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAX_SITES * 18), 3));
    g.setDrawRange(0, 0);
    return g;
  }, []);

  const perturbGeo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3));
    g.setDrawRange(0, 0);
    return g;
  }, []);

  useEffect(() => {
    return () => {
      contactGeo.dispose();
      rayGeo.dispose();
      frameXGeo.dispose();
      frameYGeo.dispose();
      frameZGeo.dispose();
      jointGeo.dispose();
      siteGeo.dispose();
      perturbGeo.dispose();
    };
  }, [contactGeo, rayGeo, frameXGeo, frameYGeo, frameZGeo, jointGeo, siteGeo, perturbGeo]);

  const tmpPos = useMemo(() => new THREE.Vector3(), []);
  const tmpQuat = useMemo(() => new THREE.Quaternion(), []);
  const tmpVec = useMemo(() => new THREE.Vector3(), []);
  const tmpSitePos = useMemo(() => new THREE.Vector3(), []);

  useFrame(() => {
    const frame = latestFrameRef.current;

    if (frame && showContacts && contactLinesRef.current) {
      const n = Math.min(frame.numContacts, MAX_CONTACTS);
      const attr = contactGeo.getAttribute("position") as THREE.BufferAttribute;
      const arr = attr.array as Float32Array;
      for (let i = 0; i < n; i++) {
        const off = i * 7;
        const px = frame.contacts[off];
        const py = frame.contacts[off + 1];
        const pz = frame.contacts[off + 2];
        const nx = frame.contacts[off + 3];
        const ny = frame.contacts[off + 4];
        const nz = frame.contacts[off + 5];
        const imp = Math.min(0.4, Math.max(0.05, frame.contacts[off + 6] * 0.02));
        arr[i * 6 + 0] = px;
        arr[i * 6 + 1] = py;
        arr[i * 6 + 2] = pz;
        arr[i * 6 + 3] = px + nx * imp;
        arr[i * 6 + 4] = py + ny * imp;
        arr[i * 6 + 5] = pz + nz * imp;
      }
      attr.needsUpdate = true;
      contactGeo.setDrawRange(0, n * 2);
    } else {
      contactGeo.setDrawRange(0, 0);
    }

    if (frame && showRays && rayLinesRef.current) {
      const n = Math.min(frame.numRays, MAX_RAYS);
      const attr = rayGeo.getAttribute("position") as THREE.BufferAttribute;
      const arr = attr.array as Float32Array;
      for (let i = 0; i < n; i++) {
        const off = i * 7;
        arr[i * 6 + 0] = frame.rays[off];
        arr[i * 6 + 1] = frame.rays[off + 1];
        arr[i * 6 + 2] = frame.rays[off + 2];
        arr[i * 6 + 3] = frame.rays[off + 3];
        arr[i * 6 + 4] = frame.rays[off + 4];
        arr[i * 6 + 5] = frame.rays[off + 5];
      }
      attr.needsUpdate = true;
      rayGeo.setDrawRange(0, n * 2);
    } else {
      rayGeo.setDrawRange(0, 0);
    }

    // Body local XYZ frames
    if (frame && metadata && showFrames) {
      const nb = Math.min(metadata.bodies.length, frame.nb, MAX_FRAMES);
      const ax = frameXGeo.getAttribute("position") as THREE.BufferAttribute;
      const ay = frameYGeo.getAttribute("position") as THREE.BufferAttribute;
      const az = frameZGeo.getAttribute("position") as THREE.BufferAttribute;
      const xArr = ax.array as Float32Array;
      const yArr = ay.array as Float32Array;
      const zArr = az.array as Float32Array;
      let count = 0;
      const axisLen = 0.12;
      for (let i = 0; i < nb; i++) {
        if (metadata.bodies[i].name === "ground") continue;
        if (i * 3 + 2 >= frame.bodyPos.length || i * 4 + 3 >= frame.bodyQuat.length) break;
        tmpPos.set(frame.bodyPos[i * 3], frame.bodyPos[i * 3 + 1], frame.bodyPos[i * 3 + 2]);
        tmpQuat.set(
          frame.bodyQuat[i * 4],
          frame.bodyQuat[i * 4 + 1],
          frame.bodyQuat[i * 4 + 2],
          frame.bodyQuat[i * 4 + 3]
        );
        const o = count * 6;
        tmpVec.set(axisLen, 0, 0).applyQuaternion(tmpQuat).add(tmpPos);
        xArr[o] = tmpPos.x; xArr[o + 1] = tmpPos.y; xArr[o + 2] = tmpPos.z;
        xArr[o + 3] = tmpVec.x; xArr[o + 4] = tmpVec.y; xArr[o + 5] = tmpVec.z;

        tmpVec.set(0, axisLen, 0).applyQuaternion(tmpQuat).add(tmpPos);
        yArr[o] = tmpPos.x; yArr[o + 1] = tmpPos.y; yArr[o + 2] = tmpPos.z;
        yArr[o + 3] = tmpVec.x; yArr[o + 4] = tmpVec.y; yArr[o + 5] = tmpVec.z;

        tmpVec.set(0, 0, axisLen).applyQuaternion(tmpQuat).add(tmpPos);
        zArr[o] = tmpPos.x; zArr[o + 1] = tmpPos.y; zArr[o + 2] = tmpPos.z;
        zArr[o + 3] = tmpVec.x; zArr[o + 4] = tmpVec.y; zArr[o + 5] = tmpVec.z;
        count++;
      }
      ax.needsUpdate = true;
      ay.needsUpdate = true;
      az.needsUpdate = true;
      frameXGeo.setDrawRange(0, count * 2);
      frameYGeo.setDrawRange(0, count * 2);
      frameZGeo.setDrawRange(0, count * 2);
    } else {
      frameXGeo.setDrawRange(0, 0);
      frameYGeo.setDrawRange(0, 0);
      frameZGeo.setDrawRange(0, 0);
    }

    // Joint axes (child body Z/X indicator at child origin)
    if (frame && metadata && showJointAxes) {
      const nj = Math.min(metadata.joints.length, MAX_FRAMES);
      const attr = jointGeo.getAttribute("position") as THREE.BufferAttribute;
      const arr = attr.array as Float32Array;
      let count = 0;
      for (let i = 0; i < nj; i++) {
        const b = metadata.joints[i].child_body_idx;
        if (b < 0 || b >= frame.nb || b * 3 + 2 >= frame.bodyPos.length || b * 4 + 3 >= frame.bodyQuat.length) {
          continue;
        }
        tmpPos.set(frame.bodyPos[b * 3], frame.bodyPos[b * 3 + 1], frame.bodyPos[b * 3 + 2]);
        tmpQuat.set(
          frame.bodyQuat[b * 4],
          frame.bodyQuat[b * 4 + 1],
          frame.bodyQuat[b * 4 + 2],
          frame.bodyQuat[b * 4 + 3]
        );
        tmpVec.set(0, 0, 0.16).applyQuaternion(tmpQuat).add(tmpPos);
        arr[count * 6 + 0] = tmpPos.x;
        arr[count * 6 + 1] = tmpPos.y;
        arr[count * 6 + 2] = tmpPos.z;
        arr[count * 6 + 3] = tmpVec.x;
        arr[count * 6 + 4] = tmpVec.y;
        arr[count * 6 + 5] = tmpVec.z;
        count++;
      }
      attr.needsUpdate = true;
      jointGeo.setDrawRange(0, count * 2);
    } else {
      jointGeo.setDrawRange(0, 0);
    }

    // Sites crosshairs
    const sites = metadata?.sites ?? [];
    if (frame && showSites && sites.length > 0) {
      const ns = Math.min(sites.length, MAX_SITES);
      const attr = siteGeo.getAttribute("position") as THREE.BufferAttribute;
      const arr = attr.array as Float32Array;
      const r = 0.05;
      let count = 0;
      for (let i = 0; i < ns; i++) {
        const s = sites[i];
        const b = s.body_idx;
        if (b < 0 || b >= frame.nb || b * 3 + 2 >= frame.bodyPos.length || b * 4 + 3 >= frame.bodyQuat.length) {
          continue;
        }
        tmpPos.set(frame.bodyPos[b * 3], frame.bodyPos[b * 3 + 1], frame.bodyPos[b * 3 + 2]);
        tmpQuat.set(
          frame.bodyQuat[b * 4],
          frame.bodyQuat[b * 4 + 1],
          frame.bodyQuat[b * 4 + 2],
          frame.bodyQuat[b * 4 + 3]
        );
        tmpSitePos.set(s.local_pos[0], s.local_pos[1], s.local_pos[2]).applyQuaternion(tmpQuat).add(tmpPos);
        const o = count * 18;
        arr[o + 0] = tmpSitePos.x - r; arr[o + 1] = tmpSitePos.y; arr[o + 2] = tmpSitePos.z;
        arr[o + 3] = tmpSitePos.x + r; arr[o + 4] = tmpSitePos.y; arr[o + 5] = tmpSitePos.z;
        arr[o + 6] = tmpSitePos.x; arr[o + 7] = tmpSitePos.y - r; arr[o + 8] = tmpSitePos.z;
        arr[o + 9] = tmpSitePos.x; arr[o + 10] = tmpSitePos.y + r; arr[o + 11] = tmpSitePos.z;
        arr[o + 12] = tmpSitePos.x; arr[o + 13] = tmpSitePos.y; arr[o + 14] = tmpSitePos.z - r;
        arr[o + 15] = tmpSitePos.x; arr[o + 16] = tmpSitePos.y; arr[o + 17] = tmpSitePos.z + r;
        count++;
      }
      attr.needsUpdate = true;
      siteGeo.setDrawRange(0, count * 6);
    } else {
      siteGeo.setDrawRange(0, 0);
    }

    // Inertia boxes group sync
    if (frame && metadata && showInertiaBoxes && inertiaGroupRef.current) {
      const children = inertiaGroupRef.current.children;
      for (let i = 0; i < children.length; i++) {
        const bIdx = Number(children[i].userData.bodyIdx);
        if (bIdx < 0 || bIdx >= frame.nb || bIdx * 3 + 2 >= frame.bodyPos.length || bIdx * 4 + 3 >= frame.bodyQuat.length) {
          children[i].visible = false;
          continue;
        }
        children[i].visible = true;
        children[i].position.set(frame.bodyPos[bIdx * 3], frame.bodyPos[bIdx * 3 + 1], frame.bodyPos[bIdx * 3 + 2]);
        children[i].quaternion.set(
          frame.bodyQuat[bIdx * 4],
          frame.bodyQuat[bIdx * 4 + 1],
          frame.bodyQuat[bIdx * 4 + 2],
          frame.bodyQuat[bIdx * 4 + 3]
        );
      }
    }

    // Perturbation arrow
    const pa = perturbArrowRef.current;
    if (pa.active && perturbLineRef.current) {
      const attr = perturbGeo.getAttribute("position") as THREE.BufferAttribute;
      const arr = attr.array as Float32Array;
      arr[0] = pa.start[0]; arr[1] = pa.start[1]; arr[2] = pa.start[2];
      arr[3] = pa.end[0]; arr[4] = pa.end[1]; arr[5] = pa.end[2];
      attr.needsUpdate = true;
      perturbGeo.setDrawRange(0, 2);
    } else {
      perturbGeo.setDrawRange(0, 0);
    }
  });

  const nonGroundBodies = useMemo(
    () => metadata?.bodies.filter((b) => b.name !== "ground" && !b.is_static) ?? [],
    [metadata]
  );

  return (
    <group>
      <lineSegments ref={contactLinesRef} geometry={contactGeo}>
        <lineBasicMaterial color="#FFD600" />
      </lineSegments>
      <lineSegments ref={rayLinesRef} geometry={rayGeo}>
        <lineBasicMaterial color="#4CD964" />
      </lineSegments>
      <lineSegments ref={frameXRef} geometry={frameXGeo}>
        <lineBasicMaterial color="#FF3B30" />
      </lineSegments>
      <lineSegments ref={frameYRef} geometry={frameYGeo}>
        <lineBasicMaterial color="#4CD964" />
      </lineSegments>
      <lineSegments ref={frameZRef} geometry={frameZGeo}>
        <lineBasicMaterial color="#1CB0F6" />
      </lineSegments>
      <lineSegments ref={jointLinesRef} geometry={jointGeo}>
        <lineBasicMaterial color="#5AC8FA" />
      </lineSegments>
      <lineSegments ref={siteLinesRef} geometry={siteGeo}>
        <lineBasicMaterial color="#1CB0F6" />
      </lineSegments>
      <lineSegments ref={perturbLineRef} geometry={perturbGeo}>
        <lineBasicMaterial color="#FFD600" />
      </lineSegments>
      {showInertiaBoxes && (
        <group ref={inertiaGroupRef}>
          {nonGroundBodies.map((b) => {
            const s = Math.min(0.35, Math.max(0.06, Math.cbrt(Math.max(0.05, b.mass)) * 0.1));
            return (
              <mesh key={`ib-${b.body_idx}`} userData={{ bodyIdx: b.body_idx }}>
                <boxGeometry args={[s, s, s]} />
                <meshBasicMaterial color="#B2B5C2" wireframe transparent opacity={0.45} />
              </mesh>
            );
          })}
        </group>
      )}
    </group>
  );
};
