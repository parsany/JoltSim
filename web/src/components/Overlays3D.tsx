import React, { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { SimFrame } from "../types/protocol";

interface Overlays3DProps {
  latestFrameRef: React.MutableRefObject<SimFrame | null>;
  showContacts: boolean;
  showRays: boolean;
}

const MAX_CONTACTS = 512;
const MAX_RAYS = 512;

export const Overlays3D: React.FC<Overlays3DProps> = ({
  latestFrameRef,
  showContacts,
  showRays,
}) => {
  const contactLinesRef = useRef<THREE.LineSegments | null>(null);
  const rayLinesRef = useRef<THREE.LineSegments | null>(null);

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

  useFrame(() => {
    const frame = latestFrameRef.current;
    if (!frame) return;

    if (showContacts && contactLinesRef.current) {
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

    if (showRays && rayLinesRef.current) {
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
  });

  return (
    <group>
      <lineSegments ref={contactLinesRef} geometry={contactGeo}>
        <lineBasicMaterial color="#ef4444" />
      </lineSegments>
      <lineSegments ref={rayLinesRef} geometry={rayGeo}>
        <lineBasicMaterial color="#22c55e" />
      </lineSegments>
    </group>
  );
};
