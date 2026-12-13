import React, { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { ConvexGeometry } from "three/examples/jsm/geometries/ConvexGeometry.js";
import { BodyMeta, SceneMetadata, ShapeMeta, SimFrame } from "../types/protocol";

function buildShapeGeometry(shape: ShapeMeta): THREE.BufferGeometry {
  switch (shape.type) {
    case 0: {
      // Box
      const [hx, hy, hz] = shape.half_extents;
      return new THREE.BoxGeometry(hx * 2, hy * 2, hz * 2);
    }
    case 1: {
      // Sphere
      return new THREE.SphereGeometry(shape.radius, 24, 16);
    }
    case 2: {
      // Capsule (Z-aligned in JoltSim)
      const g = new THREE.CapsuleGeometry(shape.radius, shape.half_height * 2, 10, 20);
      g.rotateX(Math.PI / 2);
      return g;
    }
    case 3: {
      // Cylinder (Z-aligned in JoltSim)
      const g = new THREE.CylinderGeometry(shape.radius, shape.radius, shape.half_height * 2, 24);
      g.rotateX(Math.PI / 2);
      return g;
    }
    case 4: {
      // ConvexHull
      if (shape.vertices && shape.vertices.length >= 12) {
        const pts: THREE.Vector3[] = [];
        for (let i = 0; i + 2 < shape.vertices.length; i += 3) {
          pts.push(new THREE.Vector3(shape.vertices[i], shape.vertices[i + 1], shape.vertices[i + 2]));
        }
        if (pts.length >= 4) {
          return new ConvexGeometry(pts);
        }
      }
      return new THREE.BoxGeometry(0.05, 0.05, 0.05);
    }
    case 5: {
      // Mesh
      const g = new THREE.BufferGeometry();
      if (shape.vertices && shape.vertices.length >= 9) {
        g.setAttribute("position", new THREE.Float32BufferAttribute(shape.vertices, 3));
        if (shape.indices && shape.indices.length >= 3) {
          g.setIndex(shape.indices);
        }
        g.computeVertexNormals();
      }
      return g;
    }
    default:
      return new THREE.BoxGeometry(0.1, 0.1, 0.1);
  }
}

function bodyColor(body: BodyMeta, selected: boolean): string {
  if (body.name === "ground") return "#E2E8F0";
  if (selected) return "#0284C7";
  if (body.art_idx >= 0) {
    return body.link_idx % 2 === 0 ? "#F8FAFC" : "#94A3B8";
  }
  return body.is_static ? "#64748B" : "#F59E0B";
}

interface SceneMeshesProps {
  metadata: SceneMetadata;
  latestFrameRef: React.MutableRefObject<SimFrame | null>;
  selectedBodyIdx: number | null;
  onSelectBody: (idx: number) => void;
  onStartPerturb: (idx: number, hitPoint: [number, number, number]) => void;
  showSoftWireframe: boolean;
}

export const SceneMeshes: React.FC<SceneMeshesProps> = ({
  metadata,
  latestFrameRef,
  selectedBodyIdx,
  onSelectBody,
  onStartPerturb,
  showSoftWireframe,
}) => {
  const groupRefs = useRef<(THREE.Group | null)[]>([]);
  const softGeoRefs = useRef<(THREE.BufferGeometry | null)[]>([]);

  const bodyGeometries = useMemo(() => {
    return metadata.bodies.map((b) =>
      b.shapes.map((s) => ({
        geometry: buildShapeGeometry(s),
        localPos: s.local_pos,
        localQuat: s.local_quat,
      }))
    );
  }, [metadata]);

  const softGeometries = useMemo(() => {
    return metadata.soft_bodies.map((sb) => {
      const g = new THREE.BufferGeometry();
      const pos = new Float32Array(sb.num_vertices * 3);
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      g.setIndex(sb.faces);
      return g;
    });
  }, [metadata]);

  useEffect(() => {
    return () => {
      for (const shapes of bodyGeometries) {
        for (const sg of shapes) {
          sg.geometry.dispose();
        }
      }
    };
  }, [bodyGeometries]);

  useEffect(() => {
    return () => {
      for (const g of softGeometries) {
        g.dispose();
      }
    };
  }, [softGeometries]);

  useFrame(() => {
    const frame = latestFrameRef.current;
    if (!frame) return;

    const nb = frame.nb;
    const nEnvs = frame.viewMode === "grid" ? frame.numEnvsStreamed : 1;
    const maxEnvs = metadata.is_vec ? Math.min(metadata.num_envs, 16) : 1;
    const cols = Math.ceil(Math.sqrt(nEnvs));
    const spacing = 2.4;

    // Update rigid bodies (env 0 in single mode, or tiled grid)
    for (let e = 0; e < maxEnvs; e++) {
      const visible = e < nEnvs;
      const ox = nEnvs > 1 ? ((e % cols) - (cols - 1) / 2) * spacing : 0;
      const oy = nEnvs > 1 ? (Math.floor(e / cols) - (Math.ceil(nEnvs / cols) - 1) / 2) * spacing : 0;

      for (let b = 0; b < nb; b++) {
        const refIdx = e * nb + b;
        const grp = groupRefs.current[refIdx];
        if (!grp) continue;
        grp.visible = visible;
        if (!visible) continue;
        const pOff = (e * nb + b) * 3;
        const qOff = (e * nb + b) * 4;
        const isGround = metadata.bodies[b]?.name === "ground";
        grp.position.set(
          frame.bodyPos[pOff] + (isGround ? 0 : ox),
          frame.bodyPos[pOff + 1] + (isGround ? 0 : oy),
          frame.bodyPos[pOff + 2]
        );
        grp.quaternion.set(
          frame.bodyQuat[qOff],
          frame.bodyQuat[qOff + 1],
          frame.bodyQuat[qOff + 2],
          frame.bodyQuat[qOff + 3]
        );
      }
    }

    // Update soft bodies
    let vCursor = 0;
    for (let s = 0; s < metadata.soft_bodies.length; s++) {
      const sb = metadata.soft_bodies[s];
      const geo = softGeoRefs.current[s];
      if (!geo) continue;
      const count = sb.num_vertices * 3;
      if (vCursor + count <= frame.softVerts.length) {
        const attr = geo.getAttribute("position") as THREE.BufferAttribute;
        (attr.array as Float32Array).set(frame.softVerts.subarray(vCursor, vCursor + count));
        attr.needsUpdate = true;
        geo.computeVertexNormals();
      }
      vCursor += count;
    }
  });

  const maxEnvs = metadata.is_vec ? Math.min(metadata.num_envs, 16) : 1;

  return (
    <group>
      {Array.from({ length: maxEnvs }).map((_, envIdx) =>
        metadata.bodies.map((body, bIdx) => {
          if (envIdx > 0 && body.name === "ground") return null;
          const refIdx = envIdx * metadata.nb + bIdx;
          const isGround = body.name === "ground";
          const color = bodyColor(body, selectedBodyIdx === bIdx && envIdx === 0);
          return (
            <group
              key={`${envIdx}-${bIdx}`}
              ref={(el) => {
                groupRefs.current[refIdx] = el;
              }}
              onClick={(e) => {
                e.stopPropagation();
                onSelectBody(bIdx);
              }}
              onPointerDown={(e) => {
                if (e.shiftKey && !body.is_static && envIdx === 0) {
                  e.stopPropagation();
                  onStartPerturb(bIdx, [e.point.x, e.point.y, e.point.z]);
                }
              }}
            >
              {bodyGeometries[bIdx]?.map((sg, sIdx) => (
                <mesh
                  key={sIdx}
                  geometry={sg.geometry}
                  position={sg.localPos}
                  quaternion={sg.localQuat}
                  castShadow={!isGround}
                  receiveShadow
                >
                  <meshStandardMaterial
                    color={color}
                    roughness={isGround ? 0.9 : 0.45}
                    metalness={isGround ? 0.05 : 0.25}
                  />
                </mesh>
              ))}
            </group>
          );
        })
      )}

      {metadata.soft_bodies.map((sb, sIdx) => (
        <mesh
          key={`sb-${sb.sb_idx}`}
          geometry={softGeometries[sIdx]}
          ref={(el) => {
            softGeoRefs.current[sIdx] = el ? el.geometry : null;
          }}
          castShadow
          receiveShadow
        >
          <meshStandardMaterial
            color="#38bdf8"
            roughness={0.5}
            metalness={0.1}
            side={THREE.DoubleSide}
            wireframe={showSoftWireframe}
          />
        </mesh>
      ))}
    </group>
  );
};
