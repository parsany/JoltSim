export interface ShapeMeta {
  type: number; // 0=Box, 1=Sphere, 2=Capsule, 3=Cylinder, 4=ConvexHull, 5=Mesh
  half_extents: [number, number, number];
  radius: number;
  half_height: number;
  local_pos: [number, number, number];
  local_quat: [number, number, number, number];
  vertices?: number[];
  indices?: number[];
}

export interface BodyMeta {
  body_idx: number;
  name: string;
  mass: number;
  is_static: boolean;
  art_idx: number;
  link_idx: number;
  shapes: ShapeMeta[];
}

export interface JointMeta {
  art_idx: number;
  joint_idx: number;
  name: string;
  type: number;
  parent_body_idx: number;
  child_body_idx: number;
  lower_limit: number;
  upper_limit: number;
  is_actuated: boolean;
  ctrl_offset: number;
  qpos_offset: number;
}

export interface SoftBodyMeta {
  sb_idx: number;
  name: string;
  num_vertices: number;
  num_faces: number;
  faces: number[];
}

export interface SiteMeta {
  site_idx: number;
  name: string;
  body_idx: number;
  local_pos: [number, number, number];
  local_quat: [number, number, number, number];
}

export interface SceneMetadata {
  type: "scene_metadata";
  title: string;
  is_vec: boolean;
  num_envs: number;
  nb: number;
  nq: number;
  nu: number;
  bodies: BodyMeta[];
  joints: JointMeta[];
  soft_bodies: SoftBodyMeta[];
  sites?: SiteMeta[];
}

export interface SimFrame {
  frameId: number;
  simTime: number;
  sps: number;
  maxJointErrorMm: number;
  paused: boolean;
  viewMode: "single" | "grid";
  numEnvsStreamed: number;
  nb: number;
  nu: number;
  numContacts: number;
  numRays: number;
  numSoftVerts: number;
  bodyPos: Float32Array;
  bodyQuat: Float32Array;
  qpos: Float32Array;
  qfrc: Float32Array;
  ctrl: Float32Array;
  contacts: Float32Array;
  rays: Float32Array;
  softVerts: Float32Array;
}

export function parseBinaryFrame(buffer: ArrayBuffer): SimFrame | null {
  if (buffer.byteLength < 48) return null;
  const view = new DataView(buffer);
  const magic =
    String.fromCharCode(view.getUint8(0)) +
    String.fromCharCode(view.getUint8(1)) +
    String.fromCharCode(view.getUint8(2)) +
    String.fromCharCode(view.getUint8(3));
  if (magic !== "JSV1") return null;

  const frameId = view.getUint32(4, true);
  const simTime = view.getFloat32(8, true);
  const sps = view.getFloat32(12, true);
  const maxJointErrorMm = view.getFloat32(16, true);
  const paused = view.getUint8(20) !== 0;
  const viewMode = view.getUint8(21) === 1 ? "grid" : "single";
  // bytes 22..23 are 2-byte alignment padding
  const numEnvsStreamed = view.getUint32(24, true);
  const nb = view.getUint32(28, true);
  const nu = view.getUint32(32, true);
  const numContacts = view.getUint32(36, true);
  const numRays = view.getUint32(40, true);
  const numSoftVerts = view.getUint32(44, true);

  const expectedFloats =
    numEnvsStreamed * nb * 7 + nu * 3 + numContacts * 7 + numRays * 7 + numSoftVerts * 3;
  if (!Number.isSafeInteger(expectedFloats) || 48 + expectedFloats * 4 > buffer.byteLength) {
    return null;
  }

  let offset = 48;
  const takeF32 = (count: number): Float32Array => {
    const byteLen = count * 4;
    const arr = new Float32Array(buffer, offset, count);
    offset += byteLen;
    return arr;
  };

  const bodyPos = takeF32(numEnvsStreamed * nb * 3);
  const bodyQuat = takeF32(numEnvsStreamed * nb * 4);
  const qpos = takeF32(nu);
  const qfrc = takeF32(nu);
  const ctrl = takeF32(nu);
  const contacts = takeF32(numContacts * 7);
  const rays = takeF32(numRays * 7);
  const softVerts = takeF32(numSoftVerts * 3);

  return {
    frameId,
    simTime,
    sps,
    maxJointErrorMm,
    paused,
    viewMode,
    numEnvsStreamed,
    nb,
    nu,
    numContacts,
    numRays,
    numSoftVerts,
    bodyPos,
    bodyQuat,
    qpos,
    qfrc,
    ctrl,
    contacts,
    rays,
    softVerts,
  };
}
