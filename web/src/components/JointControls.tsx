import React from "react";
import { Crosshair, Sliders } from "lucide-react";
import { SceneMetadata } from "../types/protocol";

interface JointControlsProps {
  metadata: SceneMetadata | null;
  ctrlValues: number[];
  onCtrlChange: (idx: number, val: number) => void;
  onZeroAll: () => void;
  ikEnabled: boolean;
  onToggleIK: () => void;
  showContacts: boolean;
  onToggleContacts: () => void;
  showRays: boolean;
  onToggleRays: () => void;
  showSoftWireframe: boolean;
  onToggleSoftWireframe: () => void;
}

export const JointControls: React.FC<JointControlsProps> = ({
  metadata,
  ctrlValues,
  onCtrlChange,
  onZeroAll,
  ikEnabled,
  onToggleIK,
  showContacts,
  onToggleContacts,
  showRays,
  onToggleRays,
  showSoftWireframe,
  onToggleSoftWireframe,
}) => {
  const actuated = metadata?.joints.filter((j) => j.is_actuated) ?? [];

  return (
    <aside className="w-72 bg-slate-900 border-l border-slate-800 flex flex-col text-xs overflow-hidden">
      <div className="px-3 py-2 border-b border-slate-800 font-semibold text-slate-300 flex items-center justify-between">
        <span className="flex items-center gap-1.5">
          <Sliders className="w-3.5 h-3.5 text-sky-400" />
          Controls & Overlays
        </span>
        {actuated.length > 0 && (
          <button
            onClick={onZeroAll}
            className="text-[11px] px-1.5 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300"
          >
            Zero
          </button>
        )}
      </div>

      <div className="p-3 border-b border-slate-800 space-y-2">
        <div className="text-[11px] uppercase tracking-wider text-slate-500 font-semibold">
          Physics Overlays
        </div>
        <div className="grid grid-cols-2 gap-1.5">
          <button
            onClick={onToggleContacts}
            className={`px-2 py-1 rounded border text-left ${
              showContacts
                ? "bg-rose-500/20 border-rose-500/40 text-rose-300"
                : "bg-slate-800 border-slate-700 text-slate-400"
            }`}
          >
            Contacts
          </button>
          <button
            onClick={onToggleRays}
            className={`px-2 py-1 rounded border text-left ${
              showRays
                ? "bg-emerald-500/20 border-emerald-500/40 text-emerald-300"
                : "bg-slate-800 border-slate-700 text-slate-400"
            }`}
          >
            LiDAR Rays
          </button>
          <button
            onClick={onToggleSoftWireframe}
            className={`px-2 py-1 rounded border text-left ${
              showSoftWireframe
                ? "bg-sky-500/20 border-sky-500/40 text-sky-300"
                : "bg-slate-800 border-slate-700 text-slate-400"
            }`}
          >
            Soft Wireframe
          </button>
          <button
            onClick={onToggleIK}
            disabled={actuated.length === 0}
            className={`px-2 py-1 rounded border flex items-center gap-1 ${
              ikEnabled
                ? "bg-amber-500/20 border-amber-500/40 text-amber-300"
                : "bg-slate-800 border-slate-700 text-slate-400 disabled:opacity-40"
            }`}
          >
            <Crosshair className="w-3 h-3" /> IK Gizmo
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-3">
        <div className="text-[11px] uppercase tracking-wider text-slate-500 font-semibold">
          Joint Targets ({actuated.length})
        </div>
        {actuated.length === 0 && (
          <div className="text-slate-500">No actuated joints in scene.</div>
        )}
        {actuated.map((j) => {
          const val = ctrlValues[j.ctrl_offset] ?? 0;
          const lo = Math.max(-6.28, j.lower_limit);
          const hi = Math.min(6.28, j.upper_limit);
          return (
            <div key={`${j.art_idx}-${j.joint_idx}`} className="space-y-1">
              <div className="flex justify-between text-slate-300">
                <span className="truncate">{j.name}</span>
                <span className="font-mono text-sky-400">{val.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={lo}
                max={hi}
                step={0.01}
                value={val}
                onChange={(e) => onCtrlChange(j.ctrl_offset, parseFloat(e.target.value))}
                className="w-full accent-sky-500 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
              />
            </div>
          );
        })}
      </div>
    </aside>
  );
};
