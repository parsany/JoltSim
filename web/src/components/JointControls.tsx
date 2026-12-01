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
    <aside className="w-72 bg-[var(--secondary)] border-l border-[var(--border)] flex flex-col text-xs overflow-hidden">
      <div className="px-3 py-2 border-b border-[var(--border)] font-semibold text-[var(--text-primary)] flex items-center justify-between">
        <span className="flex items-center gap-1.5">
          <Sliders className="w-3.5 h-3.5 text-[var(--info)]" />
          Controls & Overlays
        </span>
        {actuated.length > 0 && (
          <button
            onClick={onZeroAll}
            className="text-[11px] px-1.5 py-0.5 rounded bg-[var(--surface)] hover:brightness-110 text-[var(--text-secondary)] border border-[var(--border)]"
          >
            Zero
          </button>
        )}
      </div>

      <div className="p-3 border-b border-[var(--border)] space-y-2">
        <div className="text-[11px] uppercase tracking-wider text-[var(--text-muted)] font-semibold">
          Physics Overlays
        </div>
        <div className="grid grid-cols-2 gap-1.5">
          <button
            onClick={onToggleContacts}
            className={`px-2 py-1 rounded border text-left ${
              showContacts
                ? "bg-[var(--warning)]/20 border-[var(--warning)]/50 text-[var(--warning)]"
                : "bg-[var(--surface)] border-[var(--border)] text-[var(--text-muted)]"
            }`}
          >
            Contacts
          </button>
          <button
            onClick={onToggleRays}
            className={`px-2 py-1 rounded border text-left ${
              showRays
                ? "bg-[var(--success)]/20 border-[var(--success)]/50 text-[var(--success)]"
                : "bg-[var(--surface)] border-[var(--border)] text-[var(--text-muted)]"
            }`}
          >
            LiDAR Rays
          </button>
          <button
            onClick={onToggleSoftWireframe}
            className={`px-2 py-1 rounded border text-left ${
              showSoftWireframe
                ? "bg-[var(--info)]/20 border-[var(--info)]/50 text-[var(--info)]"
                : "bg-[var(--surface)] border-[var(--border)] text-[var(--text-muted)]"
            }`}
          >
            Soft Wireframe
          </button>
          <button
            onClick={onToggleIK}
            disabled={actuated.length === 0}
            className={`px-2 py-1 rounded border flex items-center gap-1 ${
              ikEnabled
                ? "bg-[var(--warning)]/20 border-[var(--warning)]/50 text-[var(--warning)]"
                : "bg-[var(--surface)] border-[var(--border)] text-[var(--text-muted)] disabled:opacity-40"
            }`}
          >
            <Crosshair className="w-3 h-3" /> IK Gizmo
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-3">
        <div className="text-[11px] uppercase tracking-wider text-[var(--text-muted)] font-semibold">
          Joint Targets ({actuated.length})
        </div>
        {actuated.length === 0 && (
          <div className="text-[var(--text-muted)]">No actuated joints in scene.</div>
        )}
        {actuated.map((j) => {
          const val = ctrlValues[j.ctrl_offset] ?? 0;
          const lo = Math.max(-6.28, j.lower_limit);
          const hi = Math.min(6.28, j.upper_limit);
          return (
            <div key={`${j.art_idx}-${j.joint_idx}`} className="space-y-1">
              <div className="flex justify-between text-[var(--text-secondary)]">
                <span className="truncate">{j.name}</span>
                <span className="font-mono text-[var(--info)]">{val.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={lo}
                max={hi}
                step={0.01}
                value={val}
                onChange={(e) => onCtrlChange(j.ctrl_offset, parseFloat(e.target.value))}
                style={{ accentColor: "var(--accent)" }}
                className="w-full h-1.5 bg-[var(--surface)] rounded-lg cursor-pointer"
              />
            </div>
          );
        })}
      </div>
    </aside>
  );
};
