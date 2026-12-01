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
  showFrames: boolean;
  onToggleFrames: () => void;
  showJointAxes: boolean;
  onToggleJointAxes: () => void;
  showInertiaBoxes: boolean;
  onToggleInertiaBoxes: () => void;
  showSites: boolean;
  onToggleSites: () => void;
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
  showFrames,
  onToggleFrames,
  showJointAxes,
  onToggleJointAxes,
  showInertiaBoxes,
  onToggleInertiaBoxes,
  showSites,
  onToggleSites,
}) => {
  const actuated = metadata?.joints.filter((j) => j.is_actuated) ?? [];

  const toggleCls = (active: boolean, activeClasses: string) =>
    `px-2 py-1 rounded border text-left ${
      active
        ? activeClasses
        : "bg-[var(--surface)] border-[var(--border)] text-[var(--text-muted)]"
    }`;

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
        <div className="flex items-center justify-between">
          <span className="text-[11px] uppercase tracking-wider text-[var(--text-muted)] font-semibold">
            Physics Overlays
          </span>
          <span className="text-[10px] text-[var(--text-muted)]">Shift+Drag to push</span>
        </div>
        <div className="grid grid-cols-2 gap-1.5">
          <button
            onClick={onToggleContacts}
            className={toggleCls(
              showContacts,
              "bg-[var(--warning)]/20 border-[var(--warning)]/50 text-[var(--warning)]"
            )}
          >
            Contacts
          </button>
          <button
            onClick={onToggleRays}
            className={toggleCls(
              showRays,
              "bg-[var(--success)]/20 border-[var(--success)]/50 text-[var(--success)]"
            )}
          >
            LiDAR Rays
          </button>
          <button
            onClick={onToggleSoftWireframe}
            className={toggleCls(
              showSoftWireframe,
              "bg-[var(--info)]/20 border-[var(--info)]/50 text-[var(--info)]"
            )}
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
          <button
            onClick={onToggleFrames}
            className={toggleCls(
              showFrames,
              "bg-[var(--accent)]/20 border-[var(--accent)]/50 text-[var(--info)]"
            )}
          >
            Body Frames
          </button>
          <button
            onClick={onToggleJointAxes}
            className={toggleCls(
              showJointAxes,
              "bg-[var(--accent)]/20 border-[var(--accent)]/50 text-[var(--info)]"
            )}
          >
            Joint Axes
          </button>
          <button
            onClick={onToggleInertiaBoxes}
            className={toggleCls(
              showInertiaBoxes,
              "bg-[var(--accent)]/20 border-[var(--accent)]/50 text-[var(--info)]"
            )}
          >
            Inertia Boxes
          </button>
          <button
            onClick={onToggleSites}
            className={toggleCls(
              showSites,
              "bg-[var(--accent)]/20 border-[var(--accent)]/50 text-[var(--info)]"
            )}
          >
            Sites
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
