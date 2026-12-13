import React from "react";
import {
  Camera,
  Download,
  Grid2x2,
  Hand,
  Pause,
  Play,
  RotateCcw,
  Save,
  SkipForward,
  Video,
} from "lucide-react";
import { CameraPreset } from "./Viewport3D";

interface TransportBarProps {
  title: string;
  connected: boolean;
  paused: boolean;
  speed: number;
  isVec: boolean;
  canPickDemo: boolean;
  viewMode: "single" | "grid";
  recording: boolean;
  onPlayPause: () => void;
  onStep: () => void;
  onReset: () => void;
  onSpeedChange: (s: number) => void;
  onSaveSnapshot: () => void;
  onLoadSnapshot: () => void;
  onPickDemo: () => void;
  onToggleViewMode: () => void;
  onPreset: (p: CameraPreset) => void;
  onToggleRecord: () => void;
}

export const TransportBar: React.FC<TransportBarProps> = ({
  title,
  connected,
  paused,
  speed,
  isVec,
  canPickDemo,
  viewMode,
  recording,
  onPlayPause,
  onStep,
  onReset,
  onSpeedChange,
  onSaveSnapshot,
  onLoadSnapshot,
  onPickDemo,
  onToggleViewMode,
  onPreset,
  onToggleRecord,
}) => {
  return (
    <header className="h-12 px-3 bg-[var(--secondary)] border-b border-[var(--border)] flex items-center justify-between gap-3 text-xs">
      <div className="flex items-center gap-2.5">
        <span className="font-semibold text-sm tracking-tight text-[var(--text-primary)]">
          {title}
        </span>
        <span
          title={connected ? "WebSocket connected" : "Disconnected — reconnecting"}
          className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-[var(--surface)] border border-[var(--border)] text-[10px] text-[var(--text-secondary)]"
        >
          <span
            className={`w-2 h-2 rounded-full ${
              connected ? "bg-emerald-500" : "bg-amber-500 animate-pulse"
            }`}
          />
          {connected ? "Live" : "Offline"}
        </span>
      </div>

      <div className="flex items-center gap-1.5">
        <button
          onClick={onPlayPause}
          className="px-2.5 py-1.5 rounded bg-[var(--accent)] hover:opacity-90 text-[var(--text-primary)] font-medium flex items-center gap-1"
        >
          {paused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
          {paused ? "Play" : "Pause"}
        </button>
        <button
          onClick={onStep}
          title="Single Step"
          className="p-1.5 rounded bg-[var(--surface)] hover:brightness-110 text-[var(--text-secondary)] border border-[var(--border)]"
        >
          <SkipForward className="w-3.5 h-3.5" />
        </button>
        <button
          onClick={onReset}
          title="Reset World"
          className="p-1.5 rounded bg-[var(--surface)] hover:brightness-110 text-[var(--text-secondary)] border border-[var(--border)]"
        >
          <RotateCcw className="w-3.5 h-3.5" />
        </button>

        <select
          value={speed}
          onChange={(e) => onSpeedChange(parseFloat(e.target.value))}
          className="ml-1 bg-[var(--surface)] border border-[var(--border)] rounded px-2 py-1 text-[var(--text-primary)]"
        >
          {[0.25, 0.5, 1, 2, 4].map((s) => (
            <option key={s} value={s}>
              {s}x
            </option>
          ))}
        </select>

        <div className="h-4 w-px bg-[var(--border)] mx-1" />

        <button
          onClick={onSaveSnapshot}
          title="Save Snapshot (save_state)"
          className="px-2 py-1.5 rounded bg-[var(--surface)] hover:brightness-110 text-[var(--text-secondary)] border border-[var(--border)] flex items-center gap-1"
        >
          <Save className="w-3.5 h-3.5" /> Save
        </button>
        <button
          onClick={onLoadSnapshot}
          title="Restore Snapshot (load_state)"
          className="px-2 py-1.5 rounded bg-[var(--surface)] hover:brightness-110 text-[var(--text-secondary)] border border-[var(--border)] flex items-center gap-1"
        >
          <Download className="w-3.5 h-3.5" /> Restore
        </button>

        {canPickDemo && (
          <button
            onClick={onPickDemo}
            title="Run Panda Pick-and-Lift Animation"
            className="px-2 py-1.5 rounded bg-[var(--surface)] hover:brightness-110 text-[var(--info)] border border-[var(--info)]/40 flex items-center gap-1"
          >
            <Hand className="w-3.5 h-3.5" /> Pick Demo
          </button>
        )}
      </div>

      <div className="flex items-center gap-1.5">
        <Camera className="w-3.5 h-3.5 text-[var(--text-muted)] mr-0.5" />
        {(["persp", "top", "front", "side"] as CameraPreset[]).map((p) => (
          <button
            key={p}
            onClick={() => onPreset(p)}
            className="px-2 py-1 rounded bg-[var(--surface)] hover:brightness-110 text-[var(--text-secondary)] border border-[var(--border)] capitalize"
          >
            {p}
          </button>
        ))}

        {isVec && (
          <button
            onClick={onToggleViewMode}
            className={`ml-1 px-2 py-1 rounded border flex items-center gap-1 ${
              viewMode === "grid"
                ? "bg-[var(--accent)] border-[var(--accent)] text-[var(--text-primary)]"
                : "bg-[var(--surface)] border-[var(--border)] text-[var(--text-secondary)]"
            }`}
          >
            <Grid2x2 className="w-3.5 h-3.5" />
            {viewMode === "grid" ? "Grid" : "Single"}
          </button>
        )}

        <button
          onClick={onToggleRecord}
          className={`ml-1 px-2 py-1 rounded border flex items-center gap-1 ${
            recording
              ? "bg-[var(--error)] border-[var(--error)] text-[var(--text-primary)] animate-pulse"
              : "bg-[var(--surface)] border-[var(--border)] hover:brightness-110 text-[var(--text-secondary)]"
          }`}
        >
          <Video className="w-3.5 h-3.5" />
          {recording ? "Stop" : "Rec"}
        </button>
      </div>
    </header>
  );
};
