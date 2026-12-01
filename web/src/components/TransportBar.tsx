import React from "react";
import {
  Camera,
  Download,
  Grid2x2,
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
  viewMode: "single" | "grid";
  recording: boolean;
  onPlayPause: () => void;
  onStep: () => void;
  onReset: () => void;
  onSpeedChange: (s: number) => void;
  onSaveSnapshot: () => void;
  onLoadSnapshot: () => void;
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
  viewMode,
  recording,
  onPlayPause,
  onStep,
  onReset,
  onSpeedChange,
  onSaveSnapshot,
  onLoadSnapshot,
  onToggleViewMode,
  onPreset,
  onToggleRecord,
}) => {
  return (
    <header className="h-12 px-3 bg-slate-900 border-b border-slate-800 flex items-center justify-between gap-3 text-xs">
      <div className="flex items-center gap-2.5">
        <span
          className={`w-2.5 h-2.5 rounded-full ${
            connected ? "bg-emerald-400 shadow-[0_0_8px_#34d399]" : "bg-rose-500"
          }`}
        />
        <span className="font-semibold text-sm tracking-tight text-slate-100">{title}</span>
        <span className="text-[11px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-400">v1</span>
      </div>

      <div className="flex items-center gap-1.5">
        <button
          onClick={onPlayPause}
          className="px-2.5 py-1.5 rounded bg-sky-600 hover:bg-sky-500 text-white font-medium flex items-center gap-1"
        >
          {paused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
          {paused ? "Play" : "Pause"}
        </button>
        <button
          onClick={onStep}
          title="Single Step"
          className="p-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200"
        >
          <SkipForward className="w-3.5 h-3.5" />
        </button>
        <button
          onClick={onReset}
          title="Reset World"
          className="p-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200"
        >
          <RotateCcw className="w-3.5 h-3.5" />
        </button>

        <select
          value={speed}
          onChange={(e) => onSpeedChange(parseFloat(e.target.value))}
          className="ml-1 bg-slate-800 border border-slate-700 rounded px-2 py-1 text-slate-200"
        >
          {[0.25, 0.5, 1, 2, 4].map((s) => (
            <option key={s} value={s}>
              {s}x
            </option>
          ))}
        </select>

        <div className="h-4 w-px bg-slate-800 mx-1" />

        <button
          onClick={onSaveSnapshot}
          title="Save Snapshot (save_state)"
          className="px-2 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 flex items-center gap-1"
        >
          <Save className="w-3.5 h-3.5" /> Save
        </button>
        <button
          onClick={onLoadSnapshot}
          title="Restore Snapshot (load_state)"
          className="px-2 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 flex items-center gap-1"
        >
          <Download className="w-3.5 h-3.5" /> Restore
        </button>
      </div>

      <div className="flex items-center gap-1.5">
        <Camera className="w-3.5 h-3.5 text-slate-400 mr-0.5" />
        {(["persp", "top", "front", "side"] as CameraPreset[]).map((p) => (
          <button
            key={p}
            onClick={() => onPreset(p)}
            className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 capitalize"
          >
            {p}
          </button>
        ))}

        {isVec && (
          <button
            onClick={onToggleViewMode}
            className={`ml-1 px-2 py-1 rounded flex items-center gap-1 ${
              viewMode === "grid" ? "bg-indigo-600 text-white" : "bg-slate-800 text-slate-300"
            }`}
          >
            <Grid2x2 className="w-3.5 h-3.5" />
            {viewMode === "grid" ? "Grid" : "Single"}
          </button>
        )}

        <button
          onClick={onToggleRecord}
          className={`ml-1 px-2 py-1 rounded flex items-center gap-1 ${
            recording ? "bg-rose-600 text-white animate-pulse" : "bg-slate-800 hover:bg-slate-700 text-slate-200"
          }`}
        >
          <Video className="w-3.5 h-3.5" />
          {recording ? "Stop" : "Rec"}
        </button>
      </div>
    </header>
  );
};
