import React from "react";
import { Box, ChevronRight, Layers } from "lucide-react";
import { SceneMetadata, SimFrame } from "../types/protocol";

interface SceneTreeProps {
  metadata: SceneMetadata | null;
  selectedBodyIdx: number | null;
  onSelectBody: (idx: number) => void;
  latestFrameRef: React.MutableRefObject<SimFrame | null>;
}

export const SceneTree: React.FC<SceneTreeProps> = ({
  metadata,
  selectedBodyIdx,
  onSelectBody,
  latestFrameRef,
}) => {
  if (!metadata) {
    return (
      <aside className="w-64 bg-[var(--secondary)] border-r border-[var(--border)] p-3 text-xs text-[var(--text-muted)]">
        Connecting to JoltSim...
      </aside>
    );
  }

  const selectedBody = selectedBodyIdx !== null ? metadata.bodies[selectedBodyIdx] : null;
  const frame = latestFrameRef.current;
  let posText = "—";
  if (selectedBody && frame && selectedBodyIdx !== null) {
    const o = selectedBodyIdx * 3;
    if (o + 2 < frame.bodyPos.length) {
      posText = `${frame.bodyPos[o].toFixed(3)}, ${frame.bodyPos[o + 1].toFixed(3)}, ${frame.bodyPos[o + 2].toFixed(3)}`;
    }
  }

  return (
    <aside className="w-64 bg-[var(--secondary)] border-r border-[var(--border)] flex flex-col text-xs overflow-hidden">
      <div className="px-3 py-2 border-b border-[var(--border)] font-semibold text-[var(--text-primary)] flex items-center gap-1.5">
        <Layers className="w-3.5 h-3.5 text-[var(--info)]" />
        Scene Tree ({metadata.nb} bodies)
      </div>

      <div className="flex-1 overflow-y-auto p-2 space-y-1">
        {metadata.bodies.map((b) => (
          <button
            key={b.body_idx}
            onClick={() => onSelectBody(b.body_idx)}
            className={`w-full text-left px-2 py-1 rounded flex items-center justify-between border ${
              selectedBodyIdx === b.body_idx
                ? "bg-[var(--accent)]/20 text-[var(--info)] border-[var(--accent)]/50"
                : "border-transparent hover:bg-[var(--surface)] text-[var(--text-secondary)]"
            }`}
          >
            <span className="flex items-center gap-1.5 truncate">
              <Box className="w-3 h-3 shrink-0 text-[var(--text-muted)]" />
              <span className="truncate">{b.name}</span>
            </span>
            <ChevronRight className="w-3 h-3 text-[var(--text-muted)] shrink-0" />
          </button>
        ))}

        {metadata.soft_bodies.map((sb) => (
          <div
            key={`sb-${sb.sb_idx}`}
            className="px-2 py-1 rounded bg-[var(--surface)] text-[var(--info)] flex items-center justify-between border border-[var(--border)]"
          >
            <span className="truncate">{sb.name} (soft)</span>
            <span className="text-[10px] text-[var(--text-muted)]">{sb.num_vertices}v</span>
          </div>
        ))}
      </div>

      {selectedBody && (
        <div className="p-3 border-t border-[var(--border)] bg-[var(--primary)]/70 space-y-1">
          <div className="font-semibold text-[var(--text-primary)] truncate">
            {selectedBody.name}
          </div>
          <div className="text-[var(--text-secondary)]">
            Mass: {selectedBody.mass.toFixed(3)} kg
          </div>
          <div className="text-[var(--text-secondary)] font-mono text-[11px]">Pos: {posText}</div>
          <div className="text-[var(--text-muted)]">Shapes: {selectedBody.shapes.length}</div>
        </div>
      )}
    </aside>
  );
};
