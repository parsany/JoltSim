import React, { useEffect, useRef, useState } from "react";

interface TelemetryHUDProps {
  simTime: number;
  sps: number;
  maxJointErrorMm: number;
  numContacts: number;
  numRays: number;
  qpos0: number;
  qfrc0: number;
  hasJoints: boolean;
}

function buildSparklinePath(values: number[], width: number, height: number): string {
  if (values.length < 2) return "";
  let min = values[0];
  let max = values[0];
  for (const v of values) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const span = Math.max(1e-4, max - min);
  return values
    .map((v, i) => {
      const x = (i / (values.length - 1)) * width;
      const y = height - ((v - min) / span) * (height - 4) - 2;
      return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

export const TelemetryHUD: React.FC<TelemetryHUDProps> = ({
  simTime,
  sps,
  maxJointErrorMm,
  numContacts,
  numRays,
  qpos0,
  qfrc0,
  hasJoints,
}) => {
  const qposHistRef = useRef<number[]>([]);
  const qfrcHistRef = useRef<number[]>([]);
  const [, setTick] = useState(0);

  useEffect(() => {
    if (!hasJoints) return;
    qposHistRef.current.push(qpos0);
    qfrcHistRef.current.push(qfrc0);
    if (qposHistRef.current.length > 60) qposHistRef.current.shift();
    if (qfrcHistRef.current.length > 60) qfrcHistRef.current.shift();
    setTick((t) => t + 1);
  }, [simTime, qpos0, qfrc0, hasJoints]);

  return (
    <div className="pointer-events-none absolute top-3 left-3 flex flex-col gap-2 text-[11px] font-mono">
      <div className="flex flex-wrap gap-2">
        <div className="px-2.5 py-1 rounded bg-[var(--surface)]/90 border border-[var(--border)] text-[var(--text-secondary)] backdrop-blur">
          SPS: <span className="text-[var(--success)] font-semibold">{sps.toFixed(0)}</span>
        </div>
        <div className="px-2.5 py-1 rounded bg-[var(--surface)]/90 border border-[var(--border)] text-[var(--text-secondary)] backdrop-blur">
          t: <span className="text-[var(--info)]">{simTime.toFixed(2)}s</span>
        </div>
        <div className="px-2.5 py-1 rounded bg-[var(--surface)]/90 border border-[var(--border)] text-[var(--text-secondary)] backdrop-blur">
          Joint Err:{" "}
          <span className="text-[var(--warning)]">{maxJointErrorMm.toFixed(2)} mm</span>
        </div>
        <div className="px-2.5 py-1 rounded bg-[var(--surface)]/90 border border-[var(--border)] text-[var(--text-secondary)] backdrop-blur">
          Contacts: <span className="text-[var(--warning)]">{numContacts}</span>
        </div>
        {numRays > 0 && (
          <div className="px-2.5 py-1 rounded bg-[var(--surface)]/90 border border-[var(--border)] text-[var(--text-secondary)] backdrop-blur">
            Rays: <span className="text-[var(--success)]">{numRays}</span>
          </div>
        )}
      </div>

      {hasJoints && (
        <div className="flex gap-2">
          <div className="px-2 py-1 rounded bg-[var(--surface)]/90 border border-[var(--border)] backdrop-blur flex items-center gap-2">
            <span className="text-[var(--text-muted)]">qpos[0]</span>
            <svg width="72" height="20" className="overflow-visible">
              <path
                d={buildSparklinePath(qposHistRef.current, 72, 20)}
                fill="none"
                stroke="#5AC8FA"
                strokeWidth="1.5"
              />
            </svg>
            <span className="text-[var(--info)] w-10 text-right">{qpos0.toFixed(2)}</span>
          </div>
          <div className="px-2 py-1 rounded bg-[var(--surface)]/90 border border-[var(--border)] backdrop-blur flex items-center gap-2">
            <span className="text-[var(--text-muted)]">qfrc[0]</span>
            <svg width="72" height="20" className="overflow-visible">
              <path
                d={buildSparklinePath(qfrcHistRef.current, 72, 20)}
                fill="none"
                stroke="#FFD600"
                strokeWidth="1.5"
              />
            </svg>
            <span className="text-[var(--warning)] w-10 text-right">{qfrc0.toFixed(1)}</span>
          </div>
        </div>
      )}
    </div>
  );
};
