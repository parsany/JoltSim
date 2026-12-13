import { useCallback, useEffect, useRef, useState } from "react";
import { parseBinaryFrame, SceneMetadata, SimFrame } from "../types/protocol";

export function useJoltSocket() {
  const [connected, setConnected] = useState(false);
  const [metadata, setMetadata] = useState<SceneMetadata | null>(null);
  const [hudState, setHudState] = useState<{
    simTime: number;
    sps: number;
    maxJointErrorMm: number;
    paused: boolean;
    viewMode: "single" | "grid";
    numContacts: number;
    numRays: number;
    qpos0: number;
    qfrc0: number;
    ctrl: number[];
  }>({
    simTime: 0,
    sps: 0,
    maxJointErrorMm: 0,
    paused: false,
    viewMode: "single",
    numContacts: 0,
    numRays: 0,
    qpos0: 0,
    qfrc0: 0,
    ctrl: [],
  });

  const latestFrameRef = useRef<SimFrame | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    let alive = true;
    let reconnectTimer: number | undefined;

    const connect = () => {
      if (!alive) return;
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wsUrl = `${proto}//${window.location.host}/ws`;
      const ws = new WebSocket(wsUrl);
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;

      ws.onopen = () => {
        if (alive) setConnected(true);
      };

      ws.onclose = () => {
        if (!alive) return;
        setConnected(false);
        reconnectTimer = window.setTimeout(connect, 1000);
      };

      ws.onmessage = (ev) => {
        if (typeof ev.data === "string") {
          try {
            const msg = JSON.parse(ev.data);
            if (msg.type === "scene_metadata") {
              setMetadata(msg as SceneMetadata);
            }
          } catch {
            // ignore malformed JSON
          }
          return;
        }
        if (ev.data instanceof ArrayBuffer) {
          let frame: SimFrame | null = null;
          try {
            frame = parseBinaryFrame(ev.data);
          } catch {
            return;
          }
          if (frame) {
            latestFrameRef.current = frame;
            if (frame.frameId % 4 === 0) {
              setHudState({
                simTime: frame.simTime,
                sps: frame.sps,
                maxJointErrorMm: frame.maxJointErrorMm,
                paused: frame.paused,
                viewMode: frame.viewMode,
                numContacts: frame.numContacts,
                numRays: frame.numRays,
                qpos0: frame.qpos.length > 0 ? frame.qpos[0] : 0,
                qfrc0: frame.qfrc.length > 0 ? frame.qfrc[0] : 0,
                ctrl: Array.from(frame.ctrl),
              });
            }
          }
        }
      };
    };

    connect();
    return () => {
      alive = false;
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      wsRef.current?.close();
    };
  }, []);

  const sendCommand = useCallback((cmd: Record<string, unknown>) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(cmd));
    }
  }, []);

  return { connected, metadata, hudState, latestFrameRef, sendCommand };
}
