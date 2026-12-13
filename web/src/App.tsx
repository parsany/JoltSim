import React, { useEffect, useRef, useState } from "react";
import { useJoltSocket } from "./hooks/useJoltSocket";
import { TransportBar } from "./components/TransportBar";
import { SceneTree } from "./components/SceneTree";
import { JointControls } from "./components/JointControls";
import { CameraPreset, Viewport3D } from "./components/Viewport3D";
import { TelemetryHUD } from "./components/TelemetryHUD";

export function App() {
  const { connected, metadata, hudState, latestFrameRef, sendCommand } = useJoltSocket();
  const [selectedBodyIdx, setSelectedBodyIdx] = useState<number | null>(null);
  const [speed, setSpeed] = useState(1);
  const [ctrlValues, setCtrlValues] = useState<number[]>([]);
  const [showContacts, setShowContacts] = useState(true);
  const [showRays, setShowRays] = useState(true);
  const [showSoftWireframe, setShowSoftWireframe] = useState(false);
  const [showFrames, setShowFrames] = useState(false);
  const [showJointAxes, setShowJointAxes] = useState(false);
  const [showInertiaBoxes, setShowInertiaBoxes] = useState(false);
  const [showSites, setShowSites] = useState(true);
  const [ikEnabled, setIkEnabled] = useState(false);
  const [preset, setPreset] = useState<CameraPreset>("persp");
  const [presetNonce, setPresetNonce] = useState(0);
  const [recording, setRecording] = useState(false);
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    try {
      return localStorage.getItem("joltsim-theme") === "light" ? "light" : "dark";
    } catch {
      return "dark";
    }
  });

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem("joltsim-theme", theme);
    } catch {
      // Ignore storage errors in restricted contexts
    }
  }, [theme]);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const lastSliderEditRef = useRef(0);

  useEffect(() => {
    if (metadata) {
      setCtrlValues(new Array(metadata.nu).fill(0));
    }
  }, [metadata]);

  useEffect(() => {
    if (hudState.ctrl.length > 0 && Date.now() - lastSliderEditRef.current > 250) {
      setCtrlValues(hudState.ctrl);
    }
  }, [hudState.ctrl]);

  const art0Links = metadata?.bodies.filter((b) => b.art_idx === 0) ?? [];
  const hasGripperDemo = art0Links.length >= 3 && art0Links.some((b) => b.name.includes("leftfinger"));
  const selectedLink = selectedBodyIdx !== null ? metadata?.bodies[selectedBodyIdx] : undefined;
  const ikLinkIdx =
    selectedLink && selectedLink.art_idx === 0
      ? selectedLink.link_idx
      : art0Links.length > 0
        ? art0Links[art0Links.length - 1].link_idx
        : 0;

  const handleToggleRecord = () => {
    if (recording) {
      recorderRef.current?.stop();
      setRecording(false);
      return;
    }
    const canvas = canvasRef.current;
    if (!canvas || typeof MediaRecorder === "undefined") return;
    const stream = canvas.captureStream(60);
    const mimeCandidates = ["video/webm;codecs=vp9", "video/webm", "video/mp4"];
    const chosenMime = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m));
    const rec = chosenMime ? new MediaRecorder(stream, { mimeType: chosenMime }) : new MediaRecorder(stream);
    const actualMime = rec.mimeType || chosenMime || "video/webm";
    const ext = actualMime.includes("mp4") ? "mp4" : "webm";
    chunksRef.current = [];
    rec.ondataavailable = (e) => {
      if (e.data.size > 0) chunksRef.current.push(e.data);
    };
    rec.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      const blob = new Blob(chunksRef.current, { type: actualMime });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `joltsim-studio-${Date.now()}.${ext}`;
      a.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    };
    rec.start();
    recorderRef.current = rec;
    setRecording(true);
  };

  return (
    <div className="w-screen h-screen flex flex-col bg-[var(--background)] text-[var(--text-primary)]">
      <TransportBar
        title={metadata?.title ?? "JoltSim Studio"}
        connected={connected}
        paused={hudState.paused}
        speed={speed}
        isVec={metadata?.is_vec ?? false}
        canPickDemo={!(metadata?.is_vec ?? false) && (metadata?.nu ?? 0) >= 9 && hasGripperDemo}
        viewMode={hudState.viewMode}
        recording={recording}
        onPlayPause={() => sendCommand({ cmd: hudState.paused ? "play" : "pause" })}
        onStep={() => sendCommand({ cmd: "step" })}
        onReset={() => sendCommand({ cmd: "reset" })}
        onSpeedChange={(s) => {
          setSpeed(s);
          sendCommand({ cmd: "set_speed", speed: s });
        }}
        onSaveSnapshot={() => sendCommand({ cmd: "save_snapshot" })}
        onLoadSnapshot={() => sendCommand({ cmd: "load_snapshot" })}
        onPickDemo={() => sendCommand({ cmd: "pick_demo" })}
        onToggleViewMode={() =>
          sendCommand({
            cmd: "set_view_mode",
            mode: hudState.viewMode === "grid" ? "single" : "grid",
          })
        }
        onPreset={(p) => {
          setPreset(p);
          setPresetNonce((n) => n + 1);
        }}
        onToggleRecord={handleToggleRecord}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
      />

      <div className="flex-1 flex min-h-0">
        <SceneTree
          metadata={metadata}
          selectedBodyIdx={selectedBodyIdx}
          onSelectBody={setSelectedBodyIdx}
          latestFrameRef={latestFrameRef}
        />

        <main className="flex-1 relative min-w-0">
          <Viewport3D
            metadata={metadata}
            latestFrameRef={latestFrameRef}
            selectedBodyIdx={selectedBodyIdx}
            onSelectBody={setSelectedBodyIdx}
            showContacts={showContacts}
            showRays={showRays}
            showSoftWireframe={showSoftWireframe}
            showFrames={showFrames}
            showJointAxes={showJointAxes}
            showInertiaBoxes={showInertiaBoxes}
            showSites={showSites}
            ikEnabled={ikEnabled}
            ikLinkIdx={ikLinkIdx}
            onSolveIK={(artIdx, linkIdx, pos) =>
              sendCommand({ cmd: "solve_ik", art_idx: artIdx, link_idx: linkIdx, pos })
            }
            onApplyForce={(bodyIdx, force, pos) =>
              sendCommand({ cmd: "apply_force", body_idx: bodyIdx, force, pos })
            }
            preset={preset}
            presetNonce={presetNonce}
            canvasRef={canvasRef}
            theme={theme}
          />
          <TelemetryHUD
            simTime={hudState.simTime}
            sps={hudState.sps}
            maxJointErrorMm={hudState.maxJointErrorMm}
            numContacts={hudState.numContacts}
            numRays={hudState.numRays}
            qpos0={hudState.qpos0}
            qfrc0={hudState.qfrc0}
            hasJoints={(metadata?.nu ?? 0) > 0}
          />
        </main>

        <JointControls
          metadata={metadata}
          ctrlValues={ctrlValues}
          onCtrlChange={(idx, val) => {
            lastSliderEditRef.current = Date.now();
            setCtrlValues((prev) => {
              const next = [...prev];
              next[idx] = val;
              return next;
            });
            sendCommand({ cmd: "set_ctrl", index: idx, value: val });
          }}
          onZeroAll={() => {
            const zeros = new Array(metadata?.nu ?? 0).fill(0);
            setCtrlValues(zeros);
            sendCommand({ cmd: "set_ctrl_all", values: zeros });
          }}
          ikEnabled={ikEnabled}
          onToggleIK={() => setIkEnabled((v) => !v)}
          showContacts={showContacts}
          onToggleContacts={() => {
            const next = !showContacts;
            setShowContacts(next);
            sendCommand({ cmd: "set_overlays", contacts: next });
          }}
          showRays={showRays}
          onToggleRays={() => {
            const next = !showRays;
            setShowRays(next);
            sendCommand({ cmd: "set_overlays", rays: next });
          }}
          showSoftWireframe={showSoftWireframe}
          onToggleSoftWireframe={() => setShowSoftWireframe((v) => !v)}
          showFrames={showFrames}
          onToggleFrames={() => setShowFrames((v) => !v)}
          showJointAxes={showJointAxes}
          onToggleJointAxes={() => setShowJointAxes((v) => !v)}
          showInertiaBoxes={showInertiaBoxes}
          onToggleInertiaBoxes={() => setShowInertiaBoxes((v) => !v)}
          showSites={showSites}
          onToggleSites={() => setShowSites((v) => !v)}
        />
      </div>
    </div>
  );
}

export default App;
