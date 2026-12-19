import { state, $ } from "../core/context.js";
import { updateUI } from "../views/posture.js";

async function rerunCurrent() {
  if (state.currentUploadedFile)
    await runAnalyze({
      file: state.currentUploadedFile,
      simElapsed: state.simElapsed,
    });
  else if (state.currentSampleFile)
    await runAnalyze({
      sampleFile: state.currentSampleFile,
      simElapsed: state.simElapsed,
    });
}

// --- API Calls ---
async function runAnalyze({
  file = null,
  sampleFile = null,
  usePrevTracks = false,
  simElapsed = null,
}) {
  $("loadingOverlay").classList.add("visible");
  try {
    const fd = new FormData();
    if (file) fd.append("file", file);
    if (sampleFile) fd.append("sample_file", sampleFile);
    fd.append("model_id", state.modelId);
    fd.append("camera_id", state.cameraId);
    fd.append("camera_location", state.cameraLocation);
    fd.append("settings_json", JSON.stringify(state.settings));
    if (usePrevTracks && state.tracks) {
      fd.append("prev_tracks_json", JSON.stringify(state.tracks));
    } else if (simElapsed !== null) {
      fd.append("sim_elapsed_sec", String(simElapsed));
    }

    const res = await fetch("/api/analyze", { method: "POST", body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "推理失败" }));
      throw new Error(err.detail || "推理失败");
    }
    const data = await res.json();
    state.analysis = data;
    state.tracks = data.next_tracks || null;
    state.simElapsed = data.summary.max_fallen_duration_sec || 0.0;
    updateUI();
  } catch (err) {
    alert("离线检测出错：" + err.message);
  } finally {
    $("loadingOverlay").classList.remove("visible");
  }
}

let cfgTimer = null;

function onCfgInput() {
  state.settings.duration_threshold_sec = Math.max(
    2,
    parseFloat($("cfgDurTh").value) || 10,
  );
  state.settings.frame_interval_sec = Math.max(
    0.5,
    parseFloat($("cfgDt").value) || 2,
  );
  state.settings.torso_fall_angle = parseFloat($("cfgAngle").value) || 56;
  clearTimeout(cfgTimer);
  cfgTimer = setTimeout(() => triggerRecalculate(state.simElapsed), 60);
}

async function triggerRecalculate(simElapsedSec) {
  if (!state.analysis || !state.analysis.analysis_id) return;
  const res = await fetch("/api/recalculate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      analysis_id: state.analysis.analysis_id,
      camera_id: state.cameraId,
      camera_location: state.cameraLocation,
      settings: state.settings,
      sim_elapsed_sec: simElapsedSec,
    }),
  });
  if (!res.ok) return;
  const updated = await res.json();
  updated.timing = {
    ...state.analysis.timing,
    recalc_ms: updated.timing.recalc_ms,
  };
  state.analysis = updated;
  updateUI();
}

export { rerunCurrent, runAnalyze, onCfgInput, triggerRecalculate };
