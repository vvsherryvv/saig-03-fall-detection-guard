import { state, $ } from "../core/context.js";
import { runAnalyze, triggerRecalculate } from "../api/analysis.js";
import { loadImageToCanvas } from "../components/canvas.js";

// --- Scenarios ---
function renderScenarioTabs() {
  const wrap = $("scenarioTabs");
  wrap.innerHTML = "";
  state.scenarios.forEach((sc) => {
    const btn = document.createElement("button");
    btn.className =
      "btn sm" +
      (state.currentScenario && state.currentScenario.id === sc.id
        ? " active"
        : "");
    btn.textContent = sc.name;
    btn.addEventListener("click", () => selectScenario(sc.id));
    wrap.appendChild(btn);
  });
}

async function selectScenario(scId) {
  stopSimTimer();
  const sc = state.scenarios.find((s) => s.id === scId);
  if (!sc) return;
  state.currentScenario = sc;
  state.currentFrameIdx = 0;
  state.tracks = null;
  state.simElapsed = 0.0;
  if (sc.default_camera) {
    $("cameraSelect").value = sc.default_camera;
    const [cid, cloc] = sc.default_camera.split("|");
    state.cameraId = cid;
    state.cameraLocation = cloc;
  }
  $("sourceLicenseLabel").textContent = sc.source_license
    ? `· 素材来源：${sc.source_license}`
    : "";
  renderScenarioTabs();
  renderFrameStrip();
  if (sc.frames && sc.frames.length > 0) {
    await loadScenarioFrame(0);
  }
}

function renderFrameStrip() {
  const strip = $("frameStrip");
  strip.innerHTML = "";
  if (!state.currentScenario) return;
  state.currentScenario.frames.forEach((fr, idx) => {
    const el = document.createElement("button");
    el.className =
      "frame-chip" + (idx === state.currentFrameIdx ? " active" : "");
    el.innerHTML = `${fr.title}<small>${fr.expected || fr.source || ""}</small>`;
    el.addEventListener("click", () => {
      stopSimTimer();
      loadScenarioFrame(idx);
    });
    strip.appendChild(el);
  });
}

async function loadScenarioFrame(idx) {
  const sc = state.currentScenario;
  if (!sc || !sc.frames[idx]) return;
  state.currentFrameIdx = idx;
  const fr = sc.frames[idx];
  state.currentSampleFile = fr.file;
  state.currentUploadedFile = null;
  state.currentSourceName = fr.title;
  state.tracks = null;
  state.simElapsed = fr.default_elapsed_sec ?? 0.0;
  renderFrameStrip();
  await loadImageToCanvas(`/samples/${fr.file}`);
  await runAnalyze({ sampleFile: fr.file, simElapsed: state.simElapsed });
}

// --- Simulated 12-Second Continuous Fall Duration Timer Demo ---
function toggleSimTimer() {
  if (state.simTimer) {
    stopSimTimer();
    return;
  }
  if (!state.analysis) return;
  state.simElapsed = 0.0;
  $("simTimerBtn").textContent = "⏹ 停止计时演练";
  $("simTimerBtn").classList.add("danger");

  const dt = state.settings.frame_interval_sec;
  const maxSec = Math.max(12.0, state.settings.duration_threshold_sec + 2.0);
  const tick = async () => {
    await triggerRecalculate(state.simElapsed);
    if (state.simElapsed >= maxSec) {
      stopSimTimer();
      return;
    }
    state.simElapsed = Number((state.simElapsed + dt).toFixed(1));
    state.simTimer = setTimeout(tick, 650);
  };
  tick();
}

function stopSimTimer() {
  if (state.simTimer) {
    clearTimeout(state.simTimer);
    state.simTimer = null;
  }
  $("simTimerBtn").textContent = "▶ 一键模拟倒地 12 秒计时";
  $("simTimerBtn").classList.remove("danger");
}

export { renderScenarioTabs, selectScenario, toggleSimTimer, stopSimTimer };
