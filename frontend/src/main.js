import { state, $ } from "./core/context.js";
import { loadReviews, submitReview } from "./views/reviews.js";
import {
  renderScenarioTabs,
  selectScenario,
  toggleSimTimer,
  stopSimTimer,
} from "./views/scenarios.js";
import { handleUploadedFiles } from "./services/media.js";
import {
  rerunCurrent,
  onCfgInput,
  triggerRecalculate,
} from "./api/analysis.js";
import { renderCanvas } from "./components/canvas.js";

async function init() {
  state.defaultSettings = { ...state.settings };
  bindEvents();
  await Promise.all([loadStatus(), loadScenarios(), loadReviews()]);
  if (state.scenarios.length > 0) {
    await selectScenario(state.scenarios[0].id);
  }
}

async function loadStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    $("devicePill").textContent =
      `⚡ ${data.device.toUpperCase()} · ${data.platform}`;
    if (data.default_model) {
      state.modelId = data.default_model;
      $("modelSelect").value = data.default_model;
    }
  } catch (e) {
    $("devicePill").textContent = "本地服务未连接";
  }
}

async function loadScenarios() {
  const res = await fetch("/api/scenarios");
  const data = await res.json();
  state.scenarios = data.scenarios || [];
  renderScenarioTabs();
}

function bindEvents() {
  $("uploadBtn").addEventListener("click", () => $("mediaUpload").click());
  $("mediaUpload").addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleUploadedFiles(Array.from(e.target.files));
      e.target.value = "";
    }
  });

  const stage = $("stageWrap");
  stage.addEventListener("dragover", (e) => {
    e.preventDefault();
    stage.classList.add("dragover");
  });
  stage.addEventListener("dragleave", () => stage.classList.remove("dragover"));
  stage.addEventListener("drop", (e) => {
    e.preventDefault();
    stage.classList.remove("dragover");
    const files = Array.from(e.dataTransfer.files || []).filter(
      (f) => f.type.startsWith("image/") || f.type.startsWith("video/"),
    );
    if (files.length > 0) handleUploadedFiles(files);
  });

  $("cameraSelect").addEventListener("change", async (e) => {
    const [cid, cloc] = e.target.value.split("|");
    state.cameraId = cid;
    state.cameraLocation = cloc;
    await triggerRecalculate(state.simElapsed);
  });

  $("modelSelect").addEventListener("change", async (e) => {
    state.modelId = e.target.value;
    await rerunCurrent();
  });

  ["toggleSkeleton", "toggleBoxes"].forEach((id) =>
    $(id).addEventListener("input", renderCanvas),
  );
  $("togglePrivacyBlur").addEventListener("change", async (e) => {
    state.settings.privacy_blur_head = e.target.checked;
    await triggerRecalculate(state.simElapsed);
  });

  $("simTimerBtn").addEventListener("click", toggleSimTimer);
  $("stepTimerBtn").addEventListener("click", async () => {
    stopSimTimer();
    state.simElapsed = Number(
      (state.simElapsed + state.settings.frame_interval_sec).toFixed(1),
    );
    await triggerRecalculate(state.simElapsed);
  });
  $("resetTimerBtn").addEventListener("click", async () => {
    stopSimTimer();
    state.simElapsed = 0.0;
    state.tracks = null;
    await triggerRecalculate(0.0);
  });

  ["cfgDurTh", "cfgDt", "cfgAngle"].forEach((id) =>
    $(id).addEventListener("input", onCfgInput),
  );
  $("resetCfgBtn").addEventListener("click", async () => {
    state.settings = { ...state.defaultSettings };
    $("cfgDurTh").value = state.settings.duration_threshold_sec;
    $("cfgDt").value = state.settings.frame_interval_sec;
    $("cfgAngle").value = state.settings.torso_fall_angle;
    $("togglePrivacyBlur").checked = state.settings.privacy_blur_head;
    await triggerRecalculate(state.simElapsed);
  });

  $("downloadEvidenceBtn").addEventListener("click", () => {
    const ev = state.analysis && state.analysis.alert_evidence;
    if (!ev || !ev.snapshot_b64) return;
    const a = document.createElement("a");
    a.href = ev.snapshot_b64;
    a.download = `${ev.event_id}_${ev.camera_id}.jpg`;
    a.click();
  });

  document.querySelectorAll(".review-btns button").forEach((btn) => {
    btn.addEventListener("click", () => submitReview(btn.dataset.decision));
  });
}

init();
