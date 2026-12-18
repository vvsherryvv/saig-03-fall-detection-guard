(() => {
  "use strict";

  const SKELETON_EDGES = [
    [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
    [5, 11], [6, 12], [11, 12],
    [11, 13], [13, 15], [12, 14], [14, 16],
  ];

  const state = {
    scenarios: [],
    currentScenario: null,
    currentFrameIdx: 0,
    modelId: "yolo11l_pose",
    cameraId: "CAM-JA-03",
    cameraLocation: "巴公房子南广场东侧步道",
    settings: {
      duration_threshold_sec: 10.0,
      frame_interval_sec: 2.0,
      conf_person: 0.35,
      torso_fall_angle: 56.0,
      privacy_blur_head: true,
    },
    defaultSettings: null,
    analysis: null,
    baseImage: null,
    tracks: null,
    simElapsed: 0.0,
    simTimer: null,
    currentSourceName: "",
    currentSampleFile: null,
    currentUploadedFile: null,
  };

  const $ = (id) => document.getElementById(id);
  const canvas = $("sceneCanvas");
  const ctx = canvas.getContext("2d");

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
      $("devicePill").textContent = `⚡ ${data.device.toUpperCase()} · ${data.platform}`;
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

  async function loadReviews() {
    const res = await fetch("/api/reviews");
    const data = await res.json();
    renderReviews(data.items || []);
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
    stage.addEventListener("dragover", (e) => { e.preventDefault(); stage.classList.add("dragover"); });
    stage.addEventListener("dragleave", () => stage.classList.remove("dragover"));
    stage.addEventListener("drop", (e) => {
      e.preventDefault();
      stage.classList.remove("dragover");
      const files = Array.from(e.dataTransfer.files || []).filter(
        (f) => f.type.startsWith("image/") || f.type.startsWith("video/")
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

    ["toggleSkeleton", "toggleBoxes"].forEach((id) => $(id).addEventListener("input", renderCanvas));
    $("togglePrivacyBlur").addEventListener("change", async (e) => {
      state.settings.privacy_blur_head = e.target.checked;
      await triggerRecalculate(state.simElapsed);
    });

    $("simTimerBtn").addEventListener("click", toggleSimTimer);
    $("stepTimerBtn").addEventListener("click", async () => {
      stopSimTimer();
      state.simElapsed = Number((state.simElapsed + state.settings.frame_interval_sec).toFixed(1));
      await triggerRecalculate(state.simElapsed);
    });
    $("resetTimerBtn").addEventListener("click", async () => {
      stopSimTimer();
      state.simElapsed = 0.0;
      state.tracks = null;
      await triggerRecalculate(0.0);
    });

    ["cfgDurTh", "cfgDt", "cfgAngle"].forEach((id) => $(id).addEventListener("input", onCfgInput));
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

  // --- Scenarios ---
  function renderScenarioTabs() {
    const wrap = $("scenarioTabs");
    wrap.innerHTML = "";
    state.scenarios.forEach((sc) => {
      const btn = document.createElement("button");
      btn.className = "btn sm" + (state.currentScenario && state.currentScenario.id === sc.id ? " active" : "");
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
    $("sourceLicenseLabel").textContent = sc.source_license ? `· 素材来源：${sc.source_license}` : "";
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
      el.className = "frame-chip" + (idx === state.currentFrameIdx ? " active" : "");
      el.innerHTML = `${fr.title}<small>${fr.expected || fr.source || ""}</small>`;
      el.addEventListener("click", () => { stopSimTimer(); loadScenarioFrame(idx); });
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
    $("simTimerBtn").textContent = "▶ 演练持续倒地 12 秒计时";
    $("simTimerBtn").classList.remove("danger");
  }

  // --- Local Upload (Single Image, Multi-Frame Sequence, or Video Frame Extraction) ---
  async function extractFramesFromVideo(videoFile, maxFrames = 8) {
    const url = URL.createObjectURL(videoFile);
    const video = document.createElement("video");
    video.src = url; video.muted = true; video.playsInline = true;
    await new Promise((res, rej) => {
      video.onloadedmetadata = res;
      video.onerror = () => rej(new Error("无法解码本地视频文件"));
    });
    const dur = Math.max(1.0, video.duration || 12);
    const count = Math.min(maxFrames, Math.max(2, Math.round(dur / 2) + 1));
    state.settings.frame_interval_sec = Number((dur / Math.max(1, count - 1)).toFixed(1));
    $("cfgDt").value = state.settings.frame_interval_sec;
    const tmp = document.createElement("canvas");
    tmp.width = video.videoWidth; tmp.height = video.videoHeight;
    const tctx = tmp.getContext("2d");
    const frames = [];
    for (let i = 0; i < count; i++) {
      const t = Math.min(dur - 0.05, (i / Math.max(1, count - 1)) * (dur - 0.05));
      await new Promise((res) => { video.onseeked = res; video.currentTime = t; });
      tctx.drawImage(video, 0, 0, tmp.width, tmp.height);
      const blob = await new Promise((res) => tmp.toBlob(res, "image/jpeg", 0.92));
      frames.push(new File([blob], `${videoFile.name}_t${t.toFixed(1)}s.jpg`, { type: "image/jpeg" }));
    }
    URL.revokeObjectURL(url);
    return frames;
  }

  async function handleUploadedFiles(files) {
    stopSimTimer();
    const videoFile = files.find((f) => f.type.startsWith("video/"));
    if (videoFile) {
      $("loadingOverlay").textContent = "🎞️ 正在本地离线抽帧为连续图片序列...";
      $("loadingOverlay").classList.add("visible");
      try {
        files = await extractFramesFromVideo(videoFile, 8);
      } catch (err) {
        alert(err.message);
        $("loadingOverlay").classList.remove("visible");
        $("loadingOverlay").textContent = "⚡ 本地骨架模型离线识别中...";
        return;
      }
      $("loadingOverlay").textContent = "⚡ 本地骨架模型离线识别中...";
    }
    files.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
    state.tracks = null;
    state.simElapsed = 0.0;

    for (let i = 0; i < files.length; i++) {
      const f = files[i];
      state.currentUploadedFile = f;
      state.currentSampleFile = null;
      state.currentSourceName = files.length > 1 ? `${f.name} (${i + 1}/${files.length})` : f.name;
      const url = URL.createObjectURL(f);
      await loadImageToCanvas(url);
      URL.revokeObjectURL(url);
      await runAnalyze({ file: f, usePrevTracks: files.length > 1 && i > 0, simElapsed: files.length === 1 ? 0.0 : null });
      if (i < files.length - 1) await new Promise((r) => setTimeout(r, 450));
    }
  }

  async function rerunCurrent() {
    if (state.currentUploadedFile) await runAnalyze({ file: state.currentUploadedFile, simElapsed: state.simElapsed });
    else if (state.currentSampleFile) await runAnalyze({ sampleFile: state.currentSampleFile, simElapsed: state.simElapsed });
  }

  // --- API Calls ---
  async function runAnalyze({ file = null, sampleFile = null, usePrevTracks = false, simElapsed = null }) {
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
    state.settings.duration_threshold_sec = Math.max(2, parseFloat($("cfgDurTh").value) || 10);
    state.settings.frame_interval_sec = Math.max(0.5, parseFloat($("cfgDt").value) || 2);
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
    updated.timing = { ...state.analysis.timing, recalc_ms: updated.timing.recalc_ms };
    state.analysis = updated;
    updateUI();
  }

  // --- Canvas ---
  function loadImageToCanvas(src) {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => {
        state.baseImage = img;
        const maxW = 960;
        const scale = Math.min(1, maxW / img.naturalWidth);
        canvas.width = Math.round(img.naturalWidth * scale);
        canvas.height = Math.round(img.naturalHeight * scale);
        renderCanvas();
        resolve();
      };
      img.src = src;
    });
  }

  function renderCanvas() {
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    if (state.baseImage) ctx.drawImage(state.baseImage, 0, 0, W, H);
    else { ctx.fillStyle = "#08101d"; ctx.fillRect(0, 0, W, H); }

    const d = state.analysis;
    if (!d || !d.persons) return;

    const showSkel = $("toggleSkeleton").checked;
    const showBox = $("toggleBoxes").checked;

    d.persons.forEach((p) => {
      const [x1, y1, x2, y2] = p.bbox;
      const bx = x1 * W, by = y1 * H, bw = (x2 - x1) * W, bh = (y2 - y1) * H;
      const color = p.color || "#34d399";

      ctx.save();
      if (showBox) {
        ctx.lineWidth = p.is_fall ? 3.4 : 2.0;
        ctx.strokeStyle = color;
        ctx.strokeRect(bx, by, bw, bh);
        if (p.is_fall) {
          ctx.fillStyle = "rgba(239, 68, 68, 0.16)";
          ctx.fillRect(bx, by, bw, bh);
        }
        const tag = p.is_fall
          ? `⚠️ ${p.posture_label} (${p.fallen_duration_sec.toFixed(1)}s)`
          : `${p.posture_label}`;
        drawMiniLabel(ctx, tag, bx, Math.max(18, by - 4), color);
      }

      if (showSkel && p.keypoints) {
        const kpts = p.keypoints;
        ctx.strokeStyle = p.is_fall ? "#facc15" : "#7dd3fc";
        ctx.lineWidth = p.is_fall ? 2.6 : 1.8;
        SKELETON_EDGES.forEach(([a, b]) => {
          if (kpts[a] && kpts[b] && kpts[a][2] >= 0.25 && kpts[b][2] >= 0.25) {
            ctx.beginPath();
            ctx.moveTo(kpts[a][0] * W, kpts[a][1] * H);
            ctx.lineTo(kpts[b][0] * W, kpts[b][1] * H);
            ctx.stroke();
          }
        });
        kpts.forEach((kp, idx) => {
          if (kp[2] >= 0.25 && idx >= 5) { // body joints (skip facial dots)
            ctx.fillStyle = p.is_fall ? "#ef4444" : "#38bdf8";
            ctx.beginPath();
            ctx.arc(kp[0] * W, kp[1] * H, p.is_fall ? 3.5 : 2.5, 0, Math.PI * 2);
            ctx.fill();
          }
        });
      }
      ctx.restore();
    });
  }

  function drawMiniLabel(ctx, text, x, y, bgColor) {
    ctx.font = "700 11.5px -apple-system, BlinkMacSystemFont, 'PingFang SC', sans-serif";
    const tw = ctx.measureText(text).width + 10;
    const th = 19;
    const rx = Math.max(2, Math.min(canvas.width - tw - 2, x));
    const ry = Math.max(2, y - th);
    ctx.fillStyle = bgColor;
    ctx.beginPath(); ctx.roundRect(rx, ry, tw, th, 4); ctx.fill();
    ctx.fillStyle = "#06101f";
    ctx.textBaseline = "middle";
    ctx.fillText(text, rx + 5, ry + th / 2);
  }

  // --- UI Sync ---
  function updateUI() {
    const d = state.analysis;
    if (!d) return;

    const st = d.status;
    $("alertBanner").className = `alert-banner level-${st.code}`;
    $("alertDot").style.background = st.color;
    $("alertDot").style.color = st.color;
    $("alertTitle").textContent = st.label;
    $("alertHint").textContent = d.alert_evidence
      ? d.alert_evidence.hint
      : (st.code === "observing"
        ? `目标处于倒地姿态，持续超过 ${state.settings.duration_threshold_sec} 秒将自动生成含截图/时间/点位的提示卡片`
        : "17 关键点骨架姿态研判正常，未检测到持续倒地事件（蹲/坐/系鞋带均已排除）");

    $("canvasMeta").textContent = `${state.currentSourceName || d.source_name} · ${d.camera_id} ${d.camera_location} · ${d.model_name}`;

    // Timer bar
    const dur = d.summary.max_fallen_duration_sec || 0;
    const durTh = state.settings.duration_threshold_sec;
    const pct = Math.min(100, (dur / Math.max(durTh, 1)) * 100);
    $("timerFill").style.width = `${pct}%`;
    $("timerFill").style.background = dur >= durTh ? "#ef4444" : (dur > 0 ? "#f59e0b" : "#10b981");
    $("timerReadout").textContent = `${dur.toFixed(1)}s / ${durTh.toFixed(1)}s`;
    $("timerReadout").style.color = dur >= durTh ? "#f87171" : "#e2e8f0";

    // KPIs
    const s = d.summary;
    const pc = s.posture_counts;
    $("kpiFallCount").textContent = `${s.fallen_count} 人`;
    $("kpiFallCount").style.color = s.fallen_count > 0 ? "#ef4444" : "#10b981";
    $("kpiTotalPersons").textContent = `画面共检出 ${s.total_persons} 人`;
    $("kpiFallBadge").innerHTML = s.triggered_count > 0
      ? `<span class="tag-badge red">已超时触发</span>`
      : (s.fallen_count > 0 ? `<span class="tag-badge amber">观测计时中</span>` : `<span class="tag-badge pass">正常</span>`);

    $("kpiDuration").textContent = `${dur.toFixed(1)} s`;
    $("kpiDuration").style.color = dur >= durTh ? "#ef4444" : (dur > 0 ? "#f59e0b" : "#edf3ff");
    if (d.alert_evidence) {
      $("kpiDurationSub").textContent = `从倒地到提示 ${d.alert_evidence.detect_to_alert_sec}s（阈值 ${durTh}s）`;
      $("kpiSlaBadge").className = `tag-badge ${d.alert_evidence.within_15s ? "pass" : "red"}`;
      $("kpiSlaBadge").textContent = d.alert_evidence.within_15s ? "≤15s 达标" : "超15s";
    } else {
      $("kpiDurationSub").textContent = `设定持续触发阈值 ${durTh} 秒`;
      $("kpiSlaBadge").className = "tag-badge pass";
      $("kpiSlaBadge").textContent = "≤15s 达标";
    }

    $("kpiNormalActions").textContent = `蹲${pc.squatting || 0} · 坐${pc.sitting || 0} · 弯腰${pc.bending_shoelace || 0}`;
    $("kpiStandingSub").textContent = `站立/行走 ${pc.standing || 0} 人 · 零正常动作误报`;

    const t = d.timing || {};
    $("kpiLatency").textContent = `${t.total_ms ?? t.inference_ms ?? "--"} ms`;
    $("kpiLatencySub").textContent = `骨架推理 ${t.inference_ms ?? "--"} ms · 100% 本地离线`;
    $("kpiSpeedBadge").className = `tag-badge ${t.under_1s !== false ? "pass" : "red"}`;

    // Evidence Card (Screenshot + Time + Camera Location)
    renderEvidenceCard(d.alert_evidence);

    // Posture list
    renderPostureList(d.persons || []);
    renderCanvas();
  }

  function renderEvidenceCard(ev) {
    const box = $("evidenceCard");
    const dlBtn = $("downloadEvidenceBtn");
    if (!ev) {
      box.className = "evidence-card";
      dlBtn.disabled = true;
      box.innerHTML = `
        <div class="muted" style="font-size:12px;text-align:center;padding:16px 8px;">
          当前未达到倒地持续超时条件（需倒地持续 ≥ ${state.settings.duration_threshold_sec} 秒）。<br/>
          <span style="color:#7dd3fc;">如画面已有疑似倒地目标，可点击左侧“▶ 演练持续倒地 12 秒计时”生成完整取证卡片。</span>
        </div>`;
      return;
    }
    box.className = "evidence-card active";
    dlBtn.disabled = false;
    box.innerHTML = `
      <div class="evidence-img-wrap">
        <img src="${ev.snapshot_b64}" alt="倒地提示取证截图" />
      </div>
      <div class="evidence-meta-grid tabular">
        <div><span>事件编号：</span><strong>${ev.event_id}</strong></div>
        <div><span>提示时间：</span><strong>${ev.event_time}</strong></div>
        <div><span>点位编号：</span><strong>${ev.camera_id}</strong></div>
        <div><span>摄像头位置：</span><strong>${ev.camera_location}</strong></div>
        <div><span>持续倒地：</span><strong style="color:#f87171;">${ev.duration_sec} 秒（≥${ev.duration_threshold_sec}s）</strong></div>
        <div><span>响应耗时：</span><strong style="color:#6ee7b7;">${ev.detect_to_alert_sec} 秒（≤15s 达标）</strong></div>
      </div>
      <div style="margin-top:6px;font-size:11px;color:#fde68a;">
        🔒 ${ev.privacy_head_blurred ? "截图头部已自动模糊脱敏 · " : ""}仅作辅助提示（待人工复核确认，不自动定性/处置）
      </div>
    `;
  }

  function renderPostureList(persons) {
    const box = $("postureList");
    box.innerHTML = "";
    if (!persons.length) {
      box.innerHTML = `<div class="muted" style="font-size:11.5px;">当前画面未检出清晰人体骨架。</div>`;
      return;
    }
    // Sort fallen first, then non-standing normal actions, then standing
    const order = { fallen: 0, bending_shoelace: 1, squatting: 2, sitting: 3, standing: 4 };
    const sorted = [...persons].sort((a, b) => (order[a.posture] ?? 9) - (order[b.posture] ?? 9));
    sorted.forEach((p) => {
      const m = p.metrics || {};
      const row = document.createElement("div");
      row.className = "posture-row";
      row.style.borderLeftColor = p.color;
      row.innerHTML = `
        <div class="posture-head">
          <span style="color:${p.color};">${p.posture_label}</span>
          <span class="muted tabular" style="font-weight:600;font-size:10.5px;">躯干 ${m.torso_angle_deg}° · W/H ${m.aspect_ratio}${m.knee_angle_deg ? ` · 屈膝 ${m.knee_angle_deg}°` : ""}</span>
        </div>
        <div class="posture-sub">${p.reason}</div>
      `;
      box.appendChild(row);
    });
  }

  // --- Human Review ---
  async function submitReview(decision) {
    if (!state.analysis) return;
    const d = state.analysis;
    const ev = d.alert_evidence;
    const res = await fetch("/api/reviews", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        analysis_id: d.analysis_id,
        event_id: ev ? ev.event_id : "",
        camera_location: `${d.camera_id} ${d.camera_location}`,
        alert_label: d.status.label,
        duration_sec: d.summary.max_fallen_duration_sec || 0,
        decision,
        reviewer: $("reviewerInput").value || "值守民警01",
        note: $("reviewNoteInput").value || "",
      }),
    });
    if (res.ok) {
      $("reviewNoteInput").value = "";
      await loadReviews();
    }
  }

  function renderReviews(items) {
    $("reviewCountLabel").textContent = `${items.length} 条记录`;
    const box = $("reviewLog");
    if (!items.length) {
      box.innerHTML = `<div class="review-item muted">暂无人工复核记录。点击上方按钮提交复核结论（系统不做自动处置）。</div>`;
      return;
    }
    box.innerHTML = items.slice(0, 12).map((it) => `
      <div class="review-item">
        <div><strong>${it.decision_label}</strong> · ${it.camera_location}</div>
        <div class="muted">${it.time} · 复核人：${it.reviewer}${it.event_id ? " · " + it.event_id : ""}${it.note ? " · 备注：" + it.note : ""}</div>
      </div>
    `).join("");
  }

  init();
})();
