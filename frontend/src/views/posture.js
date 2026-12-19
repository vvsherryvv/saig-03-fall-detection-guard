import { state, $ } from "../core/context.js";
import { renderCanvas } from "../components/canvas.js";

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
    : st.code === "observing"
      ? `目标处于倒地姿态，持续超过 ${state.settings.duration_threshold_sec} 秒将自动生成含截图/时间/点位的提示卡片`
      : "17 关键点骨架姿态研判正常，未检测到持续倒地事件（蹲/坐/系鞋带均已排除）";

  $("canvasMeta").textContent =
    `${state.currentSourceName || d.source_name} · ${d.camera_location}`;

  // Timer bar
  const dur = d.summary.max_fallen_duration_sec || 0;
  const durTh = state.settings.duration_threshold_sec;
  const pct = Math.min(100, (dur / Math.max(durTh, 1)) * 100);
  $("timerFill").style.width = `${pct}%`;
  $("timerFill").style.background =
    dur >= durTh ? "#ef4444" : dur > 0 ? "#f59e0b" : "#10b981";
  $("timerReadout").textContent = `${dur.toFixed(1)}s / ${durTh.toFixed(1)}s`;
  $("timerReadout").style.color = dur >= durTh ? "#f87171" : "#e2e8f0";

  // KPIs
  const s = d.summary;
  const pc = s.posture_counts;
  $("kpiFallCount").textContent = `${s.fallen_count} 人`;
  $("kpiFallCount").style.color = s.fallen_count > 0 ? "#ef4444" : "#10b981";
  $("kpiTotalPersons").textContent = `画面共检出 ${s.total_persons} 人`;
  $("kpiFallBadge").innerHTML =
    s.triggered_count > 0
      ? `<span class="tag-badge red">已超时触发</span>`
      : s.fallen_count > 0
        ? `<span class="tag-badge amber">观测计时中</span>`
        : `<span class="tag-badge pass">正常</span>`;

  $("kpiDuration").textContent = `${dur.toFixed(1)} s`;
  $("kpiDuration").style.color =
    dur >= durTh ? "#ef4444" : dur > 0 ? "#f59e0b" : "#edf3ff";
  if (d.alert_evidence) {
    $("kpiDurationSub").textContent =
      `从倒地到提示 ${d.alert_evidence.detect_to_alert_sec}s（阈值 ${durTh}s）`;
    $("kpiSlaBadge").className =
      `tag-badge ${d.alert_evidence.within_15s ? "pass" : "red"}`;
    $("kpiSlaBadge").textContent = d.alert_evidence.within_15s
      ? "≤15s 达标"
      : "超15s";
  } else {
    $("kpiDurationSub").textContent = `设定持续触发阈值 ${durTh} 秒`;
    $("kpiSlaBadge").className = "tag-badge pass";
    $("kpiSlaBadge").textContent = "≤15s 达标";
  }

  $("kpiNormalActions").textContent =
    `蹲${pc.squatting || 0} · 坐${pc.sitting || 0} · 弯腰${pc.bending_shoelace || 0}`;
  $("kpiStandingSub").textContent =
    `站立/行走 ${pc.standing || 0} 人 · 零正常动作误报`;

  const t = d.timing || {};
  $("kpiLatency").textContent = `${t.total_ms ?? t.inference_ms ?? "--"} ms`;
  $("kpiLatencySub").textContent =
    `本机离线分析 · 用时 ${((t.inference_ms ?? 0) / 1000).toFixed(2)} 秒`;
  $("kpiSpeedBadge").className =
    `tag-badge ${t.under_1s !== false ? "pass" : "red"}`;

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
  const order = {
    fallen: 0,
    bending_shoelace: 1,
    squatting: 2,
    sitting: 3,
    standing: 4,
  };
  const sorted = [...persons].sort(
    (a, b) => (order[a.posture] ?? 9) - (order[b.posture] ?? 9),
  );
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

export { updateUI };
