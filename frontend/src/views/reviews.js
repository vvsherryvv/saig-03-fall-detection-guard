import { state, $ } from "../core/context.js";

async function loadReviews() {
  const res = await fetch("/api/reviews");
  const data = await res.json();
  renderReviews(data.items || []);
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
  box.innerHTML = items
    .slice(0, 12)
    .map(
      (it) => `
      <div class="review-item">
        <div><strong>${it.decision_label}</strong> · ${it.camera_location}</div>
        <div class="muted">${it.time} · 复核人：${it.reviewer}${it.event_id ? " · " + it.event_id : ""}${it.note ? " · 备注：" + it.note : ""}</div>
      </div>
    `,
    )
    .join("");
}

export { loadReviews, submitReview };
