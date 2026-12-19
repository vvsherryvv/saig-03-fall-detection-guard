import { SKELETON_EDGES, state, $, canvas, ctx } from "../core/context.js";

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
  const W = canvas.width,
    H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  if (state.baseImage) ctx.drawImage(state.baseImage, 0, 0, W, H);
  else {
    ctx.fillStyle = "#08101d";
    ctx.fillRect(0, 0, W, H);
  }

  const d = state.analysis;
  if (!d || !d.persons) return;

  const showSkel = $("toggleSkeleton").checked;
  const showBox = $("toggleBoxes").checked;

  d.persons.forEach((p) => {
    const [x1, y1, x2, y2] = p.bbox;
    const bx = x1 * W,
      by = y1 * H,
      bw = (x2 - x1) * W,
      bh = (y2 - y1) * H;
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
        if (kp[2] >= 0.25 && idx >= 5) {
          // body joints (skip facial dots)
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
  ctx.font =
    "700 11.5px -apple-system, BlinkMacSystemFont, 'PingFang SC', sans-serif";
  const tw = ctx.measureText(text).width + 10;
  const th = 19;
  const rx = Math.max(2, Math.min(canvas.width - tw - 2, x));
  const ry = Math.max(2, y - th);
  ctx.fillStyle = bgColor;
  ctx.beginPath();
  ctx.roundRect(rx, ry, tw, th, 4);
  ctx.fill();
  ctx.fillStyle = "#06101f";
  ctx.textBaseline = "middle";
  ctx.fillText(text, rx + 5, ry + th / 2);
}

export { loadImageToCanvas, renderCanvas };
