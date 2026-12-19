import { state, $ } from "../core/context.js";
import { stopSimTimer } from "../views/scenarios.js";
import { runAnalyze } from "../api/analysis.js";
import { loadImageToCanvas } from "../components/canvas.js";

// --- Local Upload (Single Image, Multi-Frame Sequence, or Video Frame Extraction) ---
async function extractFramesFromVideo(videoFile, maxFrames = 8) {
  const url = URL.createObjectURL(videoFile);
  const video = document.createElement("video");
  video.src = url;
  video.muted = true;
  video.playsInline = true;
  await new Promise((res, rej) => {
    video.onloadedmetadata = res;
    video.onerror = () => rej(new Error("无法解码本地视频文件"));
  });
  const dur = Math.max(1.0, video.duration || 12);
  const count = Math.min(maxFrames, Math.max(2, Math.round(dur / 2) + 1));
  state.settings.frame_interval_sec = Number(
    (dur / Math.max(1, count - 1)).toFixed(1),
  );
  $("cfgDt").value = state.settings.frame_interval_sec;
  const tmp = document.createElement("canvas");
  tmp.width = video.videoWidth;
  tmp.height = video.videoHeight;
  const tctx = tmp.getContext("2d");
  const frames = [];
  for (let i = 0; i < count; i++) {
    const t = Math.min(dur - 0.05, (i / Math.max(1, count - 1)) * (dur - 0.05));
    await new Promise((res) => {
      video.onseeked = res;
      video.currentTime = t;
    });
    tctx.drawImage(video, 0, 0, tmp.width, tmp.height);
    const blob = await new Promise((res) =>
      tmp.toBlob(res, "image/jpeg", 0.92),
    );
    frames.push(
      new File([blob], `${videoFile.name}_t${t.toFixed(1)}s.jpg`, {
        type: "image/jpeg",
      }),
    );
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
  files.sort((a, b) =>
    a.name.localeCompare(b.name, undefined, { numeric: true }),
  );
  state.tracks = null;
  state.simElapsed = 0.0;

  for (let i = 0; i < files.length; i++) {
    const f = files[i];
    state.currentUploadedFile = f;
    state.currentSampleFile = null;
    state.currentSourceName =
      files.length > 1 ? `${f.name} (${i + 1}/${files.length})` : f.name;
    const url = URL.createObjectURL(f);
    await loadImageToCanvas(url);
    URL.revokeObjectURL(url);
    await runAnalyze({
      file: f,
      usePrevTracks: files.length > 1 && i > 0,
      simElapsed: files.length === 1 ? 0.0 : null,
    });
    if (i < files.length - 1) await new Promise((r) => setTimeout(r, 450));
  }
}

export { handleUploadedFiles };
