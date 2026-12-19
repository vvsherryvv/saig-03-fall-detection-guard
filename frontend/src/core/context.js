const SKELETON_EDGES = [
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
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

export { SKELETON_EDGES, state, $, canvas, ctx };
