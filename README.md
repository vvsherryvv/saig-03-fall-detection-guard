# #03 有人晕倒、跌倒识别与辅助提示平台（端侧 YOLO26-Pose 工程版）

> 统一平台总控与多视角评测仓库：[saig-workbench](https://github.com/vvsherryvv/saig-workbench) ｜ 已升级为 **YOLO26m-Pose（NMS-Free）** 默认端侧引擎，支持多视角公开监控视频实时抽帧分析。

## 工程研发路线：场景 → 选型 → 评测 → 实测指标

### 1. 公安端侧与多视角场景建模
- **业务痛点**：步行街与广场长椅区存在大量**蹲下拍照、弯腰系鞋带、长椅坐姿休息**等动作，传统仅靠检测框宽高比的方法误报率极高；同时公安合规要求**零人脸识别、取证截图头部脱敏、倒地 ≥10 秒触发且响应 ≤15 秒**。
- **实时视频联动**：在统一工作台顶部点位监控栏可直接选择 **C02 / C03（Intel IoT DevKit 公开行人通道监控视频）** 实时抓拍或连续抽帧送入分析，也支持本地短视频离线抽帧。

### 2. 技术栈选型与多模型实测对比（YOLO26m-Pose vs YOLO11-Pose）
在包含真实倒地场景与坐/蹲/系鞋带对照的评估集上横向评测（Apple M1 Max, MPS, imgsz=640）：

| 候选姿态模型 | 权重体积 | NMS-Free | 倒地召回率 | 正常动作误报（蹲/坐/系鞋带） | 端侧 P50 / P95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **YOLO26m-Pose（默认推荐）** | 49.0 MB | 是 | **100.0%** | **0 / 6（零误报）** | **26.7 ms** / 82.4 ms |
| YOLO11m-Pose（基线对照） | 42.5 MB | 否 | 100.0% | 0 / 6 | 25.5 ms / 35.2 ms |
| YOLO11l-Pose（基线对照） | 53.2 MB | 否 | 100.0% | 0 / 6 | 28.8 ms / 30.2 ms |

- **选型结论**：采用 **YOLO26m-Pose（17 关键点）+ 生物力学几何规则引擎**（躯干倾角 + 全身主轴倾角 + 臀踝高度比 + 屈膝角），兼顾端侧无 NMS 轻量化部署与零正常动作误报，保留 `YOLO11l-Pose / YOLO11m-Pose` 一键切换复验。


### 4. 工程目录结构与自动化验证
- **声明式配置**：[`configs/edge_config.yaml`](configs/edge_config.yaml)（集中管理模型、阈值与合规红线）
- **架构与选型文档**：[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)（含 Mermaid 架构图、ADR 选型记录与端侧实测指标）
- **自动化测试与 CI**：[`tests/`](tests/) + [`.github/workflows/ci.yml`](.github/workflows/ci.yml) + [`Makefile`](Makefile) + [`pyproject.toml`](pyproject.toml)，执行 `make check` 一键完成语法检查、合规红线校验与端侧接口测试
- **全天候监控流**：已接入总控工作台 **12 路 3 秒循环监控流**（`C01–C09` 对应 `#01–#09` 阳性样例流 + `C10–C12` 雨雾/大雪恶劣天气流），支持内网 `rtsp://` 零代码替换

```text
fall-detection-guard/
├── .github/workflows/ci.yml   # GitHub Actions 语法与合规红线 CI
├── app/                       # FastAPI 端侧服务与 YOLO26-Pose 17 点骨架判别引擎
├── configs/edge_config.yaml   # 持续倒地阈值、蹲坐过滤与合规配置
├── docs/ARCHITECTURE.md       # 端侧架构图、姿态选型 ADR 与实测指标
├── models/README.md           # YOLO26m-Pose / YOLO11m-Pose 权重清单
├── sample_data/               # 合规跌倒阳性与蹲/坐/弯腰对照样图
├── scripts/                   # 离线验证脚本
├── static/                    # 零外部 CDN 值班界面（含头部自动打码截图）
├── tests/                     # 跌倒 API、误报过滤与合规测试
├── Dockerfile                 # 端侧容器镜像定义
├── Makefile                   # make run / lint / test / check
└── pyproject.toml             # 项目元数据与 pytest 配置
```

---

面向江岸区历史街区与步行广场老人/游客应急帮扶场景的**纯图片、100% 本地离线** 17 关键点骨架倒地识别、持续时长计时与完整取证提示原型系统。

## 合规红线设计

1. **零人脸识别 / 零身份信息**：仅使用人体 17 关键点骨架坐标研判肢体姿态，不做人脸识别、不做身份比对；生成的告警取证截图默认对头部区域自动高斯模糊脱敏（可核验开关）。
2. **辅助提示 · 人工复核制**：所有超时倒地提示均标明“AI 辅助风险提示 · 待人工复核”，内置人工复核确认台账，系统不做自动定性、不做自动处置。
3. **100% 本地离线运行**：模型权重（`models/`）与前端页面（`static/`，无外链 CDN）全量本地化打包，强制 `ULTRALYTICS_OFFLINE=1`，零云端数据上传。

---

## 核心功能

- **17 关键点骨架生物力学姿态分辨**：结合躯干倾角、全身主轴倾角、臀踝高度比、屈膝角度与人体纵横比，精准区分**倒地/晕倒**与**坐下、蹲下、系鞋带、拍照下蹲、站立行走**等正常动作，彻底克服传统仅靠宽高比导致的蹲/弯腰误报。
- **持续倒地计时器（默认 ≥10 秒触发，≤15 秒响应）**：支持连续图片序列/本地视频抽帧跨帧跟踪累计倒地时长，未达阈值前显示黄色“观测计时中”，持续超过设定时间后自动触发提示；界面支持随时修改持续时长阈值（2–30 秒）并支持一键 12 秒计时演练。
- **完整取证提示卡片（截图 + 时间 + 摄像头位置）**：触发提示时自动渲染带顶部水印栏的脱敏取证截图，完整记录事件编号、触发时间、点位编号、摄像头位置、持续倒地时长与响应耗时（校验 `≤15s`），支持一键下载取证图。
- **导师现场换图即测**：支持自由切换模拟摄像头点位，一键上传或拖拽单张图片、多帧连续图片或短测试视频（浏览器本地离线抽帧）。

---

## 硬件与运行环境要求

| 档位 | 硬件配置 | 单图平均耗时 | 说明 |
| :--- | :--- | :---: | :--- |
| **推荐配置（实测环境）** | Apple Silicon（M1/M2/M3/M4，MPS）或 NVIDIA GPU（≥4GB 显存，CUDA） | **~45 – 95 ms** | 默认 YOLO11-L-Pose，10 秒计时触发总响应约 10.05 秒（≤15s） |
| **最低配置（纯 CPU）** | x86_64 / ARM64 4 核 CPU，8GB 内存 | ~300 – 750 ms | 切换至 `YOLO11-M-Pose` 可在纯 CPU 上流畅运行 |
| **磁盘空间** | 约 1.1 GB（含依赖与本地骨架权重 `models/` 91 MB） | — | 全程断网离线运行 |

---

## 快速启动

### 方式一：本地一键启动（默认端口 `8030`）

```bash
cd fall-detection-guard
./start.sh
```

浏览器访问：**`http://127.0.0.1:8030`**（可通过 `PORT=8082 ./start.sh` 指定端口）。

### 方式二：Docker 本地镜像部署

```bash
cd fall-detection-guard
docker build -t fall-detection-guard:local .
docker run --rm -p 8030:8030 fall-detection-guard:local
```

---

## 自动化验证命令

```bash
cd fall-detection-guard
../crowd-risk-guard/.venv/bin/pytest -v
```

---

## 一页交付说明与 5 张关键截图

- 📄 **一页说明（模型、许可证、召回/误报率自测与 5 分钟演示脚本）**：[`deliverables/一页说明_模型许可证与准确率自测.md`](deliverables/一页说明_模型许可证与准确率自测.md)
- 📦 **首次拉取本仓库下载本地离线权重**：`./scripts/download_models.sh`（完成后即可断网 100% 离线运行）

### 关键界面截图

| 1. 老人晕倒 ≥10s 触发提示 + 头部脱敏取证卡片（10.05s ≤15s） | 2. 持续倒地观测态（4.0s / 10.0s，防短时误报） |
| :---: | :---: |
| ![图1](deliverables/screenshots/01_fall_alert_with_evidence_card.png) | ![图2](deliverables/screenshots/02_fall_observing_before_10s.png) |

| 3. 弯腰系鞋带精准识别排除（零误报） | 4. 游客拍照下蹲 + 老人长椅坐姿精准区分（零误报） |
| :---: | :---: |
| ![图3](deliverables/screenshots/03_normal_tying_shoelace_zero_fp.png) | ![图4](deliverables/screenshots/04_normal_photo_crouch_and_sit_zero_fp.png) |

**5. 斜向倒地取证卡片、骨架倾角阈值与人工复核台账**：

![图5](deliverables/screenshots/05_human_review_and_fall_angle_audit.png)
