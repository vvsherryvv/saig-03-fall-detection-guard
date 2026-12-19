"""End-to-end automated verification for #03 有人晕倒、跌倒识别."""

import json

from fastapi.testclient import TestClient

from backend.app.main import app


def test_fall_recall_normal_fp_duration_timer_and_evidence(isolate_history):
    with TestClient(app) as client:
        st = client.get("/api/status").json()
        assert st["offline_mode"] is True
        assert st["face_recognition"] is False
        assert st["identity_matching"] is False
        assert st["auto_enforcement"] is False

        scenarios = client.get("/api/scenarios").json()["scenarios"]
        fall_sc = scenarios[0]
        norm_sc = scenarios[1]

        # 1. All 3 fall scenes must be recalled (100% >= 85%)
        recalled = 0
        for fr in fall_sc["frames"]:
            resp = client.post(
                "/api/analyze",
                data={
                    "sample_file": fr["file"],
                    "model_id": "yolo11l_pose",
                    "camera_id": "CAM-JA-03",
                    "camera_location": "巴公房子南广场东侧步道",
                    "sim_elapsed_sec": "0.0",
                },
            )
            assert resp.status_code == 200
            d = resp.json()
            assert d["timing"]["total_ms"] < 1000.0
            if d["summary"]["fallen_count"] >= 1:
                recalled += 1
            # At 0.0s duration (<10s threshold), must be observing, NOT alerted yet!
            assert d["status"]["code"] == "observing"
            assert d["alert_evidence"] is None
        assert recalled == 3

        # 2. Simulate continuous sequential frames crossing 10s threshold (<= 15s SLA!)
        tracks = None
        last_data = None
        for step in range(6):  # 0s, 2s, 4s, 6s, 8s, 10s
            resp = client.post(
                "/api/analyze",
                data={
                    "sample_file": fall_sc["frames"][0]["file"],
                    "model_id": "yolo11l_pose",
                    "camera_id": "CAM-JA-03",
                    "camera_location": "巴公房子南广场东侧步道",
                    "settings_json": json.dumps(
                        {"duration_threshold_sec": 10.0, "frame_interval_sec": 2.0}
                    ),
                    **({"prev_tracks_json": json.dumps(tracks)} if tracks else {}),
                },
            )
            assert resp.status_code == 200
            last_data = resp.json()
            tracks = last_data["next_tracks"]

        assert last_data["status"]["code"] == "alert"
        ev = last_data["alert_evidence"]
        assert ev is not None
        assert ev["duration_sec"] >= 10.0
        assert ev["within_15s"] is True
        assert ev["camera_id"] == "CAM-JA-03"
        assert "巴公房子" in ev["camera_location"]
        assert ev["event_time"]
        assert ev["snapshot_b64"].startswith("data:image/jpeg;base64,")
        assert ev["is_advisory_only"] is True
        assert ev["requires_human_review"] is True

        # 3. Hard-negative normal actions (shoelace, photo crouch, sitting, squatting) -> 0% FP (<= 10%)
        fp_count = 0
        for fr in norm_sc["frames"]:
            resp = client.post(
                "/api/analyze",
                data={
                    "sample_file": fr["file"],
                    "model_id": "yolo11l_pose",
                    "sim_elapsed_sec": "12.0",
                },
            )
            assert resp.status_code == 200
            d = resp.json()
            if d["summary"]["fallen_count"] > 0 or d["alert_evidence"] is not None:
                fp_count += 1
        assert fp_count == 0

        # 4. Human-in-the-loop review audit log
        rev = client.post(
            "/api/reviews",
            json={
                "analysis_id": last_data["analysis_id"],
                "event_id": ev["event_id"],
                "camera_location": "CAM-JA-03 巴公房子南广场东侧步道",
                "alert_label": last_data["status"]["label"],
                "duration_sec": ev["duration_sec"],
                "decision": "confirmed_help",
                "reviewer": "验收自测员",
                "note": "人工复核确认老人倒地，通知附近网格员到场查看",
            },
        )
        assert rev.status_code == 200
        assert rev.json()["ok"] is True
