"""End-to-end unit and handler integration tests for HINCOL AI PPE Monitor."""

from __future__ import annotations

import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

import cv2
from starlette.datastructures import UploadFile
from starlette.requests import Request


def _fake_request(path: str = "/") -> Request:
    scope = {
        "type": "http",
        "method": "GET",
        "path": path,
        "headers": [],
        "query_string": b"",
    }
    return Request(scope)


class TestHincolPPEApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmpdir.name)
        cls.db_path = tmp / "test_hincol.db"
        cls.cam_path = tmp / "cameras.json"
        cls.evidence_dir = tmp / "evidence"
        cls.cam_path.write_text(
            json.dumps({
                "cameras": [
                    {
                        "id": "DEMO-01",
                        "name": "Test Gate Demo",
                        "location": "Gate",
                        "source": "demo://gate",
                        "enabled": True,
                        "required_ppe": ["Helmet", "Safety jacket"],
                    }
                ]
            }),
            encoding="utf-8",
        )

        os.environ["DATABASE_PATH"] = str(cls.db_path)
        os.environ["CAMERA_CONFIG"] = str(cls.cam_path)
        os.environ["EVIDENCE_DIR"] = str(cls.evidence_dir)
        os.environ["MODEL_PATH"] = str(tmp / "nonexistent_model.pt")
        os.environ["ALLOW_DEMO_DETECTOR"] = "true"
        os.environ["FRAME_SKIP"] = "2"
        os.environ["ALERT_COOLDOWN_SECONDS"] = "5"

        from backend import database
        from backend import main as app_main

        cls.database = database
        cls.app_main = app_main
        cls.app_main.camera_manager.config_path = cls.cam_path
        cls.app_main.camera_manager.evidence_dir = cls.evidence_dir
        cls.app_main.camera_manager.frame_skip = 2
        cls.app_main.camera_manager.cooldown_seconds = 5

        cls.database.init_db()
        cls.app_main.camera_manager.load_config()
        cls.app_main.camera_manager.start_enabled()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.app_main.camera_manager.stop_all()
        cls._tmpdir.cleanup()

    def test_01_home_and_health(self) -> None:
        resp = self.app_main.home()
        self.assertEqual(resp.status_code, 200)
        body_text = Path(resp.path).read_text(encoding="utf-8") if hasattr(resp, "path") else resp.body.decode("utf-8")
        self.assertIn("HINCOL AI", body_text)

        health = self.app_main.health()
        self.assertEqual(health["status"], "ok")
        self.assertTrue(health["database_ok"])
        self.assertIn("uptime_seconds", health)
        self.assertIn("rtsp_transport", health)
        self.assertGreaterEqual(health["camera_count"], 1)

    def test_02_demo_stream_snapshot(self) -> None:
        deadline = time.time() + 5
        jpg_bytes = b""
        while time.time() < deadline:
            frame = self.app_main.camera_manager.latest_frames.get("DEMO-01")
            if frame:
                jpg_bytes = frame
                break
            time.sleep(0.15)
        self.assertTrue(jpg_bytes.startswith(b"\xff\xd8"), "Expected valid JPEG snapshot from demo worker")

        snap_resp = self.app_main.camera_snapshot("DEMO-01")
        self.assertEqual(snap_resp.media_type, "image/jpeg")
        self.assertTrue(snap_resp.body.startswith(b"\xff\xd8"))

        sig_test = self.app_main.test_camera_signal("DEMO-01")
        self.assertTrue(sig_test["ok"])
        self.assertEqual(sig_test["resolution"], "960x540")
        sig_status = self.app_main.camera_signal_status("DEMO-01")
        self.assertEqual(sig_status["id"], "DEMO-01")
        self.assertIn("signal_ok", sig_status)

    def test_03_camera_crud_and_secret_masking(self) -> None:
        created = self.app_main.create_camera(
            self.app_main.CameraCreate(
                id="CAM-99",
                name="Test RTSP",
                location="Tank Farm",
                source="rtsp://admin:supersecret@10.0.0.50:554/stream1",
                enabled=False,
                required_ppe=["Helmet", "Goggles"],
            )
        )
        self.assertIn("***:***", created["source"])
        self.assertNotIn("supersecret", created["source"])

        updated = self.app_main.update_camera(
            "CAM-99",
            self.app_main.CameraUpdate(name="Test RTSP Renamed", source=created["source"]),
        )
        self.assertEqual(updated["name"], "Test RTSP Renamed")

        saved = json.loads(self.cam_path.read_text(encoding="utf-8"))
        cam99 = next(c for c in saved["cameras"] if c["id"] == "CAM-99")
        self.assertIn("supersecret", cam99["source"])

        deleted = self.app_main.delete_camera("CAM-99")
        self.assertTrue(deleted["deleted"])

    def test_04_test_image_and_event_workflow(self) -> None:
        from backend.demo import render_demo_frame

        frame, _ = render_demo_frame(scene="gate", frame_idx=10)
        ok, buf = cv2.imencode(".jpg", frame)
        self.assertTrue(ok)

        upload = UploadFile(file=io.BytesIO(buf.tobytes()), filename="test_gate.jpg")
        img_res = self.app_main.test_image(file=upload, log_violations=True)
        self.assertIn(img_res["mode"], ("DEMO_SIMULATION", "YOLO_MODEL"))
        self.assertTrue(len(img_res["image_base64"]) > 100)

        events = self.app_main.events(limit=20)
        self.assertTrue(len(events) >= 1)
        ev_id = events[0]["id"]

        patched = self.app_main.patch_event(
            ev_id,
            self.app_main.EventUpdate(
                status="ACKNOWLEDGED",
                acknowledged_by="QA Engineer",
                notes="Verified during automated test",
            ),
        )
        self.assertEqual(patched["status"], "ACKNOWLEDGED")
        self.assertEqual(patched["acknowledged_by"], "QA Engineer")

        if patched.get("evidence_path"):
            ev_name = Path(patched["evidence_path"]).name
            ev_file = self.app_main.get_evidence(ev_name)
            self.assertTrue(Path(ev_file.path).exists())

        stats = self.app_main.stats()
        self.assertIn("hourly_trend", stats)
        self.assertEqual(len(stats["hourly_trend"]), 12)

        csv_resp = self.app_main.report_csv()
        self.assertIn("camera_id,camera_name,violation", csv_resp.body.decode("utf-8"))

    def test_05_test_video_and_settings(self) -> None:
        sample_vid = Path("data/samples/sample_gate_feed.mp4")
        if not sample_vid.exists():
            self.skipTest("Sample video not generated")

        upload = UploadFile(file=io.BytesIO(sample_vid.read_bytes()), filename="sample_gate_feed.mp4")
        vid_res = self.app_main.test_video(
            file=upload, sample_stride=30, max_frames=3, log_violations=False
        )
        self.assertGreaterEqual(vid_res["sampled_count"], 1)
        self.assertTrue(len(vid_res["frames"][0]["image_base64"]) > 100)

        s_res = self.app_main.update_settings(
            self.app_main.SettingsUpdate(confidence=0.55, frame_skip=4, cooldown_seconds=30, rtsp_transport="tcp")
        )
        self.assertEqual(s_res["confidence"], 0.55)
        self.assertEqual(s_res["frame_skip"], 4)
        self.assertEqual(s_res["rtsp_transport"], "tcp")

    def test_06_trained_yolo_model(self) -> None:
        weights = Path("model/ppe_best.pt")
        if not weights.exists():
            self.skipTest("Trained weights model/ppe_best.pt not present")

        status = self.app_main.detector.configure(confidence=0.25, model_path=str(weights))
        self.assertTrue(status["model_ready"])
        self.assertEqual(status["mode"], "YOLO_MODEL")

        test_imgs = sorted(Path("data/ppe_dataset/test/images").glob("*.jpg"))
        if not test_imgs:
            self.skipTest("Test dataset images not present")

        upload = UploadFile(file=io.BytesIO(test_imgs[0].read_bytes()), filename=test_imgs[0].name)
        res = self.app_main.test_image(file=upload, log_violations=False)
        self.assertEqual(res["mode"], "YOLO_MODEL")
        self.assertTrue(len(res["image_base64"]) > 100)


if __name__ == "__main__":
    unittest.main()
