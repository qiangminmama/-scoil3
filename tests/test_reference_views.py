"""Regression checks for the reference-image, A-only generation contract."""
import io
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import HTTPException, UploadFile
from PIL import Image
from app import main, runner


class ReferenceViewsTests(unittest.TestCase):
    def test_worker_offline_rejected_before_reading_image(self):
        with patch.object(main, "queue_worker_status", return_value={"online": False}), patch.object(main.local_reconstruction, "enabled", return_value=False):
            with self.assertRaises(HTTPException) as caught:
                main._submit_seva(Mock(), Mock(), views_only=True)
        self.assertEqual(caught.exception.status_code, 503)

    def test_non_a_worker_rejected(self):
        worker = dict(online=True, seva=True, mvs=True, host="other-host", port=22)
        with patch.object(main, "queue_worker_status", return_value=worker), patch.object(main.local_reconstruction, "enabled", return_value=False):
            with self.assertRaises(HTTPException) as caught:
                main._submit_seva(Mock(), Mock(), views_only=True)
        self.assertEqual(caught.exception.status_code, 503)

    def test_generation_stops_before_reconstruction_and_has_24_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "inputs").mkdir()
            Image.new("RGB", (704, 704)).save(root / "inputs" / "sample.png")
            remote = Mock(host="ip.fz8.suanlix.cn", port=17348)
            job = dict(id="test", request_key="seva-views-v1:sample")
            with patch.object(runner, "ROOT", root), patch.object(runner, "store"), patch.object(runner, "monitor", return_value={"status": "completed"}):
                runner.execute(job, remote)
            launch = remote.command.call_args.args[0]
            command = shlex.split(launch)[3]
            script = shlex.split(command)[-1]
            self.assertIn("--num_targets 23 --orbit_degrees 40", script)
            self.assertIn("--L_short 576 --window 10", script)
            self.assertIn("--cfg 4.0,2.0 --camera_scale 2.0 --seed 23", script)
            self.assertNotIn("run_arc", script)
            self.assertNotIn("--save_pass_diagnostics", script)
            self.assertIn('profile="single-40-576-w10-v1"', script)
            self.assertIn('"frameCount":24', script)
            self.assertNotIn('"$WS/pipeline.sh" "$WS"', script)
            self.assertNotIn("images/generations", script)

    def test_downloads_exactly_24_frames(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(runner, "ROOT", Path(directory)):
            # Host without sampling-pass diagnostics: the frame listing comes back empty.
            remote = Mock(**{"command.return_value": ""})
            runner.publish_seva_run(dict(id="test", request_key="seva-views-v1:sample"), remote, "/job")
            frames = [call.args[0] for call in remote.download.call_args_list if "frame-" in call.args[0]]
            self.assertEqual(len(frames), 24)
            self.assertTrue(frames[-1].endswith("frame-023.png"))
            # The diagnostics listing is asked for once per pass, not once per frame.
            self.assertEqual(remote.command.call_count, 2)

    def test_reconstruction_uses_the_same_narrow_arc(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "inputs").mkdir()
            Image.new("RGB", (576, 576)).save(root / "inputs" / "sample.png")
            remote = Mock(host="ip.fz8.suanlix.cn", port=17348)
            with patch.object(runner, "ROOT", root), patch.object(runner, "store"), patch.object(runner, "monitor"), patch.object(runner, "render_budget", return_value=[]):
                runner.execute(dict(id="test", request_key="seva-mvs-v1:sample"), remote)
            launch = remote.command.call_args.args[0]
            command = shlex.split(launch)[3]
            script = shlex.split(command)[-1]
            self.assertIn("--num_targets 23 --orbit_degrees 40", script)
            self.assertIn("--L_short 576 --window 10", script)
            self.assertIn('"$WS/pipeline.sh" "$WS"', script)

    def test_publication_marker_follows_frames_and_diagnostics_use_listed_root(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(runner, "ROOT", Path(directory)):
            remote = Mock(**{"command.return_value": "forward_0/samples-rgb/000.png\n"})
            runner.publish_seva_run(dict(id="test"), remote, "/job")
            sources = [call.args[0] for call in remote.download.call_args_list]
            self.assertGreater(sources.index("/job/seva/run.json"), sources.index("/job/seva/frame-023.png"))
            self.assertIn("/opt/wm/seva/runs/test/out/img2trajvid_s-prob/scene/first-pass/forward_0/samples-rgb/000.png", sources)


if __name__ == "__main__":
    unittest.main()
