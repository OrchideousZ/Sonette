"""实际 DLL 与资源回归测试，无需连接设备。"""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from service import Engine, HalError, Recognizer, Vision
from service.hal import ImageMatcher, PROJECT_ROOT
from service.labels import canonical


class MatchingTests(unittest.TestCase):
    def test_color_is_rgb_on_bgr_strided_buffer(self):
        matcher = ImageMatcher()
        f = np.zeros((2, 8, 3), np.uint8)
        f[0, :, :] = [10, 20, 253]
        self.assertEqual(matcher.color(f[:, ::2], [255, 20, 10], 2), .5)
        self.assertEqual(matcher.color(f, [10, 20, 255], 2), 0)
        self.assertEqual(matcher.color(f, [255, 20, 10], 1), 0)

    def test_ncc_at_last_position_and_invalid_inputs(self):
        matcher = ImageMatcher()
        t = np.array([[20, 90, 45], [200, 22, 126]], dtype=np.uint8)
        t = np.repeat(t[:, :, None], 3, axis=2)
        f = np.zeros((9, 12, 3), np.uint8)
        f[-2:, -3:] = t + 10
        x, y, score = matcher.template(f, t)
        self.assertEqual((x, y), (9, 7))
        self.assertAlmostEqual(score, 1)
        for invalid in [np.zeros_like(t), np.zeros((10, 13, 3), np.uint8)]:
            with self.assertRaises(HalError):
                matcher.template(f, invalid)

    def test_color_rule_and_coordinate_projection(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "share"
            folder.mkdir()
            spec = {"size": [8, 4], "rules": {"dot": {
                "type": "color", "roi": [4, 0, 8, 2], "threshold": .5,
                "rgb": [255, 0, 0], "tolerance": 0}}}
            (folder / "recognition.json").write_text(json.dumps(spec), encoding="utf-8")
            f = np.zeros((8, 16, 3), np.uint8)
            f[:4, 8:, 2] = 255
            hit, = Recognizer(root=root).scan(f)
            self.assertEqual(hit["source"], "color")
            self.assertEqual(hit["box"], [8, 0, 16, 4])

    def test_template_requires_both_guards_and_suppresses_yolo_duplicate(self):
        r = Recognizer()
        f = np.zeros((360, 640, 3), np.uint8)
        f[263:274, 294:346] = r.templates["login/start_forest.png"]
        f[302:322, 22:44] = [215, 149, 20]
        v = Mock()
        v.detect.return_value = [[1, 1, 10, 10, .99, 19]]
        v.label.return_value = "System_btn_login"
        self.assertEqual(r.scan(f, v), [])
        f[318:341, 605:626] = r.templates["login/toolbar.png"]
        hit, = r.scan(f, v)
        self.assertEqual((hit["source"], hit["label"]), ("template", "System_btn_login"))
        f[302:322, 22:44] = 0
        self.assertEqual(r.scan(f, v), [])

    @patch("service.engine.Control")
    def test_announcement_and_legacy_query_without_yolo(self, control):
        with Engine({"vision": {"enabled": False}}) as engine:
            f = np.zeros((360, 640, 3), np.uint8)
            f[44:65, 577:598] = engine._recognizer.templates["login/close.png"]
            self.assertFalse(engine.appear("System_btn_shut", f))
            f[40:68, 545:576] = [188, 204, 230]
            frame = f.repeat(2, axis=0).repeat(2, axis=1)
            self.assertTrue(engine.appear("System_btn_shut", frame))
            self.assertTrue(engine.appear("ui_close", frame))
            hits, scene = engine.scan(frame)
            self.assertEqual(scene["name"], "POPUP_ANNOUNCEMENT")
            self.assertEqual(hits[0]["center"], (1175, 109))
            self.assertTrue(engine.click_label(scene["target"], sleep=0))
            control.return_value.tap_box.assert_called_once_with(1154, 88, 1196, 130)

    def test_module_names_and_aliases(self):
        self.assertEqual(canonical("login_start"), "System_btn_login")
        self.assertEqual(canonical("home_wilderness"), "System_btn_enter_wilderness")
        self.assertEqual(canonical("Wilderness_well_entrence"), "Wilderness_well_entrance")
        self.assertEqual(canonical("System_candy_eatbear_num"), "System_candy_eat_bear_num")

    def test_labels_and_temporary_threshold(self):
        with (PROJECT_ROOT / "models/label_plan.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        with Vision(conf_threshold=.45) as vision:
            self.assertEqual([int(row["id"]) for row in rows], list(range(vision.label_count)))
            self.assertEqual([row["legacy"] for row in rows], vision.labels)
            self.assertEqual(len({canonical(n) for n in vision.labels}), len(rows))
            for row in rows:
                for key in ("alias", "legacy", "canonical"):
                    self.assertEqual(canonical(row[key]), row["canonical"])
                if int(row["id"]) >= 2:
                    self.assertEqual(row["canonical"].split("_")[0], row["legacy"].split("_")[0])
            with patch.object(vision, "_detect", side_effect=ValueError):
                with self.assertRaises(ValueError):
                    vision.detect(np.empty(0), conf=.12)
            self.assertEqual(vision._thresholds, (.45, .45))
