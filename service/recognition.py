"""在同一帧上合并局部图像匹配和全屏 YOLO，所有结果统一为设备像素。"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image

from service.hal import ImageMatcher
from service.labels import canonical
from service.scene import DEFAULT_ASSETS_ROOT


class Recognizer:
    def __init__(self, lang="cn", root=None, dll_path=None):
        root = Path(root or DEFAULT_ASSETS_ROOT)
        self._dirs = (root / lang, root / "share", root / "cn")
        self.matcher = ImageMatcher(dll_path)
        config = next((d / "recognition.json" for d in self._dirs if (d / "recognition.json").is_file()), None)
        spec = json.loads(config.read_text(encoding="utf-8-sig")) if config else {}
        self.width, self.height = spec.get("size", (640, 360))
        self.rules = {canonical(name): rule for name, rule in spec.get("rules", {}).items()}
        self.templates = {}
        config = next((d / "ocr.json" for d in self._dirs if (d / "ocr.json").is_file()), None)
        ocr = json.loads(config.read_text(encoding="utf-8-sig")) if config else {}
        self.ocr_size = ocr.get("size", (1280, 720))
        self.ocr_rules = ocr.get("scenes", {})
        rw, rh = self.ocr_size
        for rules in self.ocr_rules.values():
            for rule in rules:
                if not 0 < rule["threshold"] <= 1 or "value" not in re.compile(rule["pattern"]).groupindex:
                    raise ValueError(f"无效 OCR 阈值或缺少 value 组: {rule['label']}")
                for x, y, x2, y2 in rule["regions"]:
                    if not (0 <= x < x2 <= rw and 0 <= y < y2 <= rh):
                        raise ValueError(f"无效 OCR 区域: {rule['label']}")
        for name, rule in self.rules.items():
            for region in [rule, *rule.get("guards", [])]:
                self._prepare(name, region)

    def scene_values(self, frame, scene, read):
        """场景已确定后，仅从原帧指定区域提取完整匹配的整数。"""
        h, w = frame.shape[:2]
        rw, rh = self.ocr_size
        for rule in self.ocr_rules.get(scene, ()):
            for x, y, x2, y2 in rule["regions"]:
                box = (round(x*w/rw), round(y*h/rh), round(x2*w/rw), round(y2*h/rh))
                if box[0] >= box[2] or box[1] >= box[3]:
                    continue
                hit = read(frame, box)
                if not rule["threshold"] <= hit["conf"] <= 1:
                    continue
                text = unicodedata.normalize("NFKC", hit["text"]).strip()
                match = re.fullmatch(rule["pattern"], text)
                if match:
                    # 可选单位缺省时取零，例如只有分钟时剩余整小时为零。
                    value = int(match["value"] or 0)
                    if "max" not in rule or value <= rule["max"]:
                        yield dict(hit, label=canonical(rule["label"]), value=value)

    def _prepare(self, name, region):
        x, y, x2, y2 = region["roi"]
        if not (0 <= x < x2 <= self.width and 0 <= y < y2 <= self.height
                and 0 < region["threshold"] <= 1):
            raise ValueError(f"无效 ROI 或阈值: {name}")
        if region["type"] == "color":
            return
        if region["type"] != "template" or not region.get("images"):
            raise ValueError(f"未知算法或缺少模板: {name}")
        for filename in region["images"]:
            path = next((d / filename for d in self._dirs if (d / filename).is_file()), None)
            if not path:
                raise FileNotFoundError(filename)
            with Image.open(path) as im:
                if im.width > x2 - x or im.height > y2 - y:
                    raise ValueError(f"模板超出搜索区: {filename}")
                self.templates[filename] = np.asarray(im.convert("RGB"))[:, :, ::-1].copy()

    @staticmethod
    def _result(name, score, box, source):
        x, y, x2, y2 = box
        return dict(label=name, conf=float(score), box=box, center=((x+x2)//2, (y+y2)//2), source=source)

    def _local(self, frame, name, rule):
        h, w = frame.shape[:2]

        def project(box):
            x, y, x2, y2 = box
            return [round(x*w/self.width), round(y*h/self.height),
                    round(x2*w/self.width), round(y2*h/self.height)]

        def crop(region):
            x, y, x2, y2 = project(region["roi"])
            return frame[y:y2, x:x2]

        def color(region):
            pixels = crop(region)
            return self.matcher.color(pixels, region["rgb"], region["tolerance"]) if pixels.size else 0

        if rule["type"] == "color":
            score = color(rule)
            if score >= rule["threshold"]:
                return self._result(name, score, project(rule["roi"]), "color")
            return None

        x, y, x2, y2 = rule["roi"]
        pixels = crop(rule)
        if not pixels.size:
            return None
        # 缩放只处理搜索区，各通道独立插值，仍按 BGR 排列。
        roi = np.asarray(Image.fromarray(pixels).resize((x2-x, y2-y), Image.Resampling.LANCZOS))
        best = None
        for filename in rule["images"]:
            template = self.templates[filename]
            dx, dy, score = self.matcher.template(roi, template)
            if score >= rule["threshold"] and (not best or score > best["conf"]):
                th, tw = template.shape[:2]
                box = project([x+dx, y+dy, x+dx+tw, y+dy+th])
                if box[0] < box[2] and box[1] < box[3]:
                    best = self._result(name, score, box, "template")
        return best

    def scan(self, frame, vision=None, conf=None, targets=None):
        """规则接管同名目标，未配置的目标交给 YOLO。限定 targets 时只跑必要算法。"""
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8 or not frame.size:
            raise ValueError("需要非空 uint8 BGR 帧")
        names = None if targets is None else {canonical(n) for n in targets}
        results = []
        for name, rule in self.rules.items():
            if names is None or name in names:
                if any(self._local(frame, name, guard) is None for guard in rule.get("guards", [])):
                    continue
                hit = self._local(frame, name, rule)
                if hit:
                    results.append(hit)
        if vision is not None and (names is None or names.difference(self.rules)):
            for x1, y1, x2, y2, score, cls in vision.detect(frame, conf=conf):
                name = canonical(vision.label(int(cls)))
                if name in self.rules or (names is not None and name not in names):
                    continue
                h, w = frame.shape[:2]
                box = [max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))]
                if box[2] > box[0] and box[3] > box[1]:
                    results.append(self._result(name, score, box, "yolo"))
        return results
