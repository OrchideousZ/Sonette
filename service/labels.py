"""旧模型标签到业务层名称的单向映射。模型输出行序不变。"""
import csv
from pathlib import Path

with (Path(__file__).resolve().parents[1] / "models/label_plan.csv").open(encoding="utf-8-sig") as file:
    _aliases = {
        row[key]: row["canonical"]
        for row in csv.DictReader(file)
        for key in ("legacy", "alias")
    }


def canonical(name: str) -> str:
    return _aliases.get(name, name)
