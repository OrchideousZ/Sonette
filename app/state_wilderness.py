"""荒原状态: 好感气泡 + 古厅收菜 + 好梦井打捞 + 魔精工厂, 完成后回主界面。

目标流程(参考 Sonette tasks/wilderness.py):
    0. 弹窗优先(priority>=10 的场景先处理掉);
    1. 主界面 → 进入荒原;
    2. 好感气泡: 点气泡 → 推进剧情 → 返回;
    3. 古厅: 收取资源 → 滑动分派魔精名片;
    4. 好梦井: 读罐头数/刷新倒计时(OCR) → 决定打捞次数 → 点第 N 个打捞按钮;
    5. 魔精工厂: 收菜 + 生产;
    6. 全部完成 → 回主界面。

与旧实现的关键差异(架构目标):
    · 不再自己做 _scale_box / scale_coord —— 坐标一律走 engine 的 _ref 接口;
    · 场景判定来自 service 的 scan(), 而不是在状态里遍历 detections 拼条件。
"""

from __future__ import annotations

from app.registry import register
from app.state import State


@register
class WildernessState(State):
    name = "wilderness"
    description = "收取荒原: 好感气泡 / 古厅 / 好梦井 / 魔精工厂"

    def run(self) -> None:
        raise NotImplementedError(
            "wilderness 状态尚未实现。需要 service 层先具备 screencap + 场景识别 + OCR, "
            "再按上面的流程补 run()。"
        )
