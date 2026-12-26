""" *********************************************************************************
 * File:    state_wilderness.py
 * Brief:   荒原日常收取
 * Language:Python
 * Model:   Sonette
 * Version: Ver0.01
********************************************************************************* """
from __future__ import annotations

""" ************************************import*********************************** """
import time

from app.registry import register
from app.state import POPUP_PRIORITY, State, StateError

""" ************************************macro************************************ """
BACK = "System_btn_back"
HOME = "System_btn_home"
SKIP = "System_btn_skip"
DELIVER = "Wilderness_trade_deliver"
MAP = "WILDERNESS_MAP"
MAIN = "MAIN_MENU"
POLL_INTERVAL_S = 0.5
MAX_IDLE = 60
MAX_REPEAT = 8
RETURN_LABELS = {BACK, HOME, "Wilderness_factory_assign_done", "Wilderness_trade_completed"}

# 子页锚点由场景表提供。入口按钮与进入后的页面分开确认。
PAGES = {
    "WILDERNESS_HALL": "hall",
    "WILDERNESS_WELL": "well",
    "WILDERNESS_WELL_GATHER": "well",
    "WILDERNESS_WELL_FISHING": "well",
    "WILDERNESS_FACTORY": "factory",
    "WILDERNESS_TRADE": "trade",
}
ENTRIES = {
    "hall": ("Wilderness_hall_entrance", "Wilderness_hall_locate"),
    "well": ("Wilderness_well_entrance",),
    "factory": ("Wilderness_factory_entrance",),
    "trade": ("Wilderness_trade_entrance",),
}

""" ************************************class************************************ """
""" *****************************************************
* Class Name:   WildernessState
* Description:  古厅、奖励与好感、好梦井、魔精工厂和可选订单
* Note:         一帧至多一次操作，返回首页后才结束任务
***************************************************** """
@register
class WildernessState(State):
    name = "wilderness"
    description = "收取荒原资源与好感，处理好梦井、魔精工厂和可选订单"

    def __init__(self, engine, timeout_s: float | None = None) -> None:
        """读取荒原开关和任务总时限。"""
        super().__init__(engine)
        cfg = engine.config.get("wilderness", {})
        self.steps = ["hall", "rewards"]
        if cfg.get("fish_well", True):
            self.steps.append("well")
        if cfg.get("gather_factory", True):
            self.steps.append("factory")
        if cfg.get("deliver_orders", False) is True:
            self.steps.append("trade")
        default = engine.config.get("app", {}).get("wilderness_timeout_s", 300)
        self.timeout_s = float(default if timeout_s is None else timeout_s)

    """ ***********************************************************
    * Function:    run
    * comment:     允许从首页、地图或已识别的子页开始
    *********************************************************** """
    def run(self) -> None:
        deadline = time.monotonic() + self.timeout_s
        self.pending = self.steps.copy()
        # active 可在导航途中设置，只有确认子页后返回地图才结算该项。
        self.active: str | None = None
        self.inside = False
        self.visited = False
        self.sent: set[str] = set()
        self.last_action = None
        self.repeats = 0
        self.stable = 0
        previous = None
        idle = 0
        last_scene = "未知"
        if not self.stopped and self.timeout_s > 0:
            self._ensure_game_running()

        while not self.stopped and time.monotonic() < deadline:
            hits, scene = self.engine.scan()
            if self.stopped or time.monotonic() >= deadline:
                break
            name = scene["name"] if scene else None
            if name and name != last_scene:
                self.logger.info("当前场景: %s", name)
                last_scene = name

            # 同一帧按功能标签分组，保留重复目标和原图坐标。
            self.targets: dict[str, list[dict]] = {}
            for hit in hits:
                self.targets.setdefault(hit["label"], []).append(hit)
            signature = (name, frozenset(self.targets))
            self.stable = self.stable + 1 if previous == signature else 1
            previous = signature

            if scene and int(scene.get("priority", 0)) >= POPUP_PRIORITY:
                self._guard(name)
                # 只有看见交付后的奖励才允许提交下一单。
                if self.active == "trade" and name == "POPUP_GET_ITEM":
                    self.sent.discard(DELIVER)
                self._handle_popup(scene)
                idle = 0
                previous = None
                continue
            if name in (MAIN, MAP) and self.inside and self.active:
                self._finish(self.active)
            if name == MAIN and self.visited and not self.pending:
                self.logger.info("荒原任务结束，已确认主界面")
                return

            if self._step(name):
                previous = None
                idle = 0
            else:
                idle += 1
                if idle >= MAX_IDLE:
                    raise StateError(f"荒原无进展，最后场景: {last_scene}，目标: {self.active or self.pending}")
                self.sleep(POLL_INTERVAL_S)

        reason = "收到停止请求" if self.stopped else f"超时({self.timeout_s:g}s)"
        raise StateError(f"荒原{reason}，最后场景: {last_scene}，目标: {self.active or self.pending}")
    # end of function "run"

    def _guard(self, action: str) -> None:
        """限制同一动作连续重放，避免卡在失效入口或弹窗。"""
        self.repeats = self.repeats + 1 if action == self.last_action else 1
        self.last_action = action
        if self.repeats > MAX_REPEAT:
            raise StateError(f"荒原连续操作无进展: {action}")

    def _click(self, label: str, delay: float = 1.0) -> bool:
        """只操作本次扫描命中的目标。"""
        if label not in self.targets:
            return False
        self._guard(label)
        self.logger.info("荒原点击: %s", label)
        return self.engine.click_label(label, sleep=delay)

    def _once(self, label: str, delay: float = 1.0) -> bool:
        """单轮只发送一次，防止过渡帧重复提交。"""
        if label in self.sent or not self._click(label, delay):
            return False
        self.sent.add(label)
        return True

    def _back(self) -> bool:
        """优先逐级返回，首页按钮作为后备。"""
        return self._click(BACK) or self._click(HOME)

    def _finish(self, step: str) -> None:
        """移除已处理的子任务，保留其他未完成的步骤。"""
        if step in self.pending:
            self.pending.remove(step)
        self.active = None
        self.inside = False

    """ ***********************************************************
    * Function:    _step
    * comment:     先处理已知场景，再处理当前子任务的过渡画面
    *********************************************************** """
    def _step(self, name: str | None) -> bool:
        if name == MAIN:
            return self._click("System_btn_enter_wilderness", 2)
        if name == MAP:
            self.visited = True
            return self._map()
        if name == "LOGIN_MENU":
            return self._click("System_btn_login", 4)

        if name in PAGES:
            self.visited = True
            self.active = PAGES[name]
            self.inside = True
            if self.active not in self.pending:
                return self._back()
        elif name == "WILDERNESS_BOND":
            self.active = "rewards"
        elif name is not None:
            return False

        if self.active == "rewards":
            for label in ("Wilderness_bond_next", "Wilderness_bond_interact", SKIP):
                if self._click(label):
                    return True
        elif self.active == "hall":
            if self._click("Wilderness_hall_gather"):
                return True
        elif self.active == "well":
            if self._well(name):
                return True
        elif self.active == "factory":
            if self._factory():
                return True
        elif self.active == "trade" and "trade" in self.pending and DELIVER in self.targets:
            self.inside = True
            return self._once(DELIVER)

        # 空古厅等页面可能只剩返回键。仅在已导航到子页后允许恢复。
        if not name and self.targets.keys() - RETURN_LABELS:
            return False
        if self.active and self.stable >= 2:
            if name == "WILDERNESS_WELL_FISHING" and self._click("System_btn_cancel"):
                return True
            if not self._back():
                return False
            if self.active != "rewards":
                self.inside = True
            return True
        return False

    def _map(self) -> bool:
        """按顺序分发。等待地图稳定后再判定没有奖励或入口未开放。"""
        while self.pending:
            step = self.pending[0]
            if step == "rewards":
                for label in ("Wilderness_award", "Wilderness_bond_max", "Wilderness_bubble_bond"):
                    if self._click(label, 1.5):
                        self.active = step
                        return True
            else:
                for label in ENTRIES[step]:
                    if label not in self.targets:
                        continue
                    if self._once(label, 2):
                        self.active = step
                        return True
                    break
                if self.active != step and step in ("factory", "trade"):
                    if self._once("Wilderness_company_expand"):
                        return True

            if self.stable < 2:
                return False
            if step != "rewards":
                if self.active == step and self.stable < 5:
                    return False
                self.logger.warning("未确认进入 %s，跳过该项", step)
            self._finish(step)
        return self._back()

    def _well(self, name: str | None) -> bool:
        """先收馈赠并跳过动画。缺少同帧读数时不发起打捞。"""
        if self._click("Wilderness_well_gather", 2) or self._click(SKIP):
            return True
        if name == "WILDERNESS_WELL_FISHING":
            if "fishing" in self.sent:
                return False
            count = self._fishing_count()
            buttons = self.targets.get("Wilderness_well_produce", [])
            rows = self.targets.get("Wilderness_well_option", [])
            tiers = [self.targets.get(f"Wilderness_well_time_{i}", []) for i in range(1, 5)]
            if count and len(buttons) == 1 and not rows and not any(tiers):
                return self._once("Wilderness_well_produce", 2)
            target = self._fishing_target(count, buttons, rows, tiers)
            if target:
                self.logger.info("好梦井打捞 %d 次", count)
                self.sent.add("fishing")
                self.engine.tap_box(*target["box"])
                self.sleep(1)
                return True
            if self.stable == 2:
                self.logger.info("打捞条件不足或无法确认，保留罐头")
            return False
        if "fishing" in self.sent or any(f"Wilderness_well_time_{i}" in self.targets for i in range(1, 5)):
            return False
        return self._once("Wilderness_well_locate", 2)

    def _fishing_count(self) -> int:
        """每四小时一档，最多四档。只接受同帧唯一的整数读数。"""
        cans = self.targets.get("Wilderness_well_cans", [])
        hours = self.targets.get("Wilderness_well_refresh_hours", [])
        if len(cans) != 1 or len(hours) != 1:
            return 0
        stock, remaining = cans[0].get("value"), hours[0].get("value")
        if type(stock) is not int or type(remaining) is not int:
            return 0
        return max(0, min(4, stock, remaining // 4))

    def _fishing_target(self, count, buttons, rows, tiers) -> dict | None:
        """核对面板文字与检测框，避免把入口或缺失的档位当成选项。"""
        if not count:
            return None
        if len(buttons) == 1:
            rows = sorted(rows, key=lambda item: item["center"][1])
            if [row.get("value") for row in rows] != [1, 2, 3, 4]:
                return None
            for row, tier in zip(rows, tiers):
                if len(tier) > 1:
                    return None
                if tier:
                    x, y = row["center"]
                    left, top, right, bottom = tier[0]["box"]
                    if not (left <= x < right and top <= y < bottom):
                        return None
        elif len(buttons) == 4 and not rows and not any(tiers) and all(
                hit.get("source") != "ocr" for hit in self.targets["Wilderness_well_cans"]):
            # 兼容直接提供四个独立打捞按钮及结构化读数的识别器。
            rows = sorted(buttons, key=lambda item: item["center"][1])
        else:
            return None
        if any(a["box"][3] > b["box"][1] for a, b in zip(rows, rows[1:])):
            return None
        return rows[count - 1]

    def _factory(self) -> bool:
        """收取产出，选择最少库存，确认批量放入，再处理魔精分派。"""
        if self._click("Wilderness_factory_gather", 2):
            return True
        if self._click("Wilderness_factory_collect_next"):
            return True
        cards = self.targets.get("Wilderness_factory_card", [])
        if cards:
            cards = sorted(cards, key=lambda item: item["center"][0])
            if len(cards) == 1:
                return self._click("Wilderness_factory_card")
            self._guard("滑动魔精名片")
            self.engine.swipe(*cards[0]["center"], *cards[-1]["center"], duration_ms=1000)
            self.sleep(1)
            return True

        # 只有明确识别到最少库存选项时才允许提交，不能按检测器输出顺序猜产品。
        least = "Wilderness_factory_least"
        confirm = "Wilderness_factory_batch_confirm"
        if least in self.targets:
            return len(self.targets[least]) == 1 and self._once(least)
        if confirm in self.targets:
            return least in self.sent and len(self.targets[confirm]) == 1 and self._once(confirm)
        select = "Wilderness_factory_product_select"
        if select in self.targets:
            return (len(self.targets[select]) == 1 and "Wilderness_factory_produce" in self.sent
                    and least not in self.sent and self._once(select))
        if "Wilderness_factory_produce" in self.targets or "Wilderness_factory_assign" in self.targets:
            return self._once("Wilderness_factory_produce") or self._once("Wilderness_factory_assign")
        return self._once("Wilderness_factory_locate")
# end of class "WildernessState"
""" End of File - state_wilderness.py """
