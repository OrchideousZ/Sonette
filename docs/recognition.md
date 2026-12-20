# 混合识别与 YOLO 类别迁移

## 一帧内如何决策

[局部规则](../assets/share/recognition.json)指定了固定控件的搜索区、变体和前置条件。[场景表](../assets/share/scene_defs.json)只消费识别后的标签。资源按当前语言、share、cn 的顺序解析，语言目录的同名 JSON 会替换整张规则表。

- `System_btn_login` 先校验左下角年龄标识的蓝色占比和右侧工具栏图标，再匹配三个 START 模板中最相似的一个。绿色舞台的椅子在 START 出现前也曾得到 0.85 分，单看主模板不够可靠。
- `System_btn_shut` 目前只配置了登录公告的关闭样式。先检查面板底色，再定位右上角的 X。其他页面要单独验证控件样式和上下文。
- `MAIN_MENU` 仍需 YOLO 检出 `System_btn_enter_wilderness` 和至少一个次级入口。模板可以在不加载模型的情况下单独查询。完整登录任务需要启用 YOLO。

本次实测为国服 16:9。其他服若缺少 12+ 标识、使用不同公告皮肤或存在黑边，需要按实际画面校准。模板取自本机登录画面的小区域。

## 使用接口

```python
from service import Engine, load_config

with Engine(load_config()) as engine:
    frame = engine.screencap()
    hits, scene = engine.scan(frame)
    start = engine.find("System_btn_login", frame)
    bubbles = engine.find_all("Wilderness_bubble_bond", frame)
    has_mail = engine.appear("System_btn_enter_mail", frame)
```

`scan` 保存本帧结果供 `click_label` 使用。单目标查询不会更新这份缓存，未传图像时会重新截图。`appear_then_click` 单独截取新帧并点击命中的目标。页面发生变化后应重新扫描。

返回结果包含 `label`、`source`、`conf`、`box` 和 `center`。框和中心点使用原图像素。配置中的 ROI 是 640×360 基准画面的左、上、右、下，右下边界不包含在区域内。

| source | 算法和分值 | 返回数量 |
|---|---|---|
| template | 亮度归一化互相关，参考 MAA Matcher 和 StarRailCopilot 的 match_template_luma | 每个规则取最佳框 |
| color | 每通道偏差均在容差内的像素占比，配置为 RGB，输入图像为 BGR | 命中后返回整个 ROI |
| yolo | 现有 TFLite 模型分数 | 保留 NMS 后的多目标结果 |

仅对小范围 ROI 使用逐位置模板搜索。Pillow 负责读 PNG 和对搜索区缩放，C++ 负责匹配。色块规则的 ROI 应限定在实际可点区域内。不同算法的分数不可直接比较。规则接管同名标签后，即使前置条件失败，YOLO 也不能绕过限制。未接管的目标继续用 YOLO。查询参数 `conf` 只改变当次 YOLO 推理，模板与颜色使用规则阈值。

可独立配置色块，也可把它放在 `guards` 中。下面用合成颜色演示字段含义，实际阈值需要采样。

```json
{
  "type": "color",
  "roi": [10, 10, 18, 18],
  "rgb": [220, 50, 40],
  "tolerance": 25,
  "threshold": 0.3
}
```

## 当前 68 类与下版建议

[逐类清单](../models/label_plan.csv)记录原始 ID、旧名、规范名、建议和理由。Service 读取其中的 legacy、alias 与 canonical 三列做别名转换。请随模型一起分发该文件。原始 [labels.txt](../models/labels.txt) 仍与当前模型绑定。`Vision.label` 保留原名，`Engine` 使用规范名，查询和点击兼容旧名。

标签沿用 `模块_功能组_对象或动作[_状态或序号]`。模块首字母大写，其余字段小写。先按功能归属查找，再区分对象和状态。识别方式记录在 `source`，切换算法时标签不变。

| 标签 | 含义 |
|---|---|
| `System_btn_enter_wilderness` | 系统导航里的荒原入口 |
| `System_combat_auto_on` | 系统战斗功能的自动开启状态 |
| `Wilderness_well_gather` | 荒原好梦井的收取动作 |
| `Wilderness_factory_gather` | 荒原魔精工厂的收取动作 |

模型原名只校正两处。ID 28 用 `System_candy_eat_bear_num` 补齐分词，ID 59 用 `Wilderness_well_entrance` 修正拼写。ID 0、1 在确认归属前继续使用占位名。上一版短名列在 `alias`，只用于兼容已有配置和调用。

| 下一轮训练建议 | 数量 | 原因 |
|---|---:|---|
| 保留 | 22 | 6 个首页锚点、13 个动态目标、3 个跨背景弹窗 |
| 模板替代候选 | 25 | 固定位置和形态的控件。当前已配置登录和公告两个目标 |
| 颜色或状态模板候选 | 6 | 红点、自动与复现开关的开关态、关卡选中标记 |
| 选项组替代候选 | 8 | 倍数和打捞时长各 4 项，先确认选项组再区分数字 |
| OCR 替代候选 | 5 | 数量、剩余值、主线卷名、章节与关卡编号。OCR 尚未接入 |
| 待核实 | 2 | 旧导出的名称表少两行，ID 0、1 为推测占位，缺少训练集原始映射 |

保留 `Wilderness_well_produce` 的依据是旧 Sonette 的荒原任务会按纵坐标排序多个打捞按钮。若按固定位置处理，可能在选项数量变化时选错目标。涉及体力消耗的选择还需验证状态和数字。

移出候选不代表可以立即删除。先补齐各自的替代规则，在新旧版本的独立截图和实机上验证漏检、误点、点击区域，再确定训练类别。导出下一版时同步重映射训练标注的类别 ID、标签文件和模型，禁止直接删改当前标签行号。除本次登录涉及的目标外，其余建议依据旧任务和标签语义，尚未逐类实测。

## 主线章节与选关设计（待实测）

把目标表示为卷、章、关卡编号和难度。按语言维护卷章关系、标题别名与可选模板，不为每个新章节单独增加模型类别。

1. 在列表区域读取卷名、章号或标题。文字被美术字或背景干扰时，用对应模板定位。心相入口单独验证。
2. 在地图区域读取完整关卡编号。纯数字按页面规则统一前导零，保留字母和关卡后缀，避免把 1 匹配到 11。未找到时有限翻页，重复画面或多个候选无法区分时停止。
3. 使用文字框和节点的相对位置点击，再用高亮或选中标记确认。进入详情后复核章节、关卡号和难度，无法确认时不启动战斗。

先用多章多难度截图验证文字可读性与定位误差。如果文字和节点偏移不稳定，保留通用的 System_node_stage 做定位，OCR 负责判断关卡身份。
