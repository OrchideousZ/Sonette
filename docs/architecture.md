# Sonette_Multi 架构

> 目标：**HAL 永不随游戏版本更新，service 薄，app 只写状态机。**
> 多语言（multi）= 同一套代码支持 cn / en / jp / kr / tw 服务器与客户端语言。

---

## 1. 分层与依赖方向

```
┌─ main.py ────────────────────────────────────────────────┐
│  组合根: 解析配置 → 建 Engine → 取状态 → 跑               │
└──────────────┬───────────────────────────────────────────┘
               │
┌──────────────▼───────────────────────────────────────────┐
│  app/        状态机(业务)                                 │
│  state_login / state_wilderness / ...                     │
│  只认识 service.Engine, 不认识 ctypes / handle / DLL      │
└──────────────┬───────────────────────────────────────────┘
               │
┌──────────────▼───────────────────────────────────────────┐
│  service/    中间层(能力 + 数据 + 语言)                    │
│  engine.py   统一门面(tap/swipe/scan/ocr 都从这里进)      │
│  hal.py      唯一加载 sonette_control.dll 的地方          │
│  config.py   配置合并                                     │
└──────────────┬───────────────────────────────────────────┘
               │  C ABI (ctypes)
┌──────────────▼───────────────────────────────────────────┐
│  HAL/        底层(C++), 编译成 sonette_control.dll        │
│  动作: tap / long_press / swipe / screencap / (future) press│
│  视觉: YOLO (TFLite)、区域模板匹配、颜色识别               │
│  只认坐标与像素, 不认识游戏、不认识文字、不认识任务       │
└──────────────┬───────────────────────────────────────────┘
               │
             设备 (adb / 未来的 nemu_ipc / Win32)
```

**依赖只能单向向下。** 反向依赖（HAL 调 Python、app import hal）一律视为设计错误。

---

## 2. 目录结构

```
Sonette_Multi/
├─ main.py                     # 入口(组合根)
├─ config.json                 # 用户配置(默认 JSON; 也可用 config.yaml + PyYAML)
├─ requirements.txt
│
├─ HAL/                        # ① 底层: C++ 源码 + 编译产物
│  ├─ interface.h              #   唯一对外 C ABI(稳定)
│  ├─ internal/
│  │  ├─ device.h              #   内部: 控制器状态 + 共享机制声明
│  │  ├─ device.cpp            #   adb 定位 / 常驻 shell / 坐标换算 / 拟人化
│  │  ├─ vision.h              #   内部: 视觉模块状态 + TFLite 函数表
│  │  ├─ vision.cpp            #   TFLite 动态加载 / 预处理 / 推理 / NMS
│  │  ├─ image.h               #   内部: 图像编解码声明
│  │  └─ image.cpp             #   PNG 解码(WIC, 零第三方依赖)
│  ├─ click.cpp                #   点击、长按
│  ├─ swipe.cpp                #   滑动
│  ├─ match.cpp                #   亮度模板匹配 / 颜色占比
│  ├─ vision.cpp               #   YOLO 模型加载与检测(对外 C ABI)
│  ├─ CMakeLists.txt
│  ├─ tests/                   #   fake_adb + control_smoke + vision_smoke + screencap_smoke
│  ├─ bin/                     #   sonette_control.dll + tensorflowlite_c.dll
│  └─ build/                   #   中间文件(不入库)
│
├─ service/                    # ② 中间层: Python
│  ├─ __init__.py              #   只导出 Engine / Control / HalError / load_config
│  ├─ engine.py                #   门面: app 唯一入口
│  ├─ hal.py                   #   设备控制 ctypes 绑定(全工程唯一加载 DLL 的地方)
│  ├─ recognition.py           #   区域匹配与 YOLO 结果合并
│  ├─ labels.py                #   旧标签别名与规范名
│  ├─ vision.py                #   视觉 ctypes 绑定(YOLO 检测)
│  ├─ config.py                #   配置加载与默认值
│  ├─ scene.py                 #   场景判定(集合运算, 定义来自 assets/)
│  └─ (future) ocr.py                    #   文字识别
│
├─ app/                        # ③ 状态机: Python
│  ├─ state.py                 #   State 基类
│  ├─ registry.py              #   自动发现 state_*.py
│  ├─ state_login.py
│  └─ state_wilderness.py
│
├─ assets/                     # ④ 数据(不属于任何层; 多语言资源在这里)
│  ├─ cn/ en/ jp/ kr/ tw/
│  └─ share/                   #   语言无关资源
│
├─ models/                     # 模型(yolo / ocr), 由 HAL 加载
├─ docs/                       # 设计文档
└─ Ref/                        # 参考工程(不入库/不作为依赖)
```

---

## 3. 各层契约

### 3.1 HAL（C++）

| 项 | 约定 |
|---|---|
| 对外接口 | 只有 `HAL/interface.h` 的 C ABI；`internal/` 不得被外部包含 |
| 语言边界 | 无文本、无 i18n、无游戏知识。只处理坐标、像素、字节 |
| 坐标 | 分辨率换算在本层完成（`_ref` 接口），上层禁止乘比例 |
| 错误 | 返回 `SonetteStatus` 负数；失败原因用 `strgHAL_Device_GetLastError()` 取中文描述 |
| 线程 | 单 handle 内部串行；可跨线程调用 |
| 生命周期 | `pgHAL_Create_Controller()` 失败也返回 handle（错误靠 status 查），用完必须 `vgHAL_Destroy_Controller()` |
| 命名 | 静态函数 `u8sHAL_<模块>_<动作>`；导出函数 `u8gHAL_<模块>_<动作>`；`_Ref` 后缀 = 参考坐标系版本 |
| 模型 | INT8 量化。当前 best_int8.tflite 的外部输入输出为 Float32，HAL 按张量实际类型处理 INT8 或 Float32。输入 [1,H,W,3]，输出 [1,4+C,N] 时校验标签数 C，另兼容 [N,6] |
| 截图通道 | 对齐 MAA：`AUTO` 首次截图时逐个实测选最快；`PNG`（`exec-out screencap -p`）、`RAW`（`exec-out screencap`，12 或 16 字节头 + 像素）、`NEMU`（MuMu 12 的 shell/adb.exe 同目录下使用 sdk/external_renderer_ipc.dll，按 .nemu 端口转发匹配实例，读取默认显示屏）。`GetScreencapMethod` 可查当前通道，`GetScreencapCost` 给出耗时 |
| 产物 | `HAL/bin/sonette_control.dll`，静态链接运行时，只依赖 KERNEL32/msvcrt |

**为什么是 C ABI 而不是 pybind11**
1. 与已有 `yolo_bridge` 的 ctypes 约定一致，不新增依赖；
2. 不绑 CPython 版本 —— HAL 承诺"编译一次，长期不更新"；
3. 将来接 Rust / 其它语言不需要重设计（MAA `AsstCaller.h` 同思路）。

**后端策略**：第一版只做 ADB（唯一"任何模拟器/真机都通、不需要推二进制"的后端）。
`nemu_ipc` / `minitouch` / `Win32 直连 PC 端` 后续以同样 handle 形态替换 `internal/device.cpp` 的 Shell 实现，`click.cpp` / `swipe.cpp` 不动。

### 3.2 service（Python）

| 项 | 约定 |
|---|---|
| 对外 | `Engine`（门面）、`load_config`、`HalError` |
| 唯一性 | `hal.py` 是全工程唯一 `import ctypes` / 加载 DLL 的地方 |
| 职责 | 把 HAL 的"命令"包装成业务友好的方法；持有当前语言上下文；统一识别与场景判定 |
| 禁止 | 不写状态流程（app 的事）；不解析具体按钮语义（assets 的事） |

`Engine` 当前能力：`tap / tap_box / tap_ref / tap_box_ref / long_press / swipe / swipe_ref / screencap / scan / click_label / is_app_running / launch_app / sleep`。
`screencap()` 返回 `(H, W, 3) uint8 BGR`（`np.frombuffer` 零拷贝视图）。
`scan()` 一帧完成"截图 → 检测 → 场景判定"，返回 `(detections, scene)`；框统一使用原图像素。详见[混合识别与标签迁移](recognition.md)。
场景定义在 `assets/share/scene_defs.json`（无语言差异），按 `assets/<lang>/ → share/ → cn/` 降级查找。
当前场景为 `LOGIN_MENU`、`POPUP_ANNOUNCEMENT` 和 `MAIN_MENU`。
待补：`ocr()`。

### 3.3 app（Python）

| 项 | 约定 |
|---|---|
| 对外 | `State` 子类，`@register` 注册，`name` 唯一 |
| 职责 | 只写"怎么玩"：读当前场景 → 决定下一步动作 |
| 依赖 | 只能 `self.engine.xxx()`；不许 import `service.hal`、不许 `import ctypes` |
| 发现 | `app/state_*.py` 由 `registry.load_all()` 自动导入，新增状态不用改 main |

### 3.4 main（Python）

组合根：解析命令行 → 加载配置 → 初始化日志 → 建 `Engine` → 按名字取 `State` → 执行。
不写业务逻辑。

---

## 4. 多语言架构（这是 "multi" 的含义）

### 4.1 分层归属

| 层 | 是否与语言相关 | 说明 |
|---|---|---|
| HAL | **否** | 只认坐标/像素，天然语言无关 —— 这是它"永不更新"的前提 |
| app | **否** | 只写语义 key（`System_btn_enter_wilderness`），不写界面文字 |
| service | **是（唯一）** | 持有 `config["lang"]`，负责把 key 解析到对应语言的资源 |
| assets | **是** | 按语言分目录存放 |

### 4.2 资源解析规则

```
请求 assets://scene/MAIN_MENU
  → assets/<lang>/scene/...      命中则用
  → assets/share/scene/...       语言无关的公共资源
  → assets/cn/scene/...          最终兜底(SRC 的 lang → share → cn 降级)
```

- 新增语言 = 新增 `assets/<kr>/` 目录，**代码零改动**；
- OCR 语言跟随 `config["lang"]`，不在 app 里硬编码；
- 语言相关的模板图（按钮文案不同）放各自目录，纯图标模板放 `share/`。

### 4.3 推论

因为 HAL 无文本、app 无语料，**换语言不需要碰 HAL，也不需要重编译**。
42 天活动更新时，最坏情况也只是新增 `assets/<lang>/` 下的 JSON + 少量 PNG。

---

## 5. 坐标系

| 接口后缀 | 坐标系 | 谁用 |
|---|---|---|
| `_px` | 设备像素（截图 / YOLO 检出框） | service 内部、识别结果直接喂 |
| `_ref` | 1920×1080 参考系 | 手写常量（如 Sonette 的 `WELL_REFRESH_ROI_BOX`） |

**换算只发生在 HAL 内部**。`app` 层出现 `* 1280 / 1920` 这类代码即为越层。

拟人化默认开启：框内取中心 60% 随机点 + ±2 抖动（对齐 Sonette `random_point_in_box` / `core/control.py`）。

---

## 6. 错误与日志

- HAL 返回负数状态码；`service.hal` 统一翻译成 `HalError(code, message, operation)`；
- `main` 只捕获 `HalError`（设备层）与 `NotImplementedError`（状态未实现），返回不同退出码；
- 日志：`main` 配置 `logging`，各层用 `logging.getLogger("service.x")` / `"app.x"` 分层命名；
- 所有中文提示优先说明**下一步该做什么**（例如"未找到 adb：请设置 ADB_PATH 或把 adb 加入 PATH"）。

---

## 7. 构建与运行

```powershell
# HAL (MinGW / MSVC 均可; 本项目在 MinGW-w64 16.2 上验证)
cmake -S HAL -B HAL/build -G Ninja
cmake --build HAL/build
# 产物: HAL/bin/sonette_control.dll

# 离线自测(不需要真机)
HAL/bin/fake_adb.exe 由 CMake 一并产出
HAL/bin/control_smoke.exe HAL/bin/fake_adb.exe

# 运行
python main.py --list
python main.py --state login --serial 127.0.0.1:16384
```

> MinGW 注意：必须 `-static`（已在 CMakeLists 处理），否则 DLL 依赖 `libwinpthread-1.dll`，
> Python ctypes 加载时报 "Could not find module (or one of its dependencies)"。

---

## 8. 更新策略（42 天周期）

| 层 | 变更频率 | 更新方式 | 单次体积 |
|---|---|---|---|
| HAL | 几乎不变 | 重编译二进制 | 0 |
| service | 低 | git 增量 `.py` | KB |
| app | 42 天 | git 增量 `.py` | KB |
| assets | 42 天 | git 增量 `.json` / `.png` | KB ~ 数 MB（换模板图时） |
| models | 偶尔 | git 增量 | 3~12 MB |

HAL 的"永不更新"是这套架构最重要的收益：**活动更新不会引入底层回归。**

---

## 9. 与 Sonette 旧结构的映射

| Sonette 现状 | 新归属 | 说明 |
|---|---|---|
| `core/capture.py` + `capture_backends/*` | `HAL/internal/device.cpp` + `HAL/internal/image.cpp` | ✅ 已完成（PNG 通道 + WIC 解码） |
| `core/control.py` | HAL `click.cpp` / `swipe.cpp` | ✅ 已完成 |
| `cpp/yolo_bridge.cpp` | `HAL/vision.cpp` + `HAL/internal/vision.cpp` | ✅ 已完成（标签外置、句柄化、TFLite 动态加载） |
| `models/labels.txt`（原硬编码在 yolo_bridge.cpp） | `models/labels.txt` | ✅ 已外置 |
| `core/engine.py` | `service/engine.py` | 门面 |
| `core/detector.py` / `scene_matcher.py` / `ocr_model.py` | `service/`（future） | 识别能力 |
| `core/constants.py` 的 `SCENE_DEFINITIONS` | `assets/share/scene_defs.json` + `service/scene.py` | ✅ 已完成（数据化 + 多语言降级） |
| `tasks/*.py` | `app/state_*.py` | 状态机 |
| `tasks/*.py` 里的 `_scale_box` / `scale_coord` | 删除 | 已收进 HAL |
| `Sonette.py` | `main.py` | 入口 |
| `updater.py` | `service/updater.py`（future） | git 增量 |
| `shared/logger.py` | `logging` 标准库 | 去自定义 |
| `gui/` | 未规划（独立层） | 待定 |

---

## 10. 待补清单

1. **HAL**：`press`（按键事件）、截图通道补齐 `RawWithGzip` / `RawByNC`（需 zlib / Winsock 监听）
   与 LD 专用通道（`ldopengl`）、`Win32` 后端（PC 客户端直连）。
2. **service**：`ocr.py`、`assets.py`（多语言资源解析；当前只有 scene.py 里的一个降级函数）。
3. **app**：`state_login` 已实现（拉起 → 点登录 → 主界面 → 超时报错）；`state_wilderness` 待重做。
4. **基础设施**：`updater.py`、日志落盘、GUI。
5. **构建**：CI 里跑 `control_smoke` / `screencap_smoke` / `vision_smoke`；后续补 `pytest`。

---

## 11. 设计取舍记录

| 决策 | 选择 | 理由 |
|---|---|---|
| HAL 绑定方式 | C ABI | 见 §3.1 |
| 首个控制后端 | ADB | 覆盖面最广；性能瓶颈留待 minitouch/nemu 解决 |
| 滑动时长 | ×2.5 | SRC 实测 ADB swipe 过快会被判成点击 |
| 短滑动 | 静默丢弃 | 同上，避免误触 |
| 输入返回 | 常驻 adb shell -T 等待命令退出码 | 超时为操作时长加 5 秒。回执丢失时不重放，下一条操作重连。UI 状态由上层确认 |
| 配置格式 | JSON 默认，YAML 可选 | 默认路径要么零依赖、要么"开箱即跑"；YAML 保留给 `pip install pyyaml` 的用户 |
| `Service/` 目录名 | 改为小写 `service/` | Python 包命名规范，import 更自然 |
