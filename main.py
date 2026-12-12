#!/usr/bin/env python3
"""Sonette_Multi 入口。

只做三件事(组合根):
    1. 解析命令行、加载配置、初始化日志;
    2. 建 service.Engine(设备连接在这一步完成, 失败会给出 HAL 的中文原因);
    3. 按名字取出 app 层的状态并执行。

不写任何业务逻辑 —— 业务在 app/, 能力在 service/, 底层在 HAL/。
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import StateError, get_state, list_states, load_all  # noqa: E402
from service import Engine, HalError, load_config  # noqa: E402

EXIT_OK = 0
EXIT_NOT_IMPLEMENTED = 2
EXIT_HAL_ERROR = 3
EXIT_STATE_ERROR = 4


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="Sonette_Multi",
        description="重返未来 1999 自动化 —— 分层架构: HAL(C++) / service / app",
    )
    parser.add_argument("--state", "-s", help="要运行的状态名(见 --list)")
    parser.add_argument("--list", "-l", action="store_true", help="列出所有可用状态后退出")
    parser.add_argument("--config", "-c", default=None, help="配置文件路径(默认 config.yaml)")
    parser.add_argument("--serial", default=None, help="覆盖 adb 序列号")
    parser.add_argument("--adb", default=None, help="覆盖 adb 可执行文件路径")
    parser.add_argument(
        "--log-level", default=None, help="日志级别: DEBUG / INFO / WARNING / ERROR"
    )
    return parser


def setup_logging(config: dict, override: str | None) -> None:
    level_name = (override or config.get("log", {}).get("level", "INFO")).upper()
    logging.basicConfig(
        level=getattr(logging, level_name, logging.INFO),
        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    load_all()  # 注册 app/state_*.py

    if args.list:
        print("可用状态:")
        for name, description in list_states():
            print(f"  {name:<14} {description}")
        return EXIT_OK

    config = load_config(args.config)
    setup_logging(config, args.log_level)
    logger = logging.getLogger("main")

    # 命令行覆盖配置
    if args.serial is not None:
        config.setdefault("device", {})["serial"] = args.serial
    if args.adb is not None:
        config.setdefault("device", {})["adb_path"] = args.adb

    state_name = args.state or config.get("app", {}).get("default_state", "login")
    try:
        state_class = get_state(state_name)
    except KeyError as exc:
        logger.error("%s", exc.args[0] if exc.args else exc)
        return EXIT_NOT_IMPLEMENTED

    logger.info("准备执行状态: %s (%s)", state_name, state_class.description)

    try:
        with Engine(config) as engine:
            state_class(engine).run()
    except HalError as exc:
        logger.error("HAL 调用失败: %s", exc)
        return EXIT_HAL_ERROR
    except StateError as exc:
        logger.error("状态执行失败: %s", exc)
        return EXIT_STATE_ERROR
    except NotImplementedError as exc:
        logger.warning("%s", exc)
        return EXIT_NOT_IMPLEMENTED
    except KeyboardInterrupt:
        logger.info("用户中断")
        return 130

    logger.info("状态执行完毕: %s", state_name)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
