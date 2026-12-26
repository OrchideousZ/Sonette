"""逐项检查 HAL 公共声明在指定 DLL 中是否有同名导出。"""

import ctypes
import re
import sys
from pathlib import Path


def main(dll_path: str) -> None:
    include = Path(__file__).resolve().parents[1] / "include" / "sonette"
    dll = ctypes.WinDLL(str(Path(dll_path).resolve(strict=True)))
    names = set()
    for header in include.glob("*.h"):
        text = header.read_text(encoding="utf-8")
        names.update(re.findall(r"^SONETTE_API\s+[^;()]+?\b(\w+)\s*\(", text, re.MULTILINE))
    if not names:
        raise RuntimeError("未找到公共接口声明")
    missing = sorted(name for name in names if not hasattr(dll, name))
    if missing:
        raise RuntimeError("DLL 缺少导出 " + ", ".join(missing))
    print(f"HAL ABI 检查通过，共 {len(names)} 个导出")


if __name__ == "__main__":
    main(sys.argv[1])
