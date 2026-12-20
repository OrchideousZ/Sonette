"""在临时目录模拟 MuMu 安装。参数依次为 fake_adb.exe、fake_nemu.dll。"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from service.hal import Control, HalError


def main(adb, sdk):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        os.environ["FAKE_ADB_LOG"] = str(root / "adb.log")
        shell = root / "shell"
        (shell / "sdk").mkdir(parents=True)
        shutil.copyfile(adb, shell / "adb.exe")
        shutil.copyfile(sdk, shell / "sdk" / "external_renderer_ipc.dll")
        vm = root / "vms" / "MuMuPlayer-12.0-2"
        vm.mkdir(parents=True)
        (vm / (vm.name + ".nemu")).write_text(
            '<Forwarding name="ADB_PORT" hostport="16448" guestport="5555"/>', encoding="utf-8"
        )
        with Control(serial="127.0.0.1:16448", adb_path=str(shell / "adb.exe")) as device:
            device.set_screencap_method(3)
            assert device.screencap() == (bytes(range(1, 13)), 2, 2)
            try:
                device.screencap()
            except HalError as error:
                assert "分辨率变化" in str(error)
            else:
                raise AssertionError("未拒绝截图期间变化的分辨率")
            assert device.screencap() == (bytes(range(1, 13)), 2, 2)
        print("MuMu IPC mock PASS")


if __name__ == "__main__":
    main(*sys.argv[1:])
