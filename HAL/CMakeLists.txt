cmake_minimum_required(VERSION 3.16)
project(sonette_hal LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# MinGW: 静态链接运行时。否则 DLL 会依赖 libwinpthread-1.dll / libstdc++-6.dll / libgcc_s_*.dll,
# Python 用 ctypes 加载时会报 "Could not find module (or one of its dependencies)"。
# 静态链接后只依赖 KERNEL32 + msvcrt, 可单文件分发。
# 必须在 add_library / add_executable 之前设置: add_link_options 只影响之后创建的目标。
if (MINGW)
    add_link_options(-static)
endif()

# ── HAL 动态库 ───────────────────────────────────────────────────────────────
# 构建: cmake -S HAL -B HAL/build && cmake --build HAL/build
# 产物: HAL/bin/sonette_control.dll
add_library(sonette_hal SHARED
    click.cpp
    swipe.cpp
    vision.cpp
    internal/device.cpp
    internal/nemu.cpp
    internal/vision.cpp
    internal/image.cpp
    match.cpp
)
target_include_directories(sonette_hal PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(sonette_hal PRIVATE SONETTE_HAL_BUILD)

if (WIN32)
    target_compile_definitions(sonette_hal PRIVATE UNICODE _UNICODE)
    set_target_properties(sonette_hal PROPERTIES PREFIX "")
    # WIC(PNG 解码) 需要 ole32 + windowscodecs; 其余全部是系统 DLL, 无第三方依赖
    target_link_libraries(sonette_hal PRIVATE ole32 windowscodecs)
endif()

set_target_properties(sonette_hal PROPERTIES
    OUTPUT_NAME "sonette_control"
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin
    ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin
)

# ── 离线测试(不需要真机) ────────────────────────────────────────────────────
# fake_adb 顶替真机, control_smoke 校验命令拼装 / 常驻 shell / 坐标换算 / 拟人化 / 滑动策略。
option(SONETTE_BUILD_TESTS "构建离线测试(不需要真机)" ON)

if (SONETTE_BUILD_TESTS)
    add_executable(fake_adb tests/fake_adb.cpp)
    add_library(fake_nemu SHARED tests/fake_nemu.cpp)
    set_target_properties(fake_nemu PROPERTIES PREFIX "" RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mock")

    add_executable(control_smoke tests/control_smoke.cpp)
    target_link_libraries(control_smoke PRIVATE sonette_hal)

    # 视觉冒烟: 需要 models/ 下的真实模型与标签, 运行时参数传入
    add_executable(vision_smoke tests/vision_smoke.cpp)
    target_compile_definitions(vision_smoke PRIVATE
        SINGLE_LABEL_FILE="${CMAKE_CURRENT_SOURCE_DIR}/tests/data/single_label.txt")
    target_link_libraries(vision_smoke PRIVATE sonette_hal)

    # 截图冒烟: fake_adb 回放 tests/data 下的 PNG
    add_executable(screencap_smoke tests/screencap_smoke.cpp)
    target_link_libraries(screencap_smoke PRIVATE sonette_hal)

    set_target_properties(fake_adb control_smoke vision_smoke screencap_smoke PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin
    )
endif()
