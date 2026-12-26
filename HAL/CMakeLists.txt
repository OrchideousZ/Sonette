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
# 静态链接后无需随包分发 MinGW 运行库。
# 必须在 add_library / add_executable 之前设置: add_link_options 只影响之后创建的目标。
if (MINGW)
    add_link_options(-static)
endif()

# ── HAL 动态库 ───────────────────────────────────────────────────────────────
# 构建: cmake -S HAL -B HAL/build && cmake --build HAL/build
# 默认产物位于 HAL/bin，独立构建可通过 SONETTE_BIN_DIR 指定输出目录。
set(SONETTE_BIN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/bin" CACHE PATH "HAL 运行文件输出目录")
add_library(sonette_hal SHARED
    src/api/capture_api.cpp
    src/api/device_api.cpp
    src/api/input_api.cpp
    src/api/vision_api.cpp
    src/capture/adb_capture.cpp
    src/capture/capture_manager.cpp
    src/capture/nemu_ipc.cpp
    src/common/image.cpp
    src/common/text.cpp
    src/device/application.cpp
    src/device/controller.cpp
    src/device/coordinate.cpp
    src/input/adb_input.cpp
    src/input/click.cpp
    src/input/swipe.cpp
    src/transport/adb_client.cpp
    src/transport/adb_shell.cpp
    src/transport/process_win32.cpp
    src/vision/match.cpp
    src/vision/preprocess.cpp
    src/vision/tflite_runtime.cpp
    src/vision/yolo_decoder.cpp
)
target_include_directories(sonette_hal
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_definitions(sonette_hal PRIVATE SONETTE_HAL_BUILD)

if (WIN32)
    target_compile_definitions(sonette_hal PRIVATE UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN)
    set_target_properties(sonette_hal PROPERTIES PREFIX "")
    # WIC(PNG 解码) 需要 ole32 + windowscodecs; 其余全部是系统 DLL, 无第三方依赖
    target_link_libraries(sonette_hal PRIVATE ole32 windowscodecs)
endif()

set_target_properties(sonette_hal PROPERTIES
    OUTPUT_NAME "sonette_control"
    RUNTIME_OUTPUT_DIRECTORY "${SONETTE_BIN_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${SONETTE_BIN_DIR}"
    ARCHIVE_OUTPUT_DIRECTORY "${SONETTE_BIN_DIR}"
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
        RUNTIME_OUTPUT_DIRECTORY "${SONETTE_BIN_DIR}"
    )

    # 隔离构建也使用项目指定的 TFLite 版本，避免从系统路径误载。
    if (NOT SONETTE_BIN_DIR STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/bin")
        configure_file(bin/tensorflowlite_c.dll "${SONETTE_BIN_DIR}/tensorflowlite_c.dll" COPYONLY)
    endif()

    enable_testing()
    add_test(NAME control COMMAND control_smoke "$<TARGET_FILE:fake_adb>")
    add_test(NAME screencap COMMAND screencap_smoke "$<TARGET_FILE:fake_adb>"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/screencap_4x2.png")
    add_test(NAME vision COMMAND vision_smoke
        "${CMAKE_CURRENT_SOURCE_DIR}/../models/Sonette_Vision.tflite"
        "${CMAKE_CURRENT_SOURCE_DIR}/../models/labels.txt")

    # Python 用例始终加载此次构建的 DLL，避免被本机的路径覆盖项干扰。
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if (Python3_Interpreter_FOUND)
        add_test(NAME abi COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/abi_smoke.py" "$<TARGET_FILE:sonette_hal>")
        add_test(NAME nemu COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/nemu_smoke.py"
            "$<TARGET_FILE:fake_adb>" "$<TARGET_FILE:fake_nemu>")
        set_tests_properties(nemu PROPERTIES ENVIRONMENT "SONETTE_HAL_DLL=$<TARGET_FILE:sonette_hal>")
    else()
        message(STATUS "未找到 Python，跳过 ABI 和模拟 MuMu 测试")
    endif()
endif()
