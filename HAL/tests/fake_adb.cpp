/*********************************************************************************
 * File:    fake_adb.cpp
 * Brief:   测试替身 —— 模拟 adb 的三类调用, 让控制层可以在没有真机的情况下被验证
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cstdint>

#include <fcntl.h>
#include <io.h>

/*
 *   fake_adb.exe devices                  -> 打印设备列表
 *   fake_adb.exe -s SERIAL shell wm size  -> 打印分辨率
 *   fake_adb.exe -s SERIAL shell          -> 常驻会话: 从 stdin 逐行读取并记录
 *
 * 收到的每一行都追加写入日志(默认 fake_adb.log, 可用 FAKE_ADB_LOG 覆盖),
 * 测试断言直接检查日志里的 `input tap x y`。
 */

namespace
{
    /***********************************************************
    * Function:    log_path()
    * comment:     取日志文件路径(默认 fake_adb.log)
    * input:       无
    * output:      日志文件路径
    ***********************************************************/
    std::string log_path()
    {
        const char* from_env = std::getenv("FAKE_ADB_LOG");
        return from_env != nullptr && *from_env != '\0' ? std::string(from_env)
                                                        : std::string("fake_adb.log");
    }

    /***********************************************************
    * Function:    log_line(const std::string& text)
    * comment:     追加一行到日志文件
    * input:       文本
    * output:      无
    ***********************************************************/
    void log_line(const std::string& text)
    {
        if (FILE* file = std::fopen(log_path().c_str(), "ab"))
        {
            std::fwrite(text.data(), 1, text.size(), file);
            std::fputc('\n', file);
            std::fclose(file);
        }
    }

    /***********************************************************
    * Function:    emit(const char* text)
    * comment:     写 stdout 并立即 flush(被父进程以管道读取)
    * input:       文本
    * output:      无
    ***********************************************************/
    void emit(const char* text)
    {
        std::fputs(text, stdout);
        std::fflush(stdout);
    }

    /***********************************************************
    * Function:    contains(const std::string& haystack, const char* needle)
    * comment:     子串判断
    * input:       被搜索文本, 关键字
    * output:      true 表示包含
    ***********************************************************/
    bool contains(const std::string& haystack, const char* needle)
    {
        return haystack.find(needle) != std::string::npos;
    }
}   /* namespace */

/***********************************************************
* Function:    main(int32_t argc, char** argv)
* comment:     假 adb 入口: 按子命令返回固定输出, 或进入常驻 shell 记录模式
* input:       与真 adb 相同的命令行参数
* output:      0
***********************************************************/
int32_t main(int32_t argc, char** argv)
{
    /* stdout 必须切二进制模式: 否则 PNG 里的 0x0A 会被翻成 0x0D0A, 直接毁掉图像。
     * (真 adb 本身就是二进制写出的, 这一步只是让替身不引入同样的坑) */
    _setmode(_fileno(stdout), _O_BINARY);

    std::string joined;
    for (int32_t i = 1; i < argc; ++i)
    {
        joined += argv[i];
        joined += ' ';
    }
    log_line("[args] " + joined);

    if (contains(joined, "devices"))
    {
        emit("List of devices attached\r\nFAKE123\tdevice\r\n127.0.0.1:16448\tdevice\r\n\r\n");
        return 0;
    }
    if (contains(joined, "wm size"))
    {
        emit("Physical size: 1280x720\r\n");
        return 0;
    }
    if (contains(joined, "version") && !contains(joined, "wm"))
    {
        emit("Android Debug Bridge version 1.0.41\r\n");
        return 0;
    }

    /* 进程存活探测: 假装目标进程一直在跑 */
    if (contains(joined, "pidof"))
    {
        emit("12345\r\n");
        return 0;
    }

    /* 焦点行之后的包名不能参与前台判定。 */
    if (contains(joined, "dumpsys window"))
    {
        emit("mCurrentFocus=Window{org.example.mock/.Main}\r\nWindow{org.example.background/.Other}\r\n");
        return 0;
    }

    /* 拉起应用 */
    if (contains(joined, "monkey"))
    {
        emit("Events injected: 1\r\n");
        return 0;
    }

    /* 截图: 带 -p 回放 PNG 文件; 不带 -p 直接造一帧 1280x720 的原始 RGBA */
    if (contains(joined, "screencap"))
    {
        if (contains(joined, "-p"))
        {
            const char* from_env_path = std::getenv("FAKE_ADB_PNG");
            const std::string png_path = from_env_path != nullptr && *from_env_path != '\0'
                                             ? std::string(from_env_path)
                                             : std::string("fake_screencap.png");
            if (FILE* file = std::fopen(png_path.c_str(), "rb"))
            {
                char buffer[4096];
                size_t read = 0;
                while ((read = std::fread(buffer, 1, sizeof(buffer), file)) > 0)
                {
                    std::fwrite(buffer, 1, read, stdout);
                }
                std::fclose(file);
            }
            std::fflush(stdout);
            return 0;
        }

        /* 原始帧: 头 3 个 u32(width, height, format=1/RGBA_8888) + 像素。
         * 像素图案 R = x&0xFF, G = y&0xFF, B = 128, A = 255, 便于测试定位错误 */
        const uint32_t raw_width = 1280;
        const uint32_t raw_height = 720;
        const size_t header = std::getenv("FAKE_RAW_16") ? 16 : 12;
        std::vector<uint8_t> raw(header + static_cast<size_t>(raw_width) * raw_height * 4);
        const auto put32 = [&raw](size_t offset, uint32_t value) {
            raw[offset + 0] = static_cast<uint8_t>(value & 0xFF);
            raw[offset + 1] = static_cast<uint8_t>((value >> 8) & 0xFF);
            raw[offset + 2] = static_cast<uint8_t>((value >> 16) & 0xFF);
            raw[offset + 3] = static_cast<uint8_t>((value >> 24) & 0xFF);
        };
        put32(0, raw_width);
        put32(4, raw_height);
        put32(8, 1);
        for (uint32_t y = 0; y < raw_height; ++y)
        {
            for (uint32_t x = 0; x < raw_width; ++x)
            {
                const size_t offset = header + (static_cast<size_t>(y) * raw_width + x) * 4;
                raw[offset + 0] = static_cast<uint8_t>(x & 0xFF);
                raw[offset + 1] = static_cast<uint8_t>(y & 0xFF);
                raw[offset + 2] = 128;
                raw[offset + 3] = 255;
            }
        }
        std::fputs("diagnostic only\n", stderr);
        std::fwrite(raw.data(), 1, raw.size() - (std::getenv("FAKE_TRUNCATE") ? 1 : 0), stdout);
        std::fflush(stdout);
        return 0;
    }

    /* 最后两个参数是 shell -T => 常驻会话 */
    if (argc >= 2 && std::strcmp(argv[argc - 1], "-T") == 0)
    {
        char buffer[4096];
        while (std::fgets(buffer, static_cast<int32_t>(sizeof(buffer)), stdin) != nullptr)
        {
            std::string line(buffer);
            while (!line.empty() && (line.back() == '\n' || line.back() == '\r'))
            {
                line.pop_back();
            }
            if (line.empty())
            {
                continue;
            }
            log_line("[stdin] " + line.substr(0, line.find(';')));
            auto marker = line.find("SONETTE_");
            if (marker == std::string::npos) return 1;
            if (std::getenv("FAKE_SHELL_DROP")) return 1;
            if (std::getenv("FAKE_SHELL_TIMEOUT")) continue;
            emit("SONETTE_9999:0\n");
            emit(line.substr(marker, line.find(':', marker) - marker + 1).c_str());
            emit(std::getenv("FAKE_SHELL_ERROR") ? "7\r\n" : "0\r\n");
        }
        log_line("[exit] stdin closed");
        return 0;
    }

    return 0;
}
