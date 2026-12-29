cmake_minimum_required(VERSION 3.24)
project(apex_helper VERSION 0.2.0 LANGUAGES CXX)

if(NOT WIN32)
    message(FATAL_ERROR "Windows-only project (MSVC x64 + Win32/DXGI required)")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---- 全局编译选项（/utf-8 处理中文注释与字符串） ----
add_compile_options(/utf-8 /W4 /EHsc)
add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE _CRT_SECURE_NO_WARNINGS
    _WIN32_WINNT=0x0A00 WINVER=0x0A00)

# ---- 第三方运行时依赖（_deps/，由 scripts/fetch_deps.ps1 生成） ----
set(DEPS_DIR "${CMAKE_SOURCE_DIR}/_deps")
set(ORT_INCLUDE_DIR "${DEPS_DIR}/ort/include")
set(ORT_NATIVE_DIR "${DEPS_DIR}/ort/win-x64")
set(DML_DIR "${DEPS_DIR}/dml/x64-win")
set(DXC_DIR "${CMAKE_SOURCE_DIR}/third_party/dxc")

if(NOT EXISTS "${ORT_INCLUDE_DIR}/onnxruntime_cxx_api.h"
   OR NOT EXISTS "${ORT_NATIVE_DIR}/onnxruntime.lib"
   OR NOT EXISTS "${DML_DIR}/DirectML.dll")
    message(FATAL_ERROR
        "Missing prebuilt dependencies under ${DEPS_DIR}. "
        "Run first: powershell -ExecutionPolicy Bypass -File scripts/fetch_deps.ps1")
endif()

# 运行时 DLL 清单：构建后复制到每个可执行目标（exe）身旁。
set(APEX_RUNTIME_DLLS
    "${ORT_NATIVE_DIR}/onnxruntime.dll"
    "${ORT_NATIVE_DIR}/onnxruntime_providers_shared.dll"
    "${DML_DIR}/DirectML.dll"
    "${DXC_DIR}/dxcompiler.dll"
    "${DXC_DIR}/dxil.dll")
foreach(_apex_dll IN LISTS APEX_RUNTIME_DLLS)
    if(NOT EXISTS "${_apex_dll}")
        message(FATAL_ERROR
            "Missing runtime dependency: ${_apex_dll}. "
            "Run first: powershell -ExecutionPolicy Bypass -File scripts/fetch_deps.ps1")
    endif()
endforeach()

# 可执行文件统一输出到 <build>/bin/<name>.exe（不追加 Debug/Release 子目录）。
set(APEX_BIN_DIR "${CMAKE_BINARY_DIR}/bin")

# ---- imgui（vendored 源码） ----
add_library(apex_imgui STATIC
    third_party/imgui/imgui.cpp
    third_party/imgui/imgui_draw.cpp
    third_party/imgui/imgui_tables.cpp
    third_party/imgui/imgui_widgets.cpp
    third_party/imgui/backends/imgui_impl_win32.cpp
    third_party/imgui/backends/imgui_impl_dx11.cpp)
target_include_directories(apex_imgui PUBLIC
    "${CMAKE_SOURCE_DIR}/third_party/imgui"
    "${CMAKE_SOURCE_DIR}/third_party/imgui/backends")
target_compile_options(apex_imgui PRIVATE /w)
target_link_libraries(apex_imgui PUBLIC d3d11 dxgi)

# ---- 核心库：src/*.cpp（排除 main/gui）+ kmBox SDK ----
file(GLOB CORE_SOURCES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/*.cpp")
list(FILTER CORE_SOURCES EXCLUDE REGEX "[/\\\\](main|gui)[.]cpp$")
file(GLOB KMBOX_SOURCES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/third_party/kmbox/*.cpp")

add_library(apex_core STATIC ${CORE_SOURCES} ${KMBOX_SOURCES})
target_include_directories(apex_core PUBLIC
    "${CMAKE_SOURCE_DIR}/src"
    "${CMAKE_SOURCE_DIR}/third_party"
    "${ORT_INCLUDE_DIR}")
target_link_libraries(apex_core PUBLIC
    "${ORT_NATIVE_DIR}/onnxruntime.lib"
    "${DML_DIR}/DirectML.lib"
    d3d11 d3d12 dxgi d3dcompiler ws2_32 user32 gdi32 winmm shell32)
# kmBox SDK 是第三方老式代码：单独降低警告级别。
set_source_files_properties(${KMBOX_SOURCES} PROPERTIES COMPILE_FLAGS "/w")
# kmboxNet.cpp 依赖标准头的传递包含（WIN32_LEAN_AND_MEAN 下不可用）；强制包含兼容头。
set_source_files_properties("${CMAKE_SOURCE_DIR}/third_party/kmbox/kmboxNet.cpp" PROPERTIES
    COMPILE_OPTIONS "/FI${CMAKE_SOURCE_DIR}/third_party/kmbox/kmnet_compat.hpp")

# ---- 主程序：Win32 GUI 子系统（透明叠加层 + 引擎，t7 集成） ----
add_executable(apex_helper WIN32
    "${CMAKE_SOURCE_DIR}/src/main.cpp"
    "${CMAKE_SOURCE_DIR}/src/gui.cpp")
target_link_libraries(apex_helper PRIVATE apex_core apex_imgui)
# 主程序嵌入自定义清单 src/apex_helper.manifest：同时包含 requireAdministrator（身法键鼠注入需提权；
# Apex 以非 elevate 方式启动时，非管理员进程的输入/注入容易不被接收）与 PerMonitorV2 DPI 感知
# （避免 125%/150% 缩放下进程看到 1536x864 之类的逻辑客户区）。tests 不弹 UAC、不嵌清单。
# 用户拒绝 UAC 时仍可手动右键 exe → 以管理员身份运行。
target_link_options(apex_helper PRIVATE
    "/MANIFEST:EMBED"
    "/MANIFESTUAC:level='requireAdministrator' uiAccess='false'"
    "/MANIFESTINPUT:${CMAKE_SOURCE_DIR}/src/apex_helper.manifest")
set_target_properties(apex_helper PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "$<1:${APEX_BIN_DIR}>")
add_custom_command(TARGET apex_helper POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${APEX_RUNTIME_DLLS}
        "$<TARGET_FILE_DIR:apex_helper>"
    COMMENT "Deploying ORT/DirectML/DXC runtime DLLs next to apex_helper.exe")
# 默认相对路径（模型 / autoexec.cfg）相对 exe 目录解析：若根目录存在则复制到 exe 旁。
# 默认随包模型是 26m 多类别 FP16 模型（apex_v26m_416_fp16.onnx，416 输入；run 约快 2–3 倍），
# 同时复制 FP32 模型 apex_v26m_416.onnx 作为回退（FP16 缺失/加载失败时引擎自动回退）。
# 模型是二进制大文件，若根目录缺失则不复制、也不让构建失败（此时由用户按 config.json 的 model_path 自备模型）。
if(EXISTS "${CMAKE_SOURCE_DIR}/apex_v26m_416.onnx")
    add_custom_command(TARGET apex_helper POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_SOURCE_DIR}/apex_v26m_416.onnx"
            "$<TARGET_FILE_DIR:apex_helper>"
        COMMENT "Copying apex_v26m_416.onnx next to apex_helper.exe")
else()
    message(WARNING "Default model apex_v26m_416.onnx not found in ${CMAKE_SOURCE_DIR}; "
                    "exe will be built without a bundled model (tests may fail until a model is provided).")
endif()
if(EXISTS "${CMAKE_SOURCE_DIR}/apex_v26m_416_fp16.onnx")
    add_custom_command(TARGET apex_helper POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_SOURCE_DIR}/apex_v26m_416_fp16.onnx"
            "$<TARGET_FILE_DIR:apex_helper>"
        COMMENT "Copying apex_v26m_416_fp16.onnx next to apex_helper.exe")
else()
    message(WARNING "Default FP16 model apex_v26m_416_fp16.onnx not found in ${CMAKE_SOURCE_DIR}; "
                    "exe will be packaged without the FP16 default model (FP32 fallback only).")
endif()
if(EXISTS "${CMAKE_SOURCE_DIR}/autoexec.cfg")
    add_custom_command(TARGET apex_helper POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_SOURCE_DIR}/autoexec.cfg"
            "$<TARGET_FILE_DIR:apex_helper>"
        COMMENT "Copying autoexec.cfg next to apex_helper.exe")
endif()

# ---- 单元测试（tests/*.cpp 自动收录） ----
option(APEX_BUILD_TESTS "Build unit tests" ON)
if(APEX_BUILD_TESTS)
    file(GLOB TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/tests/*.cpp")
    add_executable(apex_tests ${TEST_SOURCES})
    target_include_directories(apex_tests PRIVATE
        "${CMAKE_SOURCE_DIR}/src"
        "${CMAKE_SOURCE_DIR}/third_party/doctest")
    target_link_libraries(apex_tests PRIVATE apex_core)
    set_target_properties(apex_tests PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "$<1:${APEX_BIN_DIR}>")
    add_custom_command(TARGET apex_tests POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${APEX_RUNTIME_DLLS}
            "$<TARGET_FILE_DIR:apex_tests>"
        COMMENT "Deploying ORT/DirectML/DXC runtime DLLs next to apex_tests.exe")
endif()
