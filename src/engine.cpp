#include "engine.hpp"

#include "aim.hpp"
#include "capture.hpp"
#include "capture_feed.hpp"
#include "hook.hpp"
#include "inference.hpp"
#include "output.hpp"
#include "strafe.hpp"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <filesystem>
#include <memory>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace engine {
namespace {

using Clock = std::chrono::steady_clock;

inline double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

#if defined(_DEBUG) || defined(DEBUG)
constexpr const char* kBuildMode = "debug";
#else
constexpr const char* kBuildMode = "release";
#endif

// 瞄准/检测内部固定策略（不再暴露为滑块）：
//   NMS IoU 固定 0.45；目标类别优先级固定 0=敌人 → 2=倒地（队友 1 / 装置 3 不参与选靶）。
constexpr float kAimNmsIou = 0.45f;
const std::vector<int> kTargetClassPriority{0, 2};

void reset_aim_fields(Status& s) {
    s.detection_count = 0;
    s.target_valid = false;
    s.target_cx = 0.0f;
    s.target_cy = 0.0f;
    s.target_aim_x = 0.0f;
    s.target_aim_y = 0.0f;
    s.target_distance = 0.0f;
    s.target_strength = 0.0f;
    s.target_score = 0.0f;
    s.target_head = true;
    s.target_class_id = -1;
    s.target_class_name.clear();
    s.target_magnetic = 0.0f;
    s.aim_candidates = 0;
    s.aim_magnetic = false;
    s.detection_class_summary.clear();
    s.delta_dx = 0.0f;
    s.delta_dy = 0.0f;
    s.sent_dx = 0;
    s.sent_dy = 0;
    s.output_ok = false;
    // 推理管线窗口数据同样作废（模型未就绪 / 无窗口 / 停止）。
    s.ai_fps = 0.0;
    s.ai_fps_stable = 0.0;
    s.ai_frames = 0;
    s.ai_model_size = 0;
    s.ai_interval_ms = 0.0;
    s.ai_acquire_ms = 0.0;
    s.ai_preprocess_ms = 0.0;
    s.ai_run_ms = 0.0;
    s.ai_decode_ms = 0.0;
    s.ai_post_ms = 0.0;
    s.ai_aim_ms = 0.0;
    s.ai_wait_ms = 0.0;
    s.ai_pace_ms = 0.0;
    s.ai_other_ms = 0.0;
    s.ai_capture_dropped = 0;
    s.ai_cap_reused = 0;
    s.ai_cap_reuse_age_ms = 0.0;
    s.ai_cap_frame_wait_ms = 0.0;
    s.ai_cap_gpu_copy_ms = 0.0;
    s.ai_cap_map_wait_ms = 0.0;
    s.ai_cap_memcpy_ms = 0.0;
    s.ai_cap_gpu_preprocess_ms = 0.0;
    s.ai_cap_attempts = 0;
    s.ai_cap_timeouts = 0;
    s.ai_cap_cursor_only = 0;
    s.ai_zero_copy = false;
}

// 模型内嵌类别表 -> 展示字符串（如 "0=敌人 · 1=队友 · 2=倒地 · 3=装置"）。
std::string model_classes_text(const apex::Detector& det) {
    std::string out;
    for (const auto& [id, name] : det.class_names()) {
        if (!out.empty()) out += " · ";
        out += std::to_string(id) + "=" + name;
    }
    return out;
}

// 类别 id -> 展示名（metadata 无名称时回退 "类别#id"）。
std::string class_label(const apex::Detector& det, int id) {
    const std::string name = det.class_name(id);
    return name.empty() ? ("类别#" + std::to_string(id)) : name;
}

// ---- 推理管线分段计时（aim 线程本地；与 GUI 渲染分段计时相互独立） ----
// 抓屏由 CaptureFeed 后台线程持续进行（与推理并行）；aim 线程 consume 最新帧。
// 统计窗口按 ~1 秒聚合，写 _scratch/ai_timing.log（由源文件位置推导仓库根），
// 同时发布平均值到 Engine::Status 供状态页显示。消费线程侧各阶段逐帧相加 == interval；
// 抓屏线程的 acquire 耗时与丢帧数单独作为并发参考字段（cap_acquire/cap_dropped）。
enum AiStage : int {
    kAiInterval = 0,  // 相邻已处理帧的完整间隔（等待新帧 + 全部处理 + 循环开销）
    kAiWait,          // aim 线程等待 CaptureFeed 新帧（无可复用旧帧时才阻塞；复用旧帧时≈0）
    kAiPreprocess,    // letterbox + CPU 双线性缩放 + 归一化
    kAiRun,           // Ort::Session::Run
    kAiDecode,        // 输出张量解码
    kAiPost,          // 置信度过滤 + NMS + 模型输入像素 -> 画面像素
    kAiAim,           // Aim::update + 触发键轮询 + 鼠标输出调用
    kAiPace,          // 推理目标帧率限速等待（预算 1000/target_fps）
    kAiOther,         // 其余循环/状态发布开销
    kAiStageCount
};

constexpr const char* kAiStageKeys[kAiStageCount] = {
    "interval", "wait", "preprocess", "run", "decode", "post", "aim", "pace", "other"};

struct AiTimingWindow {
    Clock::time_point start{};
    int frames = 0;
    double sum[kAiStageCount] = {};
    double mx[kAiStageCount] = {};
    // 多目标/多类别观测（每窗口汇总，写日志用于 26s 模型实机核对）。
    int det_sum = 0;          // 过阈值+NMS 后的检测框总数（所有类别）
    int det_max = 0;
    int cand_sum = 0;         // 按类别优先级筛选后、FOV 内候选目标数
    int target_frames = 0;    // 有有效目标（触发键按住且选中）的帧数
    std::string last_classes; // 最近一帧的类别统计（如 "敌人 2 · 队友 1"）
};

void ai_window_add(AiTimingWindow& w, const double (&vals)[kAiStageCount]) {
    ++w.frames;
    for (int i = 0; i < kAiStageCount; ++i) {
        w.sum[i] += vals[i];
        w.mx[i] = std::max(w.mx[i], vals[i]);
    }
}

std::string ai_format(const char* fmt, ...) {
    char buf[2048];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    return std::string(buf);
}

std::string ai_one_line(std::string s) {
    for (char& c : s) {
        if (c == '\r' || c == '\n') c = ' ';
    }
    return s;
}

std::string local_timestamp_text() {
    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
    localtime_s(&tm, &now);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm);
    return std::string(buf);
}

// 仓库根：由源文件位置推导（与 gui.cpp 的 frame_timing.log 一致）。
std::filesystem::path source_repo_root() {
    std::error_code ec;
    const std::filesystem::path source = std::filesystem::absolute(std::filesystem::path(__FILE__), ec);
    return source.parent_path().parent_path();
}

// 日志路径：默认 <repo>/_scratch/<fallback_file>；可用环境变量覆盖（相对路径相对仓库根）。
// 隔离实测时用环境变量避免与其它/用户启动的实例写同一日志。
std::filesystem::path resolve_repo_log_path(const char* env_name, const char* fallback_file) {
    const std::filesystem::path root = source_repo_root();
    std::filesystem::path path;
    const char* env_path = std::getenv(env_name);
    if (env_path != nullptr && *env_path != '\0') {
        path = std::filesystem::path(std::string(env_path));
        if (path.is_relative()) path = root / path;
    } else {
        path = root / "_scratch" / fallback_file;
    }
    std::error_code ec;
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), ec);
    return path;
}

std::string path_to_utf8(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(u.begin(), u.end());
}

// 取 UTF-8 路径的文件名部分（仅用于状态/日志展示）。
std::string utf8_filename(const std::string& path) {
    const std::size_t pos = path.find_last_of("/\\");
    return pos == std::string::npos ? path : path.substr(pos + 1);
}

// FP16 默认模型回退：配置路径以 "_fp16.onnx" 结尾、且同目录存在对应 FP32 模型
// （apex_v26m_416_fp16.onnx -> apex_v26m_416.onnx）时返回该 FP32 路径，否则返回空串。
// 仅用于默认 FP16 模型缺失/加载失败时的自动回退；用户自定义的其他模型不受影响。
std::string fp32_fallback_model_path(const std::string& model_path) {
    constexpr std::size_t kSuffixLen = 10;  // "_fp16.onnx"
    if (model_path.size() <= kSuffixLen ||
        model_path.compare(model_path.size() - kSuffixLen, kSuffixLen, "_fp16.onnx") != 0) {
        return {};
    }
    const std::string candidate = model_path.substr(0, model_path.size() - kSuffixLen) + ".onnx";
    const std::filesystem::path candidate_path(
        std::u8string(reinterpret_cast<const char8_t*>(candidate.data()), candidate.size()));
    std::error_code ec;
    if (!std::filesystem::exists(candidate_path, ec) || ec) return {};
    return candidate;
}

std::string strafe_emit_log_path() {
    return path_to_utf8(resolve_repo_log_path("APEX_STRAFE_EMIT_LOG", "strafe_emit.log"));
}

// 打开 _scratch/ai_timing.log（覆盖写）；默认推导方式与 gui.cpp 的 frame_timing.log 一致。
FILE* open_ai_timing_log() {
    const std::filesystem::path path = resolve_repo_log_path("APEX_AI_TIMING_LOG", "ai_timing.log");
    FILE* file = _wfopen(path.c_str(), L"wb");
    if (file == nullptr) return nullptr;
    std::fputs("# apex_helper AI pipeline timing log v4 | steady_clock | milliseconds | one aggregated line per ~1s window\n", file);
    std::fputs("# frames/fps count every processed aim iteration, including reused frames (same frame processed again when no new one was ready; immediate, no wait); cap_reused is the reused subset. cap_produced/cap_dropped count capture-mailbox frames only.\n", file);
    std::fputs("# Capture runs on a background CaptureFeed thread; the aim thread consumes the latest frame, and when no new frame is ready it reuses the last consumed frame immediately (no wait). Active stages: wait (aim thread blocked for a first/next frame only when no reusable frame exists; ~0 on reused iterations) + preprocess + run + decode + post + aim + pace + other == interval.\n", file);
    std::fputs("# Capture path: zero-copy = DXGI frame texture -> D3D11 compute (crop/letterbox/normalize) -> shared structured buffer -> DML input (no staging Map, no CPU memcpy, no CPU preprocess, no upload); staging = CopySubresourceRegion -> Map -> CPU memcpy (fallback); gdi = PrintWindow/BitBlt.\n", file);
    std::fputs("# cap_acquire_avg (per produced frame, 1s window) = cap_frame_wait_avg + cap_gpu_copy_avg + cap_map_wait_avg + cap_memcpy_avg + cap_gpu_pre_avg; capture thread runs concurrently and is NOT part of the additive aim stages. cap_frame_wait includes no-frame retry gaps; gpu_copy/map_wait/memcpy are 0 on the zero-copy path; gpu_pre = D3D11 compute submit + completion wait.\n", file);
    std::fputs("# cap_path = zero-copy|staging|gdi | cap_dropped = mailbox frames overwritten before consumption | cap_produced = cumulative frames produced | cap_reused = reused-frame deliveries in this window (same frame processed again because no new frame was ready; NOT counted in produced/dropped) | cap_reuse_age_avg = mean age (ms, since capture) of reused frames in this window | cap_attempts/cap_timeouts/cap_cursor = AcquireNextFrame calls / no-frame timeouts / cursor-only updates in this window.\n", file);
    std::fputs("# target_fps = configured inference-loop cap; pace = sleep added to fill the 1000/target_fps budget (not added when already over budget) | infer_input = gpu-shared|cpu. # capture_env lines carry display refresh, adapters, client/window state, timeout, GPU pool state. region in this file = capture region origin relative to the game client area (client-relative, matches crosshair/client center); region in capture_env = absolute screen/desktop coordinates (display only).\n", file);
    std::fputs("# preprocess = letterbox + bilinear scale + normalize (0 on the zero-copy path: done by the capture thread's GPU compute) | run = Ort::Session::Run | decode = output decode | post = confidence filter + class-aware NMS + class stats + model->screen mapping | aim = class-priority filter + Aim::update + trigger poll + mouse output | pace = target-fps limiter wait | other = loop/status overhead\n", file);
    std::fputs("# fields: time frames elapsed_seconds fps fps_3s | provider fallback model dml_device build | output nms region client | target_fps infer_input | cap_path cap_acquire_avg cap_dropped cap_produced cap_reused cap_reuse_age_avg cap_frame_wait_avg cap_gpu_copy_avg cap_map_wait_avg cap_memcpy_avg cap_gpu_pre_avg cap_attempts cap_timeouts cap_cursor gpu_note | <stage>_avg <stage>_max ... | det_avg det_max cand_avg target_frames last_classes\n", file);
    std::fflush(file);
    return file;
}

// 3 秒滑动平均：最近 3 个 ~1s 窗口 FPS 的算术平均（窗口不足 3 个按已有平均）。
struct StableFps {
    double hist[3] = {0.0, 0.0, 0.0};
    int count = 0;
    int pos = 0;
    void reset() {
        hist[0] = hist[1] = hist[2] = 0.0;
        count = 0;
        pos = 0;
    }
    double add(double fps) {
        hist[pos] = fps;
        pos = (pos + 1) % 3;
        if (count < 3) ++count;
        double sum = 0.0;
        for (int i = 0; i < count; ++i) sum += hist[i];
        return count > 0 ? sum / static_cast<double>(count) : 0.0;
    }
};

// 推理目标帧率限速等待器（与 gui.cpp 的 FramePacer 同思路）：复用旧帧后 aim 线程不再被抓屏供给拖慢，
// pace 成为实际限速点；普通 Sleep(1ms) 受系统计时器粒度（可粗到 15.6ms）影响会把目标 240fps 拖到 ~60fps。
// 这里优先用高分辨率可等待定时器睡掉大部分剩余时间（提前约 0.4ms 唤醒），最后 <1ms 自旋对齐；
// 系统不支持高分辨率定时器时退回 Sleep。不修改全局计时器精度；等待期间可响应 stop。
class PaceTimer {
public:
    PaceTimer() {
        timer_ = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                        TIMER_ALL_ACCESS);
        if (timer_ == nullptr) timer_ = CreateWaitableTimerW(nullptr, FALSE, nullptr);
    }
    ~PaceTimer() {
        if (timer_ != nullptr) CloseHandle(timer_);
    }
    PaceTimer(const PaceTimer&) = delete;
    PaceTimer& operator=(const PaceTimer&) = delete;

    // 等到 deadline（或收到 stop）；已过截止点立即返回（超预算的帧不补睡、不追帧）。
    void wait_until(Clock::time_point deadline, const std::atomic<bool>& stop) {
        for (;;) {
            if (stop.load(std::memory_order_acquire)) return;
            const Clock::time_point now = Clock::now();
            if (now >= deadline) return;
            const double remain_ms =
                std::chrono::duration<double, std::milli>(deadline - now).count();
            if (remain_ms > 1.0) {
                if (timer_ != nullptr) {
                    // 负值 = 相对到期时间（100ns 单位）；提前约 0.4ms 唤醒，余量由下方自旋补齐。
                    LONGLONG due_100ns = static_cast<LONGLONG>((remain_ms - 0.4) * 10000.0);
                    if (due_100ns < 1) due_100ns = 1;
                    LARGE_INTEGER due{};
                    due.QuadPart = -due_100ns;
                    if (SetWaitableTimer(timer_, &due, 0, nullptr, nullptr, FALSE)) {
                        // 4ms 分段等待，便于及时响应 stop；未到期则下一轮按剩余时间重设。
                        WaitForSingleObject(timer_, 4);
                        continue;
                    }
                }
                Sleep(static_cast<DWORD>(remain_ms - 1.0));  // 兜底：无高分辨率定时器时精度受系统粒度限制
            } else {
                YieldProcessor();  // 最后 1ms 自旋对齐
            }
        }
    }

private:
    HANDLE timer_ = nullptr;
};

// ------------------------------------------------------------------ 检测诊断转储（默认关闭）
// 开关：exe 目录上两级（仓库根）下的 _scratch/det_dump.on 文件。
// 打开后把处理过的每一帧写为 _scratch/det_dump/dets.jsonl（原始输出/过滤后/屏幕坐标/候选/选中目标），
// 并为前若干帧有检出的画面保存 _scratch/det_dump/frame_XXXX.bin（BGRA 紧排，宽高见 JSON）。
// 只用于诊断：无检测时只有少量 JSON 行；写入失败不影响主循环。
struct DetDump {
    bool enabled = false;
    int seq = 0;
    int raw_saved = 0;
    int max_log = 6000;   // 最多记录 6000 个有检出的帧（约 60s @100FPS；无检出帧不占额度）
    int max_raw = 30;     // 最多保存 30 张有检出的原始帧（约 440MB 于 2560x1440）
    FILE* f = nullptr;
    std::filesystem::path dir;
    std::filesystem::path marker;

    void open(const std::string& exe_dir) {
        std::error_code ec;
        const std::filesystem::path root =
            std::filesystem::path(exe_dir).parent_path().parent_path();
        marker = root / "_scratch" / "det_dump.on";
        if (!std::filesystem::exists(marker, ec)) return;
        dir = root / "_scratch" / "det_dump";
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
        const std::filesystem::path log_path = dir / "dets.jsonl";
        f = _wfopen(log_path.c_str(), L"wb");
        if (f == nullptr) return;
        enabled = true;
        std::fputs("{\"schema\":\"apex-det-dump-v1\",\"note\":\"raw,kept = model input pixel space; screen,aim = frame (capture region) pixel space; aim/target are post class-priority candidates / selected target\"}\n", f);
        std::fflush(f);
    }

    void close() {
        if (f != nullptr) {
            std::fclose(f);
            f = nullptr;
        }
        enabled = false;
    }

    static void write_dets(FILE* out, const char* key, const std::vector<apex::Detection>& v,
                           bool model_space) {
        std::fprintf(out, ",\"%s\":[", key);
        bool first = true;
        for (const apex::Detection& d : v) {
            if (!std::isfinite(d.cx) || !std::isfinite(d.cy) || !std::isfinite(d.w) ||
                !std::isfinite(d.h) || !std::isfinite(d.score)) {
                continue;
            }
            if (model_space && d.score < 0.01f) continue;  // 原始输出只留可能成框的低分行
            std::fprintf(out, "%s{\"cx\":%.2f,\"cy\":%.2f,\"w\":%.2f,\"h\":%.2f,\"score\":%.4f,\"cls\":%d}",
                         first ? "" : ",", static_cast<double>(d.cx), static_cast<double>(d.cy),
                         static_cast<double>(d.w), static_cast<double>(d.h),
                         static_cast<double>(d.score), d.class_id);
            first = false;
        }
        std::fputc(']', out);
    }

    void frame(const apex::Frame& fr, const std::vector<apex::Detection>& raw,
               const std::vector<apex::Detection>& kept, const std::vector<apex::Detection>& screen,
               const std::vector<apex::Detection>& aim_input, const aim::AimOutput& out,
               int model_size, bool end2end, bool nms_applied, float conf, float crosshair_x,
               float crosshair_y) {
        if (!enabled || f == nullptr) return;
        if (kept.empty()) return;  // 只在确有检出（过 conf）时记录，避免空画面耗尽额度
        std::error_code ec;
        if (seq >= max_log || !std::filesystem::exists(marker, ec)) {
            close();
            return;
        }
        const long long t_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::system_clock::now().time_since_epoch())
                                   .count();

        std::string raw_file;
        if (raw_saved < max_raw) {
            char name[64];
            std::snprintf(name, sizeof(name), "frame_%04d.bin", seq);
            const std::filesystem::path p = dir / name;
            if (FILE* rf = _wfopen(p.c_str(), L"wb")) {
                const std::size_t bytes = fr.pixels.size();
                if (std::fwrite(fr.pixels.data(), 1, bytes, rf) == bytes) raw_file = name;
                std::fclose(rf);
                if (!raw_file.empty()) ++raw_saved;
            }
        }

        std::fprintf(f,
                     "{\"seq\":%d,\"t_ms\":%lld,\"frame_w\":%d,\"frame_h\":%d,"
                     "\"origin_x\":%d,\"origin_y\":%d,\"client_w\":%d,\"client_h\":%d,\"model\":%d,"
                     "\"end2end\":%s,\"nms_applied\":%s,\"conf\":%.3f,\"crosshair\":[%.1f,%.1f]",
                     seq, t_ms, fr.width, fr.height, fr.origin_x, fr.origin_y, fr.client_width,
                     fr.client_height, model_size,
                     end2end ? "true" : "false", nms_applied ? "true" : "false",
                     static_cast<double>(conf), static_cast<double>(crosshair_x),
                     static_cast<double>(crosshair_y));
        if (!raw_file.empty()) std::fprintf(f, ",\"raw_file\":\"%s\"", raw_file.c_str());
        write_dets(f, "raw", raw, true);
        write_dets(f, "kept", kept, true);
        write_dets(f, "screen", screen, false);
        write_dets(f, "aim", aim_input, false);
        std::fputs(",\"target\":", f);
        if (out.target.valid) {
            std::fprintf(f,
                         "{\"valid\":true,\"cx\":%.2f,\"cy\":%.2f,\"w\":%.2f,\"h\":%.2f,"
                         "\"score\":%.4f,\"cls\":%d,\"head\":%s,\"mag\":%.4f,\"strength\":%.4f,"
                         "\"dist\":%.3f,\"aim_x\":%.2f,\"aim_y\":%.2f,\"dx\":%.4f,\"dy\":%.4f}",
                         static_cast<double>(out.target.box.cx), static_cast<double>(out.target.box.cy),
                         static_cast<double>(out.target.box.w), static_cast<double>(out.target.box.h),
                         static_cast<double>(out.target.box.score), out.target.box.class_id,
                         out.target.head ? "true" : "false", static_cast<double>(out.target.magnetic),
                         static_cast<double>(out.target.strength),
                         static_cast<double>(out.target.box_distance),
                         static_cast<double>(out.target.aim_point.x),
                         static_cast<double>(out.target.aim_point.y),
                         static_cast<double>(out.delta.dx), static_cast<double>(out.delta.dy));
        } else {
            std::fputs("{\"valid\":false}", f);
        }
        std::fputs("}\n", f);
        std::fflush(f);
        ++seq;
    }
};

// 内置一帧的采样值 -> 窗口；秒到点时写日志并返回 true（avg/summary 通过 avg 输出）。
bool ai_flush_window(FILE* log, AiTimingWindow& w, Clock::time_point now,
                     const std::string& meta, StableFps& stable, int* out_frames,
                     double* out_fps, double* out_fps_stable,
                     double (&out_avg)[kAiStageCount]) {
    const double elapsed = std::chrono::duration<double>(now - w.start).count();
    if (elapsed < 1.0) return false;
    const int frames = w.frames;
    const double fps = frames > 0 ? static_cast<double>(frames) / elapsed : 0.0;
    const double fps_stable = stable.add(fps);
    for (int i = 0; i < kAiStageCount; ++i) {
        out_avg[i] = frames > 0 ? w.sum[i] / static_cast<double>(frames) : 0.0;
    }
    if (log != nullptr) {
        std::string line = ai_format("%s frames=%d elapsed=%.3f fps=%.2f fps_3s=%.2f | %s",
                                     local_timestamp_text().c_str(), frames, elapsed, fps,
                                     fps_stable, meta.c_str());
        for (int i = 0; i < kAiStageCount; ++i) {
            const double mx = frames > 0 ? w.mx[i] : 0.0;
            line += ai_format(" | %s_avg=%.3f %s_max=%.3f", kAiStageKeys[i], out_avg[i],
                              kAiStageKeys[i], mx);
        }
        const double det_avg = frames > 0 ? static_cast<double>(w.det_sum) / frames : 0.0;
        const double cand_avg = frames > 0 ? static_cast<double>(w.cand_sum) / frames : 0.0;
        line += ai_format(" | det_avg=%.2f det_max=%d cand_avg=%.2f target_frames=%d last_classes=%s",
                          det_avg, w.det_max, cand_avg, w.target_frames,
                          w.last_classes.empty() ? "-" : w.last_classes.c_str());
        std::fputs(line.c_str(), log);
        std::fputc('\n', log);
        std::fflush(log);
    }
    if (out_frames != nullptr) *out_frames = frames;
    if (out_fps != nullptr) *out_fps = fps;
    if (out_fps_stable != nullptr) *out_fps_stable = fps_stable;
    w = AiTimingWindow{};
    w.start = now;
    return true;
}

// ---- 真实输出后端的线程安全路由 ----
// 说明：
//   * move_mouse/key 在路由锁内转发：同一时刻只有一个后端调用在执行（kmnet SDK 调用不可重入），
//     且与后端替换互斥（旧后端不会在还有调用在飞时被 shutdown，避免关 socket 竞态）。
//   * kind() 对 StrafeController 恒定报告 Kmnet：StrafeController 在构造时用 kind() 决定是否启用
//     「kmnet 硬件注入键的 HID 回声抑制」。SendInput 注入事件带 LLKHF_INJECTED 已被 hook 过滤，所以
//     常开回声抑制在 SendInput 模式下没有副作用，却能在运行时切到 kmnet 后继续防止自激。
//     真实类型用 active_kind() 查询（状态页显示）。
class BackendRouter final : public output::Backend {
public:
    BackendRouter() = default;
    ~BackendRouter() override { shutdown(); }

    // 安装新后端并返回被替换下来的旧后端（由调用方在锁外 shutdown）。next 可为空（卸载）。
    std::unique_ptr<output::Backend> install(std::unique_ptr<output::Backend> next) {
        std::lock_guard<std::mutex> lk(mu_);
        std::unique_ptr<output::Backend> old = std::move(current_);
        current_ = std::move(next);
        return old;
    }

    bool init(const config::AppConfig&, std::string& err) override {
        err = "BackendRouter::init 不应被调用（输出管理线程直接初始化真实后端）";
        return false;
    }

    void shutdown() override {
        std::unique_ptr<output::Backend> old = install(nullptr);
        if (old) old->shutdown();
    }

    bool move_mouse(int dx, int dy) override {
        std::lock_guard<std::mutex> lk(mu_);
        return current_ ? current_->move_mouse(dx, dy) : false;
    }

    bool key(int vk, bool down) override {
        std::lock_guard<std::mutex> lk(mu_);
        return current_ ? current_->key(vk, down) : false;
    }

    // 恒定 Kmnet：见类头说明（保证 StrafeController 始终启用硬件注入回声抑制）。
    output::BackendKind kind() const noexcept override { return output::BackendKind::Kmnet; }

    bool ready() const noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        return current_ && current_->ready();
    }

    std::string status() const override {
        std::lock_guard<std::mutex> lk(mu_);
        return current_ ? current_->status() : std::string("输出后端初始化中…");
    }

    output::BackendKind active_kind() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return current_ ? current_->kind() : output::BackendKind::Kmnet;
    }

    bool has_backend() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return current_ != nullptr;
    }

private:
    mutable std::mutex mu_;
    std::unique_ptr<output::Backend> current_;
};

// 输出后端的「身份」：这些字段任一变化就需要重建后端。
struct OutputKey {
    std::string backend;
    std::string ip;
    std::string mac;
    int port = 0;
    OutputKey() = default;
    OutputKey(std::string backend_in, std::string ip_in, int port_in, std::string mac_in)
        : backend(std::move(backend_in)), ip(std::move(ip_in)), mac(std::move(mac_in)), port(port_in) {}
    bool operator==(const OutputKey&) const = default;
};

OutputKey output_key(const config::AppConfig& c) {
    return OutputKey{c.output_backend, c.kmnet_ip, c.kmnet_port, c.kmnet_mac};
}

const char* kind_text(output::BackendKind k) noexcept {
    return k == output::BackendKind::Kmnet ? "kmnet" : "sendinput";
}

}  // namespace

struct Engine::Impl {
    // ---- 共享配置快照（shared_ptr<const AppConfig>，加锁替换指针） ----
    mutable std::mutex cfg_mu;
    ConfigPtr cfg;
    std::string exe_dir;

    // ---- 共享状态 ----
    mutable std::mutex status_mu;
    Status status;

    // ---- 身法键位映射快照（GUI 键位表） ----
    mutable std::mutex keymap_mu;
    apex::KeyMap keymap;

    // ---- 控制标志 ----
    std::atomic<bool> stop{false};
    std::atomic<bool> running{false};
    std::atomic<bool> overlay_visible{true};
    std::atomic<bool> strafe_reload{false};
    std::atomic<bool> hotkey_suppressed{false};
    std::atomic<int> overlay_hotkey_vk{VK_INSERT};

    // ---- 输出 ----
    BackendRouter router;
    std::mutex out_mu;
    std::condition_variable out_cv;

    // ---- 抓屏供给（capture 线程 -> aim 线程最新帧邮箱） ----
    std::unique_ptr<apex::CaptureFeed> capture_feed;

    // ---- 身法 ----
    std::unique_ptr<strafe::StrafeController> controller;
    std::string applied_strafe_cfg_path;
    hook::KeyboardHook keyboard_hook;
    // 仅由 hook 线程（含钩子回调）读写：热键按下锁存，防自动重复重复触发。
    bool hotkey_down_overlay = false;

    // ---- 线程 ----
    std::thread aim_thread;
    std::thread strafe_hook_thread;
    std::thread strafe_tick_thread;
    std::thread output_thread;

    // ------------------------------------------------------------------ 工具
    ConfigPtr config_snapshot() const {
        std::lock_guard<std::mutex> lk(cfg_mu);
        return cfg ? cfg : std::make_shared<const config::AppConfig>(config::default_config());
    }

    template <typename Fn>
    void update_status(Fn&& fn) {
        std::lock_guard<std::mutex> lk(status_mu);
        fn(status);
    }

    // 原子替换配置快照：先 clamp 副本，再在锁内替换 shared_ptr。
    void store_config(const config::AppConfig& in) {
        auto next = std::make_shared<config::AppConfig>(in);
        config::clamp(*next);
        const int hotkey = next->overlay_hotkey_vk;
        {
            std::lock_guard<std::mutex> lk(cfg_mu);
            cfg = std::move(next);
        }
        overlay_hotkey_vk.store(hotkey, std::memory_order_relaxed);
    }

    // 可被 stop 打断的睡眠（5ms 粒度）。
    bool sleep_ms(int ms) const {
        const auto deadline = Clock::now() + std::chrono::milliseconds(ms);
        for (;;) {
            if (stop.load(std::memory_order_acquire)) return false;
            const auto now = Clock::now();
            if (now >= deadline) return true;
            const auto remain =
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            std::this_thread::sleep_for(std::chrono::milliseconds(std::clamp<std::int64_t>(remain, 1, 5)));
        }
    }

    // ------------------------------------------------------------------ 身法
    // 重新读取 cfg 并更新控制器 + GUI 快照（在 hook 线程调用）。
    void load_keymap_snapshot(const std::string& rel_path) {
        const std::string path = config::resolve_path(exe_dir, rel_path);
        std::string err;
        apex::KeyMap km = strafe::load_autoexec(path, err);
        if (controller) controller->set_keymap(km);
        {
            std::lock_guard<std::mutex> lk(keymap_mu);
            keymap = km;
        }
        update_status([&](Status& s) {
            s.strafe_error = err;
            s.keymap_bindings = static_cast<int>(km.vk_to_dirs.size());
        });
    }

    void publish_strafe_status() {
        if (!controller) return;
        const strafe::StrafeSnapshot snap = controller->snapshot();
        update_status([&](Status& s) {
            s.strafe_enabled = snap.enabled;
            s.strafe_directions = snap.directions;
            s.strafe_injected_keys = snap.injected_keys;
            s.strafe_transition_active = snap.transition_active;
            s.strafe_lurch_active = snap.lurch_active;
            s.strafe_lurch_phase_down = snap.lurch_phase_down;
            s.strafe_turbo_jump_active = snap.turbo_jump_active;
            s.strafe_turbo_jump_phase_down = snap.turbo_jump_phase_down;
        });
    }

    // 钩子回调（hook 线程）：只做 O(1) 入队与热键边沿切换。
    void on_key_event(const apex::KeyEvent& ev) {
        if (controller) controller->push_event(ev);

        const int overlay_vk = overlay_hotkey_vk.load(std::memory_order_relaxed);
        if (overlay_vk != 0 && ev.vk == overlay_vk) {
            if (ev.down) {
                if (!hotkey_down_overlay) {
                    hotkey_down_overlay = true;
                    if (!hotkey_suppressed.load(std::memory_order_relaxed)) {
                        overlay_visible.store(!overlay_visible.load(std::memory_order_relaxed),
                                              std::memory_order_relaxed);
                    }
                }
            } else {
                hotkey_down_overlay = false;
            }
            return;  // 显隐热键处理完毕
        }
    }

    void strafe_hook_main() {
        std::string hook_err;
        const bool hook_ok = keyboard_hook.start(
            [this](const apex::KeyEvent& ev) { on_key_event(ev); }, &hook_err);
        update_status([&](Status& s) {
            s.hook_active = hook_ok;
            if (!hook_ok) s.strafe_error = hook_err;
        });
        hotkey_down_overlay = false;

        while (!stop.load(std::memory_order_acquire)) {
            // 泵消息是 WH_KEYBOARD_LL 回调送达的前提（回调在本线程的 PeekMessage 内执行）。
            MSG msg{};
            while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }

            const ConfigPtr cfgp = config_snapshot();
            const config::AppConfig& c = *cfgp;
            overlay_hotkey_vk.store(c.overlay_hotkey_vk, std::memory_order_relaxed);

            const bool reload = strafe_reload.exchange(false, std::memory_order_acq_rel);
            if (reload || c.strafe_cfg_path != applied_strafe_cfg_path) {
                applied_strafe_cfg_path = c.strafe_cfg_path;
                load_keymap_snapshot(c.strafe_cfg_path);
            }
            if (controller) {
                controller->set_enabled(c.strafe_enabled);
                controller->set_timing(c.transition_ms, c.lurch_down_ms, c.lurch_up_ms,
                                       c.turbo_jump_start_delay_ms, c.turbo_jump_down_ms,
                                       c.turbo_jump_up_ms);
            }
            publish_strafe_status();
            Sleep(1);
        }

        keyboard_hook.stop();
        update_status([](Status& s) { s.hook_active = false; });
        hotkey_down_overlay = false;
    }

    // ------------------------------------------------------------------ 输出
    void apply_output(const config::AppConfig& c) {
        std::unique_ptr<output::Backend> next = output::make_backend_for_config(c);
        if (!next) {
            update_status([](Status& s) { s.backend_error = "无法创建输出后端"; });
            return;
        }
        std::string err;
        const bool ok = next->init(c, err);
        // 替换在锁内完成（与 move_mouse/key 互斥），旧后端在锁外关闭。
        std::unique_ptr<output::Backend> old = router.install(std::move(next));
        if (old) old->shutdown();
        update_status([&](Status& s) {
            s.backend_kind = kind_text(router.active_kind());
            s.backend_error = ok ? std::string() : err;
        });
    }

    void output_main() {
        bool have_applied = false;
        OutputKey applied{};
        for (;;) {
            if (stop.load(std::memory_order_acquire)) break;
            const ConfigPtr cfgp = config_snapshot();
            const OutputKey key = output_key(*cfgp);

            if (have_applied && key == applied) {
                // 空闲：等配置变化通知（set_config 不通知，这里靠 500ms 超时 + stop 唤醒）。
                std::unique_lock<std::mutex> lk(out_mu);
                out_cv.wait_for(lk, std::chrono::milliseconds(500), [this] {
                    return stop.load(std::memory_order_acquire);
                });
                continue;
            }

            ConfigPtr target_cfg = cfgp;
            OutputKey target_key = key;
            if (have_applied) {
                // 去抖：输出参数（ip/端口连续输入）稳定 400ms 后再重建后端，避免每次按键都握手。
                bool apply_now = false;
                auto stable_since = Clock::now();
                while (!stop.load(std::memory_order_acquire)) {
                    Sleep(25);
                    if (stop.load(std::memory_order_acquire)) break;
                    ConfigPtr newest = config_snapshot();
                    const OutputKey newest_key = output_key(*newest);
                    if (!(newest_key == target_key)) {
                        target_key = newest_key;
                        target_cfg = newest;
                        stable_since = Clock::now();
                    } else if (Clock::now() - stable_since >= std::chrono::milliseconds(400)) {
                        apply_now = true;
                        break;
                    }
                }
                if (stop.load(std::memory_order_acquire)) break;
                if (!apply_now) continue;
            }

            apply_output(*target_cfg);
            applied = target_key;
            have_applied = true;
        }
    }

    // ------------------------------------------------------------------ 瞄准主循环
    void aim_main() {
        apex::CaptureFeed& feed = *capture_feed;
        apex::Detector detector;
        aim::Aim aim;
        apex::Frame frame;
        std::vector<apex::Detection> raw;
        std::vector<apex::Detection> filtered;
        std::vector<apex::Detection> screen;
        DetDump det_dump;
        det_dump.open(exe_dir);
        int last_aim_frame_w = 0;
        int last_aim_frame_h = 0;
        int last_aim_origin_x = 0;
        int last_aim_origin_y = 0;
        int last_aim_client_w = 0;
        int last_aim_client_h = 0;

        std::string applied_model_key;
        bool model_ok = false;
        Clock::time_point model_retry_after{};
        // ---- 零拷贝 GPU 抓屏编排（aim 线程） ----
        bool gpu_consumer_active = false;      // 已绑定抓屏共享缓冲并让抓屏线程产出 GPU 帧
        std::uint64_t gpu_bound_generation = 0;
        std::uint64_t gpu_bound_luid = 0;
        std::uint64_t gpu_host_luid = 0;       // 最近一次看到的抓屏适配器（窗口暂关时保持，避免反复重建会话）
        std::string gpu_input_mode = "cpu";    // "gpu-shared" | "cpu"（日志/状态用）
        std::string gpu_note;                  // 零拷贝绑定失败原因（状态页“抓屏信息”）
        // FP16 默认模型加载失败、已回退 FP32 时的说明（状态页“回退原因”）；空串=未回退。
        std::string model_fallback_note;
        auto fallback_reason_text = [&]() {
            const std::string provider_note = detector.fallback_reason();
            if (model_fallback_note.empty()) return provider_note;
            return provider_note.empty() ? model_fallback_note
                                         : (model_fallback_note + "；" + provider_note);
        };
        std::string last_logged_env;
        apex::CaptureFeedState prev_cap;       // 上一日志窗口的抓屏累计值（算窗口平均/次数）

        // AI 管线分段计时：日志句柄常驻，窗口 ~1s 聚合；pending_wait_ms 记录两次成功处理帧之间的等待
        // （抓帧失败轮询、循环尾部休眠、推理失败重试），并入下一帧的 interval。
        FILE* ai_log = open_ai_timing_log();
        PaceTimer pace_timer;
        AiTimingWindow ai_win;
        ai_win.start = Clock::now();
        StableFps ai_stable;
        double pending_wait_ms = 0.0;
        double ai_avg[kAiStageCount] = {};
        struct CapWindow {
            unsigned long long produced = 0;
            unsigned long long reused = 0;
            double reuse_age_avg = 0.0;
            unsigned long long attempts = 0;
            unsigned long long timeouts = 0;
            unsigned long long cursor_only = 0;
            double acquire = 0.0;
            double frame_wait = 0.0;
            double gpu_copy = 0.0;
            double map_wait = 0.0;
            double memcpy = 0.0;
            double gpu_pre = 0.0;
        };
        // 抓屏线程累计值 → 本窗口平均/次数（与推理统计窗口同节拍；prev_cap 在 flush_ai 里更新）。
        auto cap_window = [&]() {
            CapWindow w;
            const apex::CaptureFeedState cs =
                capture_feed ? capture_feed->state() : apex::CaptureFeedState{};
            const unsigned long long dp =
                cs.produced >= prev_cap.produced ? cs.produced - prev_cap.produced : 0;
            w.produced = dp;
            w.attempts = cs.attempts >= prev_cap.attempts ? cs.attempts - prev_cap.attempts : 0;
            w.timeouts = cs.timeouts >= prev_cap.timeouts ? cs.timeouts - prev_cap.timeouts : 0;
            w.cursor_only =
                cs.cursor_only >= prev_cap.cursor_only ? cs.cursor_only - prev_cap.cursor_only : 0;
            w.reused = cs.reused >= prev_cap.reused ? cs.reused - prev_cap.reused : 0;
            if (w.reused > 0) {
                const double age_sum = cs.sum_reuse_age_ms - prev_cap.sum_reuse_age_ms;
                w.reuse_age_avg = age_sum > 0.0 ? age_sum / static_cast<double>(w.reused) : 0.0;
            }
            if (dp > 0) {
                const double d = static_cast<double>(dp);
                w.acquire = (cs.sum_acquire_ms - prev_cap.sum_acquire_ms) / d;
                w.frame_wait = (cs.sum_frame_wait_ms - prev_cap.sum_frame_wait_ms) / d;
                w.gpu_copy = (cs.sum_gpu_copy_ms - prev_cap.sum_gpu_copy_ms) / d;
                w.map_wait = (cs.sum_map_wait_ms - prev_cap.sum_map_wait_ms) / d;
                w.memcpy = (cs.sum_memcpy_ms - prev_cap.sum_memcpy_ms) / d;
                w.gpu_pre = (cs.sum_gpu_preprocess_ms - prev_cap.sum_gpu_preprocess_ms) / d;
            }
            return w;
        };
        auto fill_gpu_binding = [](const apex::GpuInputPool& pool, apex::GpuInputBinding& b) {
            b.ready = pool.ready;
            b.adapter_luid = pool.adapter_luid;
            b.generation = pool.generation;
            b.model_size = pool.model_size;
            b.input_255 = pool.input_255;
            b.slot_count = pool.slot_count;
            b.buffer_bytes = pool.buffer_bytes;
            for (int i = 0;
                 i < pool.slot_count && i < static_cast<int>(b.handles.size()); ++i) {
                b.handles[static_cast<std::size_t>(i)] =
                    static_cast<void*>(pool.handles[static_cast<std::size_t>(i)]);
            }
        };
        auto ai_meta = [&]() {
            const ConfigPtr cur = config_snapshot();
            const std::string fallback =
                fallback_reason_text().empty() ? std::string("-") : ai_one_line(fallback_reason_text());
            const apex::CaptureFeedState cs =
                capture_feed ? capture_feed->state() : apex::CaptureFeedState{};
            const CapWindow cw = cap_window();
            return ai_format("provider=%s fallback=%s model_input=%d dml_device=%d build=%s | "
                             "output=%s nms=%s region=%dx%d@%d,%d region_basis=client client=%dx%d | "
                             "target_fps=%d infer_input=%s | "
                             "cap_path=%s cap_acquire_avg=%.3f cap_dropped=%llu cap_produced=%llu | "
                             "cap_reused=%llu cap_reuse_age_avg=%.3f | "
                             "cap_frame_wait_avg=%.3f cap_gpu_copy_avg=%.3f cap_map_wait_avg=%.3f "
                             "cap_memcpy_avg=%.3f cap_gpu_pre_avg=%.3f | "
                             "cap_attempts=%llu cap_timeouts=%llu cap_cursor=%llu | gpu_note=%s",
                             detector.provider().empty() ? "-" : detector.provider().c_str(),
                             fallback.c_str(), detector.model_size(), cur->dml_device_id,
                             kBuildMode,
                             detector.output_is_end2end() ? "end2end" : "channels-first",
                             detector.output_is_end2end() ? "dedup" : "on", cs.width, cs.height,
                             cs.origin_x, cs.origin_y, cs.client_width, cs.client_height,
                             cur->target_fps, gpu_input_mode.c_str(),
                             cs.path.empty() ? "-" : cs.path.c_str(), cw.acquire, cs.dropped,
                             cs.produced, cw.reused, cw.reuse_age_avg,
                             cw.frame_wait, cw.gpu_copy, cw.map_wait, cw.memcpy,
                             cw.gpu_pre, cw.attempts, cw.timeouts, cw.cursor_only,
                             gpu_note.empty() ? "-" : ai_one_line(gpu_note).c_str());
        };
        auto flush_ai = [&](Clock::time_point now) {
            int frames = 0;
            double ai_fps = 0.0;
            double ai_fps_stable = 0.0;
            if (!ai_flush_window(ai_log, ai_win, now, ai_meta(), ai_stable, &frames, &ai_fps,
                                 &ai_fps_stable, ai_avg)) {
                return;
            }
            const apex::CaptureFeedState cs =
                capture_feed ? capture_feed->state() : apex::CaptureFeedState{};
            const CapWindow cw = cap_window();
            const ConfigPtr cur = config_snapshot();
            update_status([&](Status& s) {
                s.ai_fps = ai_fps;
                s.ai_fps_stable = ai_fps_stable;
                s.ai_frames = frames;
                s.ai_model_size = detector.model_size();
                s.ai_interval_ms = ai_avg[kAiInterval];
                s.ai_acquire_ms = cw.acquire;
                s.ai_cap_frame_wait_ms = cw.frame_wait;
                s.ai_cap_gpu_copy_ms = cw.gpu_copy;
                s.ai_cap_map_wait_ms = cw.map_wait;
                s.ai_cap_memcpy_ms = cw.memcpy;
                s.ai_cap_gpu_preprocess_ms = cw.gpu_pre;
                s.ai_cap_attempts = cw.attempts;
                s.ai_cap_timeouts = cw.timeouts;
                s.ai_cap_cursor_only = cw.cursor_only;
                s.ai_cap_path = cs.path;
                s.ai_zero_copy = cs.zero_copy;
                s.ai_target_fps = cur->target_fps;
                s.ai_preprocess_ms = ai_avg[kAiPreprocess];
                s.ai_run_ms = ai_avg[kAiRun];
                s.ai_decode_ms = ai_avg[kAiDecode];
                s.ai_post_ms = ai_avg[kAiPost];
                s.ai_aim_ms = ai_avg[kAiAim];
                s.ai_wait_ms = ai_avg[kAiWait];
                s.ai_pace_ms = ai_avg[kAiPace];
                s.ai_other_ms = ai_avg[kAiOther];
                s.ai_capture_dropped = cs.dropped;
                s.ai_cap_reused = cw.reused;
                s.ai_cap_reuse_age_ms = cw.reuse_age_avg;
                s.ai_capture_env = cs.env;
                s.ai_gpu_note = gpu_note;
            });
            prev_cap = cs;
        };

        auto fps_window = Clock::now();
        int fps_frames = 0;
        double fps = 0.0;
        Clock::time_point last_frame_time{};
        Clock::time_point last_aim_time{};
        bool have_last_aim = false;
        double inf_ema_ms = 0.0;
        bool have_inf_ema = false;
        float residual_x = 0.0f;
        float residual_y = 0.0f;

        while (!stop.load(std::memory_order_acquire)) {
            const ConfigPtr cfgp = config_snapshot();
            const config::AppConfig& c = *cfgp;
            Clock::time_point iter_start = Clock::now();
            // 检测区域边长（ROI）直接来自配置；变化在抓屏线程下一次 acquire 生效（重建 staging/GPU 池）。
            if (capture_feed) capture_feed->set_roi_side_px(c.roi_side_px);

            // ---------- 1) 模型：路径 / provider / 设备 / 归一化 / 抓屏适配器 变化时重建会话 ----------
            const std::string model_path = config::resolve_path(exe_dir, c.model_path);
            const bool want_gpu = c.provider != "cpu";
            apex::CaptureGpuHost host_now = feed.gpu_host();
            if (host_now.dxgi_ready && host_now.adapter_luid != 0) {
                gpu_host_luid = host_now.adapter_luid;
            }
            if (want_gpu && !host_now.dxgi_ready && !model_ok) {
                // 首次加载前给抓屏线程一点时间确定 DXGI 适配器（最多 400ms），
                // 避免先建旧 DML 会话、抓到帧后再重建一次（模型加载较慢）。
                const auto deadline = Clock::now() + std::chrono::milliseconds(400);
                while (!host_now.dxgi_ready && Clock::now() < deadline &&
                       !stop.load(std::memory_order_acquire)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    host_now = feed.gpu_host();
                }
            }
            const std::string host_key =
                (want_gpu && gpu_host_luid != 0)
                    ? ("gpu:" + std::to_string(gpu_host_luid))
                    : std::string("nogpu");
            const std::string model_key = model_path + '\n' + c.provider + '\n' +
                                          std::to_string(c.dml_device_id) + '\n' +
                                          (c.input_255 ? "1" : "0") + '\n' + host_key;
            const bool model_changed = (model_key != applied_model_key);
            if (model_changed || (!model_ok && Clock::now() >= model_retry_after)) {
                // 重建前关闭零拷贝输出；旧绑定随 detector.shutdown() 释放。
                gpu_consumer_active = false;
                gpu_input_mode = "cpu";
                feed.enable_gpu_output(false);
                gpu_bound_generation = 0;
                gpu_bound_luid = 0;
                detector.shutdown();
                applied_model_key = model_key;
                model_fallback_note.clear();
                std::string init_err;
                apex::GpuSessionHost gpu_host;
                if (want_gpu && gpu_host_luid != 0) {
                    gpu_host.available = true;
                    gpu_host.adapter_luid = gpu_host_luid;
                }
                model_ok = detector.init(model_path, c.provider, c.dml_device_id, c.input_255,
                                         init_err, gpu_host.available ? &gpu_host : nullptr);
                // 默认 FP16 模型文件缺失或会话加载失败时，自动回退同目录 FP32 模型并保留可用性。
                if (!model_ok) {
                    const std::string fp32_path = fp32_fallback_model_path(model_path);
                    if (!fp32_path.empty()) {
                        std::string fp32_err;
                        if (detector.init(fp32_path, c.provider, c.dml_device_id, c.input_255, fp32_err,
                                          gpu_host.available ? &gpu_host : nullptr)) {
                            std::string reason = init_err;
                            if (reason.size() > 160) reason = reason.substr(0, 160) + "...";
                            model_fallback_note = "FP16 模型加载失败，已回退 FP32 模型 " +
                                                  utf8_filename(fp32_path) + "（" + reason + "）";
                            model_ok = true;
                        } else {
                            init_err += "；FP32 回退模型也失败: " + fp32_err;
                        }
                    }
                }
                if (model_ok) {
                    ai_win = AiTimingWindow{};
                    ai_win.start = Clock::now();
                    ai_stable.reset();
                    iter_start = Clock::now();  // 模型初始化耗时不计入首帧 interval
                    pending_wait_ms = 0.0;
                    // 模型重建后旧目标框/平滑状态不再对应；下一帧从零开始。
                    aim.reset();
                    residual_x = 0.0f;
                    residual_y = 0.0f;
                    have_last_aim = false;
                    last_aim_frame_w = 0;
                    last_aim_frame_h = 0;
                    last_aim_origin_x = 0;
                    last_aim_origin_y = 0;
                    last_aim_client_w = 0;
                    last_aim_client_h = 0;
                    update_status([&](Status& s) {
                        s.model_ready = true;
                        s.provider = detector.provider();
                        s.output_layout = detector.output_layout();
                        s.fallback_reason = fallback_reason_text();
                        s.model_classes = model_classes_text(detector);
                        s.ai_model_size = detector.model_size();
                        s.model_error.clear();
                    });

                    // ---- 零拷贝 GPU 输入：下发模型规格 → 等抓屏池就绪 → 绑定共享缓冲 ----
                    gpu_note.clear();
                    if (detector.provider() == "directml" && detector.gpu_capable() && want_gpu &&
                        host_now.dxgi_ready && host_now.adapter_luid != 0) {
                        feed.configure_gpu_input(detector.model_size(), c.input_255);
                        apex::GpuInputPool pool;
                        const auto pool_deadline = Clock::now() + std::chrono::milliseconds(2000);
                        for (;;) {
                            pool = feed.gpu_output();
                            if (pool.ready && pool.adapter_luid == host_now.adapter_luid &&
                                pool.model_size == detector.model_size() &&
                                pool.input_255 == c.input_255) {
                                break;
                            }
                            if (Clock::now() >= pool_deadline ||
                                stop.load(std::memory_order_acquire)) {
                                break;
                            }
                            std::this_thread::sleep_for(std::chrono::milliseconds(2));
                        }
                        apex::GpuInputBinding binding;
                        fill_gpu_binding(pool, binding);
                        std::string bind_err;
                        if (pool.ready && detector.bind_gpu_input(binding, bind_err)) {
                            gpu_consumer_active = true;
                            gpu_input_mode = "gpu-shared";
                            gpu_bound_generation = pool.generation;
                            gpu_bound_luid = pool.adapter_luid;
                            feed.enable_gpu_output(true);
                        } else {
                            gpu_note = pool.ready ? ("零拷贝绑定失败: " + bind_err)
                                                  : std::string("零拷贝输入池未就绪（等待超时）");
                            feed.configure_gpu_input(0, false);
                        }
                    } else {
                        if (detector.provider() == "directml" && !detector.gpu_capable()) {
                            gpu_note = detector.fallback_reason().empty()
                                           ? std::string("当前 DML 会话非零拷贝会话（CPU 输入）")
                                           : detector.fallback_reason();
                        }
                        feed.configure_gpu_input(0, false);
                    }
                } else {
                    feed.configure_gpu_input(0, false);
                    model_retry_after = Clock::now() + std::chrono::milliseconds(1000);
                    aim.set_trigger(false);
                    update_status([&](Status& s) {
                        s.model_ready = false;
                        s.provider.clear();
                        s.output_layout.clear();
                        s.fallback_reason.clear();
                        s.model_classes.clear();
                        s.model_error = init_err;
                        s.fps = 0.0;
                        s.inference_ms = 0.0;
                        s.trigger_down = false;
                        reset_aim_fields(s);
                    });
                }
            }
            if (!model_ok) {
                if (!sleep_ms(50)) break;
                pending_wait_ms = 0.0;
                continue;
            }

            // 抓屏环境诊断：首次/发生变化时写 ai_timing.log 注释行并更新状态页（客户日志可直接定位）。
            {
                const apex::CaptureFeedState cs_env = feed.state();
                if (!cs_env.env.empty() && cs_env.env != last_logged_env) {
                    last_logged_env = cs_env.env;
                    if (ai_log != nullptr) {
                        std::fprintf(ai_log, "# capture_env: %s\n", cs_env.env.c_str());
                        std::fflush(ai_log);
                    }
                    update_status([&](Status& s) { s.ai_capture_env = cs_env.env; });
                }
            }

            // ---------- 1b) 零拷贝绑定维护：池重建（access lost）/ 适配器变化 / 运行期回退 ----------
            if (detector.provider() != "directml" || !detector.gpu_capable()) {
                if (gpu_consumer_active) {
                    gpu_consumer_active = false;
                    gpu_input_mode = "cpu";
                    feed.enable_gpu_output(false);
                    if (gpu_note.empty()) gpu_note = detector.fallback_reason();
                }
            } else if (gpu_consumer_active) {
                const apex::CaptureGpuHost h = feed.gpu_host();
                const apex::GpuInputPool p = feed.gpu_output();
                if (!p.ready || !h.dxgi_ready || p.adapter_luid != gpu_bound_luid ||
                    h.adapter_luid != gpu_bound_luid) {
                    // 抓屏池/适配器失效（access lost、回退 GDI、窗口换显示器）：先退回 CPU 抓屏帧；
                    // 适配器变化时 host_key 变化会在下一轮触发会话重建。
                    gpu_consumer_active = false;
                    gpu_input_mode = "cpu";
                    feed.enable_gpu_output(false);
                    gpu_note = "zero-copy lost (capture pool/adapter changed), fallback to CPU frames";
                } else if (p.generation != gpu_bound_generation) {
                    // 同一适配器上抓屏池重建（例如 access lost 后重新 DuplicateOutput）：重新绑定句柄。
                    apex::GpuInputBinding binding;
                    fill_gpu_binding(p, binding);
                    std::string be;
                    if (detector.bind_gpu_input(binding, be)) {
                        gpu_bound_generation = p.generation;
                        gpu_note.clear();
                    } else {
                        gpu_consumer_active = false;
                        gpu_input_mode = "cpu";
                        feed.enable_gpu_output(false);
                        feed.configure_gpu_input(0, false);
                        gpu_note = "零拷贝重绑失败: " + be;
                    }
                }
            } else {
                // 尚未启用：池就绪且规格匹配时尝试绑定（覆盖抓屏池晚就绪/恢复后的重新启用）。
                const apex::CaptureGpuHost h = feed.gpu_host();
                const apex::GpuInputPool p = feed.gpu_output();
                if (h.dxgi_ready && p.ready && p.adapter_luid == h.adapter_luid &&
                    p.model_size == detector.model_size() && p.input_255 == c.input_255) {
                    apex::GpuInputBinding binding;
                    fill_gpu_binding(p, binding);
                    std::string be;
                    if (detector.bind_gpu_input(binding, be)) {
                        gpu_consumer_active = true;
                        gpu_input_mode = "gpu-shared";
                        gpu_bound_generation = p.generation;
                        gpu_bound_luid = p.adapter_luid;
                        gpu_note.clear();
                        feed.enable_gpu_output(true);
                    } else {
                        gpu_note = "零拷贝绑定失败: " + be;
                        feed.configure_gpu_input(0, false);
                    }
                }
            }

            // ---------- 2) 取帧（CaptureFeed；抓帧/回读与推理并行；无新帧时复用上一帧） ----------
            // 零拷贝已启用时取 GPU 槽位（元数据 + 共享缓冲索引），否则取 CPU 帧。
            // 有新帧取新帧；没有新 Ready 帧时 CaptureFeed 立即返回上次消费的帧（GPU 槽位保持 InUse /
            // CPU out 保持不变），推理不再被新帧供给卡住。每 100ms 超时仅在“尚无任何可复用帧”或
            // 窗口消失后触发：仍能刷新状态页并及时响应 stop。
            const Clock::time_point consume_start = Clock::now();
            apex::GpuFrame gframe;
            bool used_gpu = false;
            apex::CaptureFeed::Consume consumed = apex::CaptureFeed::Consume::Timeout;
            if (gpu_consumer_active) {
                consumed = feed.consume_gpu(gframe, 100);
                used_gpu = consumed == apex::CaptureFeed::Consume::Frame;
            } else {
                consumed = feed.consume(frame, 100);
            }
            const Clock::time_point frame_arrival = Clock::now();
            if (consumed == apex::CaptureFeed::Consume::Stopped) break;
            if (consumed == apex::CaptureFeed::Consume::Timeout) {
                const apex::CaptureFeedState ts = feed.state();
                const Clock::time_point now_t = Clock::now();
                update_status([&](Status& s) {
                    s.apex_found = ts.apex_found;
                    s.capture_active = ts.active;
                    s.capture_fallback = ts.fallback;
                    s.capture_mode = ts.mode;
                    s.capture_error = ts.error;
                });
                if ((now_t - last_frame_time) > std::chrono::milliseconds(700)) {
                    // 长时间无新帧（窗口最小化/关闭/抓屏异常）：清零 FPS/瞄准并重置统计窗口，避免空闲污染恢复后的区间。
                    fps = 0.0;
                    fps_frames = 0;
                    fps_window = now_t;
                    aim.set_trigger(false);
                    pending_wait_ms = 0.0;
                    ai_win = AiTimingWindow{};
                    ai_win.start = now_t;
                    ai_stable.reset();
                    update_status([](Status& s) {
                        s.fps = 0.0;
                        s.trigger_down = false;
                        reset_aim_fields(s);
                    });
                } else {
                    pending_wait_ms += ms_between(iter_start, now_t);
                }
                continue;
            }
            const double consume_wait_ms = ms_between(consume_start, frame_arrival);
            const apex::CaptureFeedState cs = feed.state();
            last_frame_time = frame_arrival;

            if (used_gpu) {
                // GPU 帧没有 CPU 像素：用元数据填充几何字段（推理从共享缓冲取数，不读 frame.pixels）。
                frame.width = gframe.width;
                frame.height = gframe.height;
                frame.origin_x = gframe.origin_x;
                frame.origin_y = gframe.origin_y;
                frame.client_width = gframe.client_width;
                frame.client_height = gframe.client_height;
            }

            // ---------- 4) 推理 ----------
            const auto infer_start = Clock::now();
            apex::PredictTimings predict_times;
            std::string predict_err;
            bool predict_ok = false;
            if (used_gpu) {
                predict_ok = detector.predict_gpu(gframe.slot, raw, predict_err, &predict_times);
                // 不再每帧 release：CaptureFeed 以 InUse 持有该槽位供无新帧时复用；下一次 consume_gpu
                // 取到新帧时自动归还旧槽位，切换路径/停止/池重建时释放。
                if (!predict_ok && detector.provider() != "directml") {
                    // 运行期 DML 失败 → Detector 已重建 CPU 会话；关闭零拷贝，后续用 CPU 抓屏帧。
                    gpu_consumer_active = false;
                    gpu_input_mode = "cpu";
                    feed.enable_gpu_output(false);
                    feed.configure_gpu_input(0, false);
                    gpu_note = "DirectML 运行失败，已回退 CPU 推理";
                }
            } else {
                predict_ok = detector.predict(frame.pixels.data(), frame.width, frame.height, raw,
                                              predict_err, &predict_times);
            }
            if (!predict_ok) {
                aim.set_trigger(false);
                update_status([&](Status& s) {
                    // 运行期回退（auto 模式下 DML 失败后重建 CPU 会话）可能改变 provider/原因，需刷新。
                    s.model_ready = detector.ready();
                    s.provider = detector.provider();
                    s.output_layout = detector.output_layout();
                    s.fallback_reason = fallback_reason_text();
                    s.model_error = predict_err;
                    s.fps = 0.0;
                    s.trigger_down = false;
                    reset_aim_fields(s);
                });
                if (!sleep_ms(10)) break;
                pending_wait_ms += ms_between(iter_start, Clock::now());
                continue;
            }
            const double infer_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - infer_start).count();
            inf_ema_ms = have_inf_ema ? (inf_ema_ms * 0.9 + infer_ms * 0.1) : infer_ms;
            have_inf_ema = true;

            // ---------- 5) 置信度过滤 + 同类去重 + 区域像素 -> 客户区屏幕坐标 ----------
            const Clock::time_point post_start = Clock::now();
            filtered.clear();
            const float conf = static_cast<float>(c.conf_threshold);
            for (const apex::Detection& d : raw) {
                if (std::isfinite(d.score) && d.score >= conf && std::isfinite(d.cx) &&
                    std::isfinite(d.cy) && std::isfinite(d.w) && std::isfinite(d.h) && d.w > 0.0f &&
                    d.h > 0.0f) {
                    filtered.push_back(d);
                }
            }
            // 26s 的 end2end [1,300,6]：不需要整类二次 NMS，但实测 conf=0.15 下 one2one TopK
            // 仍会输出同目标重复框（IoU 0.71–0.98，70/3085 帧同目标双框且低分框更近准星被选中），
            // 因此走 nms_for_output 的轻量重复框清理（IoU>=0.65）；640 模型仍走常规 NMS 0.45。
            const bool end2end_output = detector.output_is_end2end();
            const std::vector<apex::Detection> kept =
                apex::nms_for_output(filtered, end2end_output, kAimNmsIou);
            const apex::Letterbox lb =
                apex::make_letterbox(frame.width, frame.height, detector.model_size());
            screen.clear();
            screen.reserve(kept.size());
            // 中心区域像素 -> 客户区屏幕坐标（区域左上角偏移 + 缩放反算）；FOV/选靶/磁吸都用屏幕 px。
            for (const apex::Detection& d : kept) {
                screen.push_back(apex::model_to_client(d, lb, frame.origin_x, frame.origin_y));
            }

            // 多类别：过阈值 + 去重后按 class_id 统计（检测仅覆盖中心区域；队友/装置等全部显示）。
            std::map<int, int> class_counts;
            for (const apex::Detection& d : screen) ++class_counts[d.class_id];
            std::string class_summary;
            for (const auto& [id, count] : class_counts) {
                if (!class_summary.empty()) class_summary += " · ";
                class_summary += class_label(detector, id) + " " + std::to_string(count);
            }
            const double post_ms = ms_between(post_start, Clock::now());

            // ---------- 6) 自瞄（触发键按住才输出） ----------
            const Clock::time_point aim_start = Clock::now();
            // 有效吸附半径按「实际抓取 ROI 边长」派生（客户区过小时实际 ROI 会小于配置值），
            // 保证选靶半径 <= ROI 半宽，且与当前帧坐标系严格一致。
            const int roi_actual_side = std::max(1, std::min(frame.width, frame.height));
            const float effective_aim_radius =
                static_cast<float>(apex::roi_derived_aim_radius_px(roi_actual_side));
            aim::AimParams aim_params = aim::params_from_config(c);
            aim_params.fov_radius_px = effective_aim_radius;
            aim.set_params(aim_params);
            // 准星始终是完整客户区中心；检测区域居中，但客户区尺寸变化时两者都要按新客户区重算。
            const int client_w = frame.client_width > 0 ? frame.client_width : frame.width;
            const int client_h = frame.client_height > 0 ? frame.client_height : frame.height;
            const float crosshair_x = static_cast<float>(client_w) * 0.5f;
            const float crosshair_y = static_cast<float>(client_h) * 0.5f;
            // 多类别/多 id 选靶（策略固定，不暴露为滑块）：0=敌人 优先 → 2=倒地；队友(1)/装置(3) 不参与。
            // 先在该类别 FOV 内候选中选最近准星；Aim 内部再对上一帧目标做时间滞回。
            const std::vector<apex::Detection> aim_input = aim::filter_by_class_priority(
                screen, crosshair_x, crosshair_y, aim_params.fov_radius_px, kTargetClassPriority);
            const int aim_candidates = static_cast<int>(aim_input.size());
            const bool trigger_down = c.trigger_vk != 0 && (::GetAsyncKeyState(c.trigger_vk) & 0x8000) != 0;
            // 检测区域尺寸/原点或客户区尺寸变化（ROI 调整、2048x1152 <-> 2560x1440）：
            // 屏幕坐标基准改变，必须丢弃旧目标框与平滑状态；否则旧坐标会参与滞回/复位判定。
            if (frame.width != last_aim_frame_w || frame.height != last_aim_frame_h ||
                frame.origin_x != last_aim_origin_x || frame.origin_y != last_aim_origin_y ||
                client_w != last_aim_client_w || client_h != last_aim_client_h) {
                aim.reset();
                residual_x = 0.0f;
                residual_y = 0.0f;
                have_last_aim = false;
                last_aim_frame_w = frame.width;
                last_aim_frame_h = frame.height;
                last_aim_origin_x = frame.origin_x;
                last_aim_origin_y = frame.origin_y;
                last_aim_client_w = client_w;
                last_aim_client_h = client_h;
            }
            aim.set_trigger(trigger_down);
            const auto now = Clock::now();
            double dt = 1.0 / 60.0;
            if (have_last_aim) dt = std::chrono::duration<double>(now - last_aim_time).count();
            last_aim_time = now;
            have_last_aim = true;
            dt = std::clamp(dt, 1.0 / 1000.0, 0.25);
            const aim::AimOutput out =
                aim.update(aim_input, crosshair_x, crosshair_y, static_cast<float>(dt));
            const bool aim_magnetic = out.target.valid && out.target.strength > 0.0f;

            int sent_dx = 0;
            int sent_dy = 0;
            bool output_ok = false;
            if (trigger_down) {
                // 保留小数残差，避免小幅位移被逐帧取整吞掉。
                residual_x += out.delta.dx;
                residual_y += out.delta.dy;
                sent_dx = static_cast<int>(std::lround(residual_x));
                sent_dy = static_cast<int>(std::lround(residual_y));
                residual_x = std::clamp(residual_x - static_cast<float>(sent_dx), -8.0f, 8.0f);
                residual_y = std::clamp(residual_y - static_cast<float>(sent_dy), -8.0f, 8.0f);
                if (sent_dx != 0 || sent_dy != 0) output_ok = router.move_mouse(sent_dx, sent_dy);
            } else {
                residual_x = 0.0f;
                residual_y = 0.0f;
            }
            const double aim_ms = ms_between(aim_start, Clock::now());
            // 诊断转储（默认关闭；仅当 _scratch/det_dump.on 存在时写入，位于计时区外，不改变正常路径指标）。
            if (!used_gpu) {
                det_dump.frame(frame, raw, kept, screen, aim_input, out, detector.model_size(),
                               end2end_output, true, conf, crosshair_x, crosshair_y);
            }

            // ---------- 7) 帧率统计（0.5s 窗口） ----------
            ++fps_frames;
            const double fps_window_s = std::chrono::duration<double>(now - fps_window).count();
            if (fps_window_s >= 0.5) {
                fps = static_cast<double>(fps_frames) / fps_window_s;
                fps_frames = 0;
                fps_window = now;
            }

            // ---------- 8) 发布状态 ----------
            update_status([&](Status& s) {
                s.apex_found = cs.apex_found;
                s.capture_active = cs.active;
                s.capture_fallback = cs.fallback;
                s.capture_mode = cs.mode;
                s.capture_error = cs.error;
                s.frame_width = frame.width;
                s.frame_height = frame.height;
                s.frame_origin_x = frame.origin_x;
                s.frame_origin_y = frame.origin_y;
                s.frame_client_width = client_w;
                s.frame_client_height = client_h;
                s.roi_side_px = c.roi_side_px;
                s.aim_radius_px = static_cast<int>(std::lround(effective_aim_radius));
                s.model_ready = detector.ready();
                s.provider = detector.provider();
                s.output_layout = detector.output_layout();
                s.fallback_reason = fallback_reason_text();
                s.model_classes = model_classes_text(detector);
                s.model_error.clear();
                s.fps = fps;
                s.inference_ms = inf_ema_ms;
                s.detection_count = static_cast<int>(screen.size());
                s.detection_class_summary = class_summary;
                s.aim_candidates = aim_candidates;
                s.aim_magnetic = aim_magnetic;
                s.trigger_down = trigger_down;
                s.target_valid = out.target.valid;
                if (out.target.valid) {
                    s.target_cx = out.target.box.cx;
                    s.target_cy = out.target.box.cy;
                    s.target_aim_x = out.target.aim_point.x;
                    s.target_aim_y = out.target.aim_point.y;
                    s.target_distance = out.target.box_distance;
                    s.target_strength = out.target.strength;
                    s.target_score = out.target.box.score;
                    s.target_head = out.target.head;
                    s.target_class_id = out.target.box.class_id;
                    s.target_class_name = detector.class_name(out.target.box.class_id);
                    s.target_magnetic = out.target.magnetic;
                } else {
                    s.target_cx = 0.0f;
                    s.target_cy = 0.0f;
                    s.target_aim_x = 0.0f;
                    s.target_aim_y = 0.0f;
                    s.target_distance = 0.0f;
                    s.target_strength = 0.0f;
                    s.target_score = 0.0f;
                    s.target_head = true;
                    s.target_class_id = -1;
                    s.target_class_name.clear();
                    s.target_magnetic = 0.0f;
                }
                s.delta_dx = out.delta.dx;
                s.delta_dy = out.delta.dy;
                s.sent_dx = sent_dx;
                s.sent_dy = sent_dy;
                s.output_ok = output_ok;
            });

            // ---------- 9) 目标帧率限速 + AI 管线分段计时 ----------
            {
                // 目标帧率：整帧预算 1000/target_fps（含取帧/复用旧帧与全部处理）；忙完未用完就等待补齐，
                // 超预算不追帧。抓屏线程独立运行，不按刷新率设限，始终用最新帧覆盖邮箱旧帧。
                const int target_fps =
                    std::clamp(c.target_fps, config::kTargetFpsMin, config::kTargetFpsMax);
                const double budget_ms = 1000.0 / static_cast<double>(target_fps);
                double pace_ms = 0.0;
                const double work_ms = ms_between(iter_start, Clock::now());
                if (work_ms < budget_ms) {
                    const double remain_ms = budget_ms - work_ms;
                    const auto pace_start = Clock::now();
                    const auto deadline =
                        pace_start + std::chrono::duration_cast<Clock::duration>(
                                         std::chrono::duration<double, std::milli>(remain_ms));
                    pace_timer.wait_until(deadline, stop);
                    pace_ms = ms_between(pace_start, Clock::now());
                }
                const double frame_work_ms = ms_between(iter_start, Clock::now());
                const double interval_ms = pending_wait_ms + frame_work_ms;
                // wait = aim 线程等待新帧（含本轮 consume 阻塞 + 之前的超时等待）；其余为处理阶段。
                const double wait_total_ms = pending_wait_ms + consume_wait_ms;
                const double measured_ms = wait_total_ms + predict_times.preprocess_ms +
                                           predict_times.run_ms + predict_times.decode_ms +
                                           post_ms + aim_ms + pace_ms;
                double other_ms = interval_ms - measured_ms;
                if (other_ms < 0.0) other_ms = 0.0;
                const double ai_sample[kAiStageCount] = {
                    interval_ms, wait_total_ms, predict_times.preprocess_ms,
                    predict_times.run_ms, predict_times.decode_ms, post_ms,
                    aim_ms, pace_ms, other_ms};
                // 多目标/多类别观测（26s 模型实机核对：检出数、候选数、类别分布、命中帧数）。
                const int det_count = static_cast<int>(screen.size());
                ai_win.det_sum += det_count;
                ai_win.det_max = std::max(ai_win.det_max, det_count);
                ai_win.cand_sum += aim_candidates;
                if (out.target.valid) ++ai_win.target_frames;
                if (!class_summary.empty()) ai_win.last_classes = class_summary;
                ai_window_add(ai_win, ai_sample);
                pending_wait_ms = 0.0;
                flush_ai(Clock::now());
            }

            // 抓屏节拍/回退降速由 CaptureFeed 线程负责；aim 线程只按目标帧率补齐预算。
        }

        if (ai_log != nullptr) {
            std::fclose(ai_log);
            ai_log = nullptr;
        }
        det_dump.close();

        update_status([](Status& s) {
            s.model_ready = false;
            s.capture_active = false;
            s.fps = 0.0;
            s.inference_ms = 0.0;
            s.trigger_down = false;
            reset_aim_fields(s);
        });
    }

    // ------------------------------------------------------------------ 生命周期
    void stop_threads() {
        stop.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(out_mu);
        }
        out_cv.notify_all();
        if (controller) controller->request_stop();
        // 先停抓屏线程（唤醒 aim 线程阻塞的 consume），再 join aim 线程。
        if (capture_feed) capture_feed->stop();

        if (aim_thread.joinable()) aim_thread.join();
        if (strafe_tick_thread.joinable()) strafe_tick_thread.join();
        if (strafe_hook_thread.joinable()) strafe_hook_thread.join();
        if (output_thread.joinable()) output_thread.join();
        controller.reset();
        capture_feed.reset();

        router.shutdown();
        running.store(false, std::memory_order_release);
        update_status([](Status& s) {
            s.running = false;
            s.hook_active = false;
            s.model_ready = false;
            s.capture_active = false;
            s.fps = 0.0;
            s.inference_ms = 0.0;
            s.trigger_down = false;
            s.strafe_directions.clear();
            s.strafe_injected_keys.clear();
            s.strafe_transition_active = false;
            s.strafe_lurch_active = false;
            s.strafe_lurch_phase_down = false;
            s.strafe_turbo_jump_active = false;
            s.strafe_turbo_jump_phase_down = false;
            s.backend_ready = false;
            reset_aim_fields(s);
        });
    }
};

Engine::Engine() : impl_(std::make_unique<Impl>()) {}
Engine::~Engine() { stop(); }

bool Engine::start(const config::AppConfig& initial_config, std::string* err) {
    Impl& d = *impl_;
    if (d.running.load(std::memory_order_acquire)) {
        if (err) *err = "引擎已在运行";
        return false;
    }

    // 清理上一次运行可能残留的线程/后端（幂等）。
    d.stop_threads();

    d.stop.store(false, std::memory_order_release);
    d.overlay_visible.store(true, std::memory_order_release);
    d.strafe_reload.store(false, std::memory_order_release);
    d.hotkey_suppressed.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(d.status_mu);
        d.status = Status{};
    }

    d.exe_dir = config::exe_dir();
    d.store_config(initial_config);
    // 抓屏线程先于 aim 线程启动：持续抓帧/回读，aim 线程只消费最新帧。
    d.capture_feed = std::make_unique<apex::CaptureFeed>();
    d.capture_feed->set_roi_side_px(d.config_snapshot()->roi_side_px);
    d.capture_feed->start();

    // 启动身法线程前读取初始键位映射（autoexec.cfg 相对 exe 目录 / 绝对路径）。
    {
        const ConfigPtr cfgp = d.config_snapshot();
        std::string km_err;
        apex::KeyMap km =
            strafe::load_autoexec(config::resolve_path(d.exe_dir, cfgp->strafe_cfg_path), km_err);
        {
            std::lock_guard<std::mutex> lk(d.keymap_mu);
            d.keymap = km;
        }
        d.applied_strafe_cfg_path = cfgp->strafe_cfg_path;
        strafe::StrafeOptions strafe_opts;
        strafe_opts.enabled = cfgp->strafe_enabled;
        strafe_opts.transition_ms = cfgp->transition_ms;
        strafe_opts.lurch_down_ms = cfgp->lurch_down_ms;
        strafe_opts.lurch_up_ms = cfgp->lurch_up_ms;
        strafe_opts.turbo_jump_start_delay_ms = cfgp->turbo_jump_start_delay_ms;
        strafe_opts.turbo_jump_down_ms = cfgp->turbo_jump_down_ms;
        strafe_opts.turbo_jump_up_ms = cfgp->turbo_jump_up_ms;
        strafe_opts.log_path = strafe_emit_log_path();
        d.controller = std::make_unique<strafe::StrafeController>(km, &d.router, strafe_opts);
        d.update_status([&](Status& s) {
            s.strafe_error = km_err;
            s.keymap_bindings = static_cast<int>(km.vk_to_dirs.size());
            s.strafe_enabled = cfgp->strafe_enabled;
            s.strafe_directions.clear();
            s.strafe_injected_keys.clear();
            s.strafe_transition_active = false;
            s.strafe_lurch_active = false;
            s.strafe_lurch_phase_down = false;
            s.strafe_turbo_jump_active = false;
            s.strafe_turbo_jump_phase_down = false;
        });
    }

    d.running.store(true, std::memory_order_release);
    try {
        d.aim_thread = std::thread([&d] { d.aim_main(); });
        d.strafe_hook_thread = std::thread([&d] { d.strafe_hook_main(); });
        d.strafe_tick_thread = std::thread([&d] {
            if (d.controller) d.controller->run();
        });
        d.output_thread = std::thread([&d] { d.output_main(); });
    } catch (const std::exception& e) {
        d.stop_threads();
        if (err) *err = std::string("创建工作线程失败: ") + e.what();
        return false;
    }

    d.update_status([](Status& s) { s.running = true; });
    if (err) err->clear();
    return true;
}

void Engine::stop() {
    if (!impl_) return;
    impl_->stop_threads();
}

bool Engine::running() const noexcept { return impl_->running.load(std::memory_order_acquire); }

void Engine::set_config(const config::AppConfig& cfg) { impl_->store_config(cfg); }

Engine::ConfigPtr Engine::config() const { return impl_->config_snapshot(); }

Status Engine::status() const {
    Status out;
    {
        std::lock_guard<std::mutex> lk(impl_->status_mu);
        out = impl_->status;
    }
    out.running = impl_->running.load(std::memory_order_acquire);
    out.overlay_visible = impl_->overlay_visible.load(std::memory_order_acquire);
    if (impl_->router.has_backend()) {
        out.backend_kind = kind_text(impl_->router.active_kind());
    } else {
        const ConfigPtr cfgp = impl_->config_snapshot();
        out.backend_kind = cfgp->output_backend;
    }
    out.backend_ready = impl_->router.ready();
    out.backend_status = impl_->router.status();
    return out;
}

apex::KeyMap Engine::keymap() const {
    std::lock_guard<std::mutex> lk(impl_->keymap_mu);
    return impl_->keymap;
}

void Engine::request_strafe_reload() { impl_->strafe_reload.store(true, std::memory_order_release); }

void Engine::toggle_overlay() {
    impl_->overlay_visible.store(!impl_->overlay_visible.load(std::memory_order_acquire),
                                 std::memory_order_release);
}

void Engine::set_overlay_visible(bool visible) {
    impl_->overlay_visible.store(visible, std::memory_order_release);
}

bool Engine::overlay_visible() const noexcept {
    return impl_->overlay_visible.load(std::memory_order_acquire);
}

void Engine::set_hotkey_capture(bool capturing) {
    impl_->hotkey_suppressed.store(capturing, std::memory_order_release);
}

}  // namespace engine
