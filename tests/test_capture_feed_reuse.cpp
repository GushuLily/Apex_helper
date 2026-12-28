// CaptureFeed 无新帧复用旧帧的确定性单测：不启动抓屏线程，用注入 API 直接驱动邮箱。
// 覆盖：CPU 帧复用（out 保持上一帧）、GPU 槽位复用（保持 InUse）、复用期间生产新帧不会覆盖复用槽位、
// 新帧到达后下一轮取新帧并归还旧槽位、release_gpu / 路径切换清除复用、复用不计入 produced/dropped。
#include <doctest.h>

#include "capture_feed.hpp"

#include <chrono>
#include <cstdint>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

apex::Frame make_frame(std::uint8_t fill, int w = 4, int h = 3) {
    apex::Frame f;
    f.width = w;
    f.height = h;
    f.origin_x = 11;
    f.origin_y = 12;
    f.client_width = 2560;
    f.client_height = 1440;
    f.pixels.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4u, fill);
    return f;
}

apex::GpuFrame make_gpu(int origin_x) {
    apex::GpuFrame g;
    g.width = 416;
    g.height = 416;
    g.origin_x = origin_x;
    g.origin_y = 7;
    g.client_width = 2560;
    g.client_height = 1440;
    return g;
}

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

}  // namespace

TEST_CASE("capture_feed: CPU 无新帧复用上一帧、不阻塞、不计 produced/dropped") {
    apex::CaptureFeed feed;
    apex::Frame out;
    bool reused = false;
    double age = -1.0;

    // 冷启动（尚无任何可复用帧）：等待超时，不改动 out。
    out.pixels.assign(3, 0xEE);
    CHECK(feed.consume(out, 5, &reused, &age) == apex::CaptureFeed::Consume::Timeout);
    CHECK(out.pixels.size() == 3u);
    CHECK(out.pixels[0] == 0xEE);

    // 第一帧：正常消费，reused=false、age=0。
    feed.inject_cpu_frame(make_frame(0x11));
    CHECK(feed.consume(out, 0, &reused, &age) == apex::CaptureFeed::Consume::Frame);
    CHECK_FALSE(reused);
    CHECK(age == doctest::Approx(0.0));
    CHECK(out.width == 4);
    CHECK(out.height == 3);
    CHECK(out.origin_x == 11);
    CHECK(out.pixels.size() == 48u);
    CHECK(out.pixels[0] == 0x11);
    {
        const apex::CaptureFeedState st = feed.state();
        CHECK(st.produced == 1u);
        CHECK(st.dropped == 0u);
        CHECK(st.reused == 0u);
    }

    // 无新帧：立即复用上一帧（timeout_ms=100 不应被阻塞），out 保持不变，帧龄被记录。
    const Clock::time_point t0 = Clock::now();
    CHECK(feed.consume(out, 100, &reused, &age) == apex::CaptureFeed::Consume::Frame);
    const double waited = ms_since(t0);
    CHECK(reused);
    CHECK(age >= 0.0);
    CHECK(waited < 80.0);  // 若误走等待超时分支会 >=100ms
    CHECK(out.pixels[0] == 0x11);
    CHECK(out.width == 4);
    {
        const apex::CaptureFeedState st = feed.state();
        CHECK(st.produced == 1u);
        CHECK(st.dropped == 0u);
        CHECK(st.reused == 1u);
        CHECK(st.sum_reuse_age_ms >= 0.0);
        CHECK(st.reuse_age_ms >= 0.0);
        CHECK(st.produced == 1u);  // 复用不增加 produced
    }

    // 连续复用：reused 递增、帧龄不回退、produced/dropped 不变。
    CHECK(feed.consume(out, 100, &reused, &age) == apex::CaptureFeed::Consume::Frame);
    CHECK(reused);
    const double second_age = age;
    CHECK(second_age >= 0.0);
    {
        const apex::CaptureFeedState st = feed.state();
        CHECK(st.reused == 2u);
        CHECK(st.produced == 1u);
        CHECK(st.dropped == 0u);
        CHECK(st.sum_reuse_age_ms >= second_age);
    }

    // 复用期间新帧到达：下一轮取新帧，reused=false，out 被换成新帧。
    feed.inject_cpu_frame(make_frame(0x22, 5, 2));
    CHECK(feed.consume(out, 0, &reused, &age) == apex::CaptureFeed::Consume::Frame);
    CHECK_FALSE(reused);
    CHECK(age == doctest::Approx(0.0));
    CHECK(out.width == 5);
    CHECK(out.height == 2);
    CHECK(out.pixels.size() == 40u);
    CHECK(out.pixels[0] == 0x22);
    {
        const apex::CaptureFeedState st = feed.state();
        CHECK(st.produced == 2u);
        CHECK(st.dropped == 0u);  // 旧帧已被消费，新帧不是覆盖丢弃
    }
    // 新帧同样可被复用。
    CHECK(feed.consume(out, 100, &reused, &age) == apex::CaptureFeed::Consume::Frame);
    CHECK(reused);
    CHECK(out.pixels[0] == 0x22);
    CHECK(feed.state().reused == 3u);

    // 未消费帧被新帧覆盖：计 dropped；覆盖后的 latest 才是被消费/复用的帧。
    feed.inject_cpu_frame(make_frame(0x33));
    feed.inject_cpu_frame(make_frame(0x44));
    {
        const apex::CaptureFeedState st = feed.state();
        CHECK(st.produced == 4u);
        CHECK(st.dropped == 1u);
        CHECK(st.reused == 3u);
    }
    CHECK(feed.consume(out, 0, &reused, &age) == apex::CaptureFeed::Consume::Frame);
    CHECK_FALSE(reused);
    CHECK(out.pixels[0] == 0x44);
    CHECK(feed.state().dropped == 1u);

    // 切换到 GPU 输出：CPU 复用帧作废（即使帧仍在 out 里也不应再复用）。
    feed.enable_gpu_output(true);
    out.pixels.assign(2, 0xCC);  // 验证不会拿旧 out 当可复用帧返回
    CHECK(feed.consume(out, 5, &reused, &age) == apex::CaptureFeed::Consume::Timeout);
    CHECK(out.pixels.size() == 2u);
    CHECK(out.pixels[0] == 0xCC);

    // 切换回来后必须等新帧；注入后才恢复。
    feed.enable_gpu_output(false);
    CHECK(feed.consume(out, 5, &reused, &age) == apex::CaptureFeed::Consume::Timeout);
    feed.inject_cpu_frame(make_frame(0x55));
    CHECK(feed.consume(out, 0, &reused, &age) == apex::CaptureFeed::Consume::Frame);
    CHECK_FALSE(reused);
    CHECK(out.pixels[0] == 0x55);

    // 停止后返回 Stopped（且不返回复用帧）。
    feed.stop();
    CHECK(feed.consume(out, 0, &reused, &age) == apex::CaptureFeed::Consume::Stopped);
}

TEST_CASE("capture_feed: GPU 无新帧复用 InUse 槽位，抓屏线程不覆盖复用帧") {
    apex::CaptureFeed feed;
    apex::GpuFrame out;
    bool reused = false;
    double age = -1.0;

    // 冷启动：无帧可复用，超时。
    CHECK(feed.consume_gpu(out, 5, &reused, &age) == apex::CaptureFeed::Consume::Timeout);

    // 第一帧：正常消费并持有槽位。
    const int sa = feed.inject_gpu_frame(make_gpu(11));
    REQUIRE(sa == 0);
    CHECK(feed.consume_gpu(out, 0, &reused, &age) == apex::CaptureFeed::Consume::Frame);
    CHECK_FALSE(reused);
    CHECK(out.slot == sa);
    CHECK(out.generation == 0u);
    CHECK(out.width == 416);
    CHECK(out.origin_x == 11);

    // 无新帧：立即复用同一槽位（仍为 InUse），不阻塞 timeout。
    const Clock::time_point t0 = Clock::now();
    CHECK(feed.consume_gpu(out, 100, &reused, &age) == apex::CaptureFeed::Consume::Frame);
    const double waited = ms_since(t0);
    CHECK(reused);
    CHECK(age >= 0.0);
    CHECK(waited < 80.0);
    CHECK(out.slot == sa);
    CHECK(out.origin_x == 11);
    {
        const apex::CaptureFeedState st = feed.state();
        CHECK(st.produced == 1u);
        CHECK(st.dropped == 0u);
        CHECK(st.reused == 1u);
        CHECK(st.sum_reuse_age_ms >= 0.0);
    }

    // 复用期间抓屏线程发布新帧：不得写 held 槽位（sa），只能写其他槽。
    const int sb = feed.inject_gpu_frame(make_gpu(77));
    CHECK(sb >= 0);
    CHECK(sb != sa);
    CHECK(feed.state().produced == 2u);
    CHECK(feed.state().dropped == 0u);  // 旧 latest 已被消费 → 不是覆盖丢弃

    // 下一轮正常取新帧（reused=false），旧复用槽位 sa 自动归还并可供生产复用。
    CHECK(feed.consume_gpu(out, 0, &reused, &age) == apex::CaptureFeed::Consume::Frame);
    CHECK_FALSE(reused);
    CHECK(out.slot == sb);
    CHECK(out.origin_x == 77);
    // 新帧同样可复用。
    CHECK(feed.consume_gpu(out, 100, &reused, &age) == apex::CaptureFeed::Consume::Frame);
    CHECK(reused);
    CHECK(out.slot == sb);
    CHECK(feed.state().reused == 2u);

    // 连续发布但消费者不取：额外两帧应写到 Free/陈旧 Ready 槽，绝不覆盖当前 held 槽 sb。
    const int sc = feed.inject_gpu_frame(make_gpu(55));  // 应复用刚归还的 sa
    CHECK(sc == sa);
    const int sd = feed.inject_gpu_frame(make_gpu(66));  // 另一 Free 槽；旧的 C 被覆盖计 dropped
    CHECK(sd >= 0);
    CHECK(sd != sb);
    const int se = feed.inject_gpu_frame(make_gpu(88));  // 仅剩陈旧 Ready 槽；最新 D 被覆盖计 dropped
    CHECK(se >= 0);
    CHECK(se != sb);
    {
        const apex::CaptureFeedState st = feed.state();
        CHECK(st.produced == 5u);
        CHECK(st.dropped == 2u);  // C 与 D 依次被新帧覆盖（最新未消费帧）
        CHECK(st.reused == 2u);   // 复用统计与 produced/dropped 独立
    }
    // 取到最新 E（se）；被复用多轮的 sb 始终保持内容（在 sd/se 的发布中未被选中），此处消费后归还。
    CHECK(feed.consume_gpu(out, 0, &reused, &age) == apex::CaptureFeed::Consume::Frame);
    CHECK_FALSE(reused);
    CHECK(out.slot == se);
    CHECK(out.origin_x == 88);

    // 已归还的旧 held 槽 sb 现在可作为 Free 槽被生产使用；说明复用帧只在持有期间受保护。
    const int sf = feed.inject_gpu_frame(make_gpu(99));
    CHECK(sf == sb);
    CHECK(feed.state().dropped == 2u);

    // 显式 release_gpu 当前复用槽位：清除复用；无新帧时不再返回旧帧。
    CHECK(feed.consume_gpu(out, 0, &reused, &age) == apex::CaptureFeed::Consume::Frame);
    CHECK_FALSE(reused);
    CHECK(out.slot == sb);
    REQUIRE(out.slot >= 0);
    feed.release_gpu(out.slot, out.generation);
    CHECK(feed.consume_gpu(out, 5, &reused, &age) == apex::CaptureFeed::Consume::Timeout);

    // 停止后返回 Stopped。
    feed.stop();
    CHECK(feed.consume_gpu(out, 0, &reused, &age) == apex::CaptureFeed::Consume::Stopped);
}

TEST_CASE("capture_feed: 切到 CPU/关闭 GPU 输出会清除 GPU 复用槽位") {
    apex::CaptureFeed feed;
    apex::GpuFrame out;
    bool reused = false;
    double age = -1.0;

    const int s0 = feed.inject_gpu_frame(make_gpu(5));
    REQUIRE(s0 == 0);
    CHECK(feed.consume_gpu(out, 0, &reused, &age) == apex::CaptureFeed::Consume::Frame);
    CHECK(feed.consume_gpu(out, 100, &reused, &age) == apex::CaptureFeed::Consume::Frame);
    CHECK(reused);

    // 切到 CPU 输出：GPU 复用槽位应归还，邮箱清空；随后即使切回 GPU 也不会返回那个旧帧。
    feed.enable_gpu_output(true);
    feed.enable_gpu_output(false);
    feed.enable_gpu_output(true);
    CHECK(feed.consume_gpu(out, 5, &reused, &age) == apex::CaptureFeed::Consume::Timeout);

    // 重新注入一帧后可正常消费并复用。
    const int s1 = feed.inject_gpu_frame(make_gpu(6));
    CHECK(s1 == s0);
    CHECK(feed.consume_gpu(out, 0, &reused, &age) == apex::CaptureFeed::Consume::Frame);
    CHECK_FALSE(reused);
    CHECK(feed.consume_gpu(out, 100, &reused, &age) == apex::CaptureFeed::Consume::Frame);
    CHECK(reused);
}
