#include "SourceFrame.h"

#include <array>
#include <cstdint>
#include <mutex>

namespace source_frame {
namespace {

struct Entry
{
    cv::Mat frame;          // holds the buffer, so its address cannot be reused
    std::uint64_t fingerprint = 0;
    Source source;
};

// A sparse FNV-1a over a 32x32 grid of samples: enough to tell one offline
// image from another at the same size, cheap enough to run per plugin call.
std::uint64_t fingerprintOf(const cv::Mat &m)
{
    std::uint64_t h = 1469598103934665603ULL;
    const auto mix = [&h](std::uint64_t v) { h ^= v; h *= 1099511628211ULL; };
    mix(static_cast<std::uint64_t>(m.cols));
    mix(static_cast<std::uint64_t>(m.rows));
    mix(static_cast<std::uint64_t>(m.type()));
    if (m.empty() || m.depth() != CV_8U) return h;
    const int stepY = std::max(1, m.rows / 32);
    const int stepX = std::max(1, m.cols / 32);
    const int channels = m.channels();
    for (int y = 0; y < m.rows; y += stepY) {
        const uchar *row = m.ptr<uchar>(y);
        for (int x = 0; x < m.cols; x += stepX)
            for (int c = 0; c < channels; ++c)
                mix(row[x * channels + c]);
    }
    return h;
}

std::mutex g_mutex;
std::array<Entry, 3> g_entries;
std::size_t g_next = 0;

} // namespace

void remember(const cv::Mat &frame, const cv::Mat &full, const cv::Rect &placed)
{
    if (frame.empty() || full.empty() || placed.width <= 0 || placed.height <= 0)
        return;
    Entry entry;
    entry.frame = frame;
    entry.fingerprint = fingerprintOf(frame);
    entry.source.full = full;
    entry.source.scaleX = static_cast<double>(placed.width) / full.cols;
    entry.source.scaleY = static_cast<double>(placed.height) / full.rows;
    entry.source.offset = cv::Point2d(placed.x, placed.y);

    std::lock_guard<std::mutex> lock(g_mutex);
    g_entries[g_next] = std::move(entry);
    g_next = (g_next + 1) % g_entries.size();
}

std::optional<Source> lookup(const cv::Mat &frame)
{
    if (frame.empty()) return std::nullopt;
    std::lock_guard<std::mutex> lock(g_mutex);
    for (const Entry &e : g_entries)            // same buffer: the common case
        if (!e.frame.empty() && e.frame.data == frame.data && e.frame.size() == frame.size())
            return e.source;
    const std::uint64_t fp = fingerprintOf(frame);
    for (const Entry &e : g_entries)            // a copy of it
        if (!e.frame.empty() && e.frame.size() == frame.size()
            && e.frame.type() == frame.type() && e.fingerprint == fp)
            return e.source;
    return std::nullopt;
}

} // namespace source_frame
