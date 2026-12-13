#pragma once
#include <algorithm>
#include <miditok/miditok.h>
#include <stdexcept>
namespace miditok::detail {
using Meter = symusic::TimeSignature<symusic::Tick>;
using Tempo = symusic::Tempo<symusic::Tick>;
inline bool continuous_controller(int number) {
    static const std::set<int> numbers{1,  2,  4,  5,  7,  8,  10, 11, 64, 67, 71, 72,
                                       73, 74, 75, 76, 77, 78, 91, 92, 93, 94, 95};
    return numbers.contains(number);
}
inline bool absolute_controller(int number) {
    return continuous_controller(number) || (number >= 64 && number <= 69);
}
inline int tick(std::int64_t value) {
    if (value < 0 || value > INT32_MAX)
        throw std::overflow_error("Tick outside Symusic range");
    return static_cast<int>(value);
}
inline const Meter& meter_at(const Score& score, int time) {
    auto& changes = score.time_signatures;
    auto it = std::upper_bound(changes.begin(), changes.end(), time,
                               [](int t, const auto& ts) { return t < ts.time; });
    static const Meter common(0, 4, 4);
    return it == changes.begin() ? common : it[-1];
}
inline int beat(const Score& score, int time) {
    const auto denominator = meter_at(score, time).denominator;
    if (!denominator)
        throw std::invalid_argument("Invalid time signature");
    return score.tpq() * 4 / denominator;
}
// Ties go to the upper bin. Scale the bins before comparing distances.
inline TokenId nearest(const std::vector<int>& bins, int value, int scale = 1) {
    if (bins.empty() || scale <= 0)
        throw std::invalid_argument(
            "Expected nonempty quantization bins and a positive tick scale");
    auto it = std::lower_bound(bins.begin(), bins.end(), value,
                               [scale](int bin, int x) { return bin * scale < x; });
    if (it == bins.end() || (it != bins.begin() && value - it[-1] * scale < *it * scale - value))
        --it;
    return static_cast<TokenId>(it - bins.begin());
}
inline void sort_time(auto& events) {
    auto earlier = [](const auto& a, const auto& b) { return a.time < b.time; };
    if (!std::is_sorted(events.begin(), events.end(), earlier))
        std::stable_sort(events.begin(), events.end(), earlier);
}
} // namespace miditok::detail
