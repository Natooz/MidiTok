#pragma once
#include <algorithm>
#include <miditok/miditok.h>
#include <stdexcept>
namespace miditok::detail {
using Meter = symusic::TimeSignature<symusic::Tick>;
using Tempo = symusic::Tempo<symusic::Tick>;
/// Supply the initial meter and tempo when decoding a stream without them.
inline void add_default_metadata(Score& score, double default_tempo) {
    if (score.time_signatures.empty() || score.time_signatures.front().time != 0)
        score.time_signatures.emplace(score.time_signatures.begin(), 0, 4, 4);
    if (score.tempos.empty() || score.tempos.front().time != 0)
        score.tempos.insert(score.tempos.begin(), Tempo::from_qpm(0, default_tempo));
}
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
// PerTok 3.x scales its bar counter by denominator / 4, while shifts stay in TPQ ticks.
inline std::int64_t pertok_bar_ticks(int numerator, int denominator, int tpq) {
    auto length = std::int64_t(numerator) * denominator * tpq / 4;
    if (!length)
        throw std::invalid_argument("PerTok resolution too low for the time signature");
    return length;
}
inline const Meter& meter_at(const Score& score, int time) {
    auto& changes = score.time_signatures;
    if (changes.size() == 1 && time >= changes.front().time)
        return changes.front();
    auto it = std::upper_bound(changes.begin(), changes.end(), time,
                               [](int t, const auto& ts) { return t < ts.time; });
    static const Meter common(0, 4, 4);
    return it == changes.begin() ? common : it[-1];
}
inline int beat(const Score& score, int time) {
    return compute_ticks_per_beat(meter_at(score, time).denominator, score.tpq());
}
// Ties go to the upper bin. Scale the bins before comparing distances.
inline TokenId nearest(const std::vector<int>& bins, int value, int scale = 1) {
    if (bins.empty() || scale <= 0)
        throw std::invalid_argument(
            "Expected nonempty quantization bins and a positive tick scale");
    // Duration bins usually begin with consecutive ticks 1, 2, ... .
    if (scale == 1 && value > 0 && std::size_t(value) <= bins.size() && bins[value - 1] == value)
        return value - 1;
    auto it = std::lower_bound(bins.begin(), bins.end(), value,
                               [scale](int bin, int x) { return bin * scale < x; });
    if (it == bins.end() || (it != bins.begin() && value - it[-1] * scale < *it * scale - value))
        --it;
    return static_cast<TokenId>(it - bins.begin());
}
// Greedily decompose long rests and shifts into available vocabulary entries.
inline void append_time(Events& output, int& cursor, int until, int step,
                        const std::vector<int>& bins, TokenId first) {
    if (step <= 0)
        throw std::invalid_argument("Invalid time grid");
    while (until - cursor >= bins.front() * step) {
        auto it = std::upper_bound(bins.begin(), bins.end(), (until - cursor) / step) - 1;
        output.push_back({first + TokenId(it - bins.begin()), cursor, 0, until});
        cursor += *it * step;
    }
}
inline void sort_time(auto& events) {
    auto earlier = [](const auto& a, const auto& b) { return a.time < b.time; };
    if (!std::is_sorted(events.begin(), events.end(), earlier))
        std::stable_sort(events.begin(), events.end(), earlier);
}
} // namespace miditok::detail
