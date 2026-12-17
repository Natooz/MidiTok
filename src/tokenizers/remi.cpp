#include "timing.h"

namespace miditok {
using namespace detail;
REMI::REMI(TokenizerConfig config) : REMI(std::move(config), {}) {}
REMI::REMI(TokenizerConfig config, Options options)
    : REMI(std::move(config), options, DeferInitialization{}) {
    initialize_vocabulary();
}
REMI::REMI(TokenizerConfig config, Options options, DeferInitialization)
    : MusicTokenizer(std::move(config)), bar_options(options) {}
void REMI::create_base_vocabulary() {
    bar = labels.size();
    if (bar_options.max_bar_embedding) {
        if (*bar_options.max_bar_embedding <= 0)
            throw std::invalid_argument("max_bar_embedding must be positive");
        for (int i = 0; i < *bar_options.max_bar_embedding; ++i)
            add("Bar_" + std::to_string(i), Kind::Bar, i);
    } else
        add("Bar_None", Kind::Bar);
    if (bar_options.use_bar_end_tokens)
        bar_end = add("Bar_End", Kind::BarEnd);
    add_note_tokens();
    position = labels.size();
    auto max_beats = std::max_element(signatures.begin(), signatures.end())->first;
    for (int i = 0; i < max_beats * positions_per_beat; ++i)
        add("Position_" + std::to_string(i), Kind::Position, i);
    add_additional_tokens();
}

Events REMI::add_time_events(const Events& input, int tpq) const {
    Events result;
    result.reserve(input.size() * 2);
    int numerator = 4, denominator = 4;
    TokenId meter = 0;
    int bar_index = -1, previous = -1, last_end = 0;
    std::int64_t start = 0;
    int step = tpq / positions_per_beat;
    if (step <= 0)
        throw std::invalid_argument("Expected a preprocessed score at tokenizer resolution");
    auto bar_length = [&]() { return std::int64_t(numerator) * positions_per_beat * step; };
    auto add_bars = [&](int until, bool meter_change) {
        while (bar_index < 0 || start + bar_length() <= until) {
            if (bar_index >= 0)
                start += bar_length();
            ++bar_index;
            if (bar_options.max_bar_embedding && bar_index >= *bar_options.max_bar_embedding)
                throw std::out_of_range("Score exceeds max_bar_embedding");
            if (bar_index && bar_options.use_bar_end_tokens)
                result.push_back({bar_end, tick(start - 1)});
            result.push_back(
                {bar + TokenId(bar_options.max_bar_embedding ? bar_index : 0), tick(start)});
            if (settings.use_time_signatures && !(meter_change && start + bar_length() > until)) {
                if (!meter)
                    meter = meter_ids.at({4, 4});
                result.push_back({meter, tick(start)});
            }
        }
    };
    for (auto e : input) {
        const auto token = tokens.at(e.id);
        if (token.kind == Kind::TrackAttribute) {
            result.push_back(e);
            continue;
        }
        if (e.time != previous) {
            // Rest tokens advance the bar clock without emitting intermediate bar markers.
            if (!rests.empty() && e.time - last_end >= rests.front() * step) {
                previous = std::max(last_end, previous);
                append_time(result, previous, e.time, step, rests, rest);
                const auto skipped = (previous - start) / bar_length();
                bar_index = std::max(0, bar_index) + int(skipped);
                start += skipped * bar_length();
            }
            add_bars(e.time, token.kind == Kind::Meter);
            if (token.kind != Kind::Meter && token.kind != Kind::BarAttribute)
                result.push_back({position + TokenId((e.time - start) / step), e.time});
            previous = e.time;
        }
        if (token.kind == Kind::Meter) {
            meter = e.id;
            numerator = token.value;
            denominator = token.extra;
            step = tpq * 4 / denominator / positions_per_beat;
            if (!step)
                throw std::invalid_argument("Invalid time signature for score resolution");
            --previous;
        } else if (token.kind == Kind::BarAttribute)
            previous = e.time - 1;
        result.push_back(e);
        if (token.kind == Kind::Pitch || token.kind == Kind::Drum || token.kind == Kind::Interval ||
            token.kind == Kind::ChordInterval)
            last_end = std::max(last_end, e.end);
        else if (token.kind != Kind::Velocity && token.kind != Kind::Duration &&
                 token.kind != Kind::BarAttribute)
            last_end = std::max(last_end, e.time);
    }
    if (bar_options.add_trailing_bars && last_end > previous && !input.empty())
        add_bars(last_end, false);
    return result;
}

} // namespace miditok
