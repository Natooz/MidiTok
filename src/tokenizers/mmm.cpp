#include "timing.h"

namespace miditok {
MMM::Base MMM::parse_base(const std::string& name) {
    if (name == "REMI")
        return Base::REMI;
    if (name == "TSD")
        return Base::TSD;
    if (name == "MIDILike")
        return Base::MIDILike;
    throw std::invalid_argument("MMM base_tokenizer must be REMI, TSD or MIDILike");
}

MMM::MMM(TokenizerConfig config, Options options)
    : MMM([&]() -> std::unique_ptr<MusicTokenizer> {
          // The base builds per-track vocabularies and keeps attribute controls enabled.
          config.use_programs = config.program_changes = true;
          config.one_token_stream_for_programs = config.use_control_changes = false;
          config.special_tokens.insert(config.special_tokens.end(), {"Track_Start", "Track_End"});
          switch (options.base_tokenizer) {
          case Base::REMI:
              return std::make_unique<REMI>(std::move(config), options.remi);
          case Base::TSD:
              return std::make_unique<TSD>(std::move(config));
          case Base::MIDILike:
              return std::make_unique<MIDILike>(std::move(config), options.midi_like);
          }
          throw std::invalid_argument("Unsupported MMM base tokenizer");
      }()) {}

// Copy the initialized numeric tables so inherited event extraction and subclass hooks
// use exactly the same IDs as the base. Only MMM owns the learned model.
MMM::MMM(std::unique_ptr<MusicTokenizer> tokenizer)
    : MusicTokenizer(*tokenizer), base(std::move(tokenizer)), start_id(token_to_id("Track_Start")),
      end_id(token_to_id("Track_End")) {}

TokenId MMM::add(std::string label, Kind kind, int value, int extra) {
    base->add(label, kind, value, extra);
    return MusicTokenizer::add(std::move(label), kind, value, extra);
}

void MMM::sort_events(Events& events) const {
    base->sort_events(events);
}

Events MMM::add_time_events(const Events& events, int tpq) const {
    auto timed = events.size() < 2 ? events : base->add_time_events(events, tpq);
    timed.insert(timed.begin(), TokenEvent{start_id, 0});
    timed.push_back({end_id, detail::tick(std::int64_t(timed.back().time) + 1)});
    return timed;
}

std::vector<TokSequence> MMM::encode_tracks(const Score& score, bool apply, bool prepared,
                                            const ControlIndexes& controls, bool ids_only) const {
    return encode_score(score, ids_only, apply, prepared, controls, false);
}

// A new start also terminates an unfinished track in model-generated sequences.
std::vector<std::pair<std::size_t, std::size_t>> MMM::track_ranges(std::span<const TokenId> ids,
                                                                   bool keep) const {
    std::vector<std::pair<std::size_t, std::size_t>> ranges;
    for (std::size_t i = 0; i < ids.size();) {
        if (ids[i++] != start_id)
            continue;
        const auto first = keep ? i - 1 : i;
        while (i < ids.size() && ids[i] != start_id && ids[i] != end_id)
            ++i;
        ranges.emplace_back(first, i + (keep && i < ids.size() && ids[i] == end_id));
    }
    if (ranges.empty())
        ranges.emplace_back(0, ids.size());
    return ranges;
}

std::vector<TokSequence> MMM::split_tokseq_per_track(const TokSequence& input, bool keep) const {
    if (input.are_ids_encoded ||
        (input.ids.empty() && (!input.tokens.empty() || !input.events.empty()))) {
        auto expanded = input;
        complete_sequence(expanded);
        return split_tokseq_per_track(expanded, keep);
    }
    std::vector<TokSequence> result;
    for (auto [first, last] : track_ranges(input.ids, keep)) {
        auto& track = result.emplace_back();
        track.ids.assign(input.ids.begin() + first, input.ids.begin() + last);
        if (input.tokens.size() == input.ids.size())
            track.tokens.assign(input.tokens.begin() + first, input.tokens.begin() + last);
        if (input.events.size() == input.ids.size())
            track.events.assign(input.events.begin() + first, input.events.begin() + last);
        track.ticks_bars = input.ticks_bars;
        track.ticks_beats = input.ticks_beats;
    }
    return result;
}

Score MMM::tokens_to_score(const std::vector<TokSequence>& streams, const Programs&) const {
    // Decode all tracks together so only the first copy of global events survives.
    std::vector<TokSequence> tracks;
    for (const auto& stream : streams)
        for (auto [first, last] : track_ranges(stream.ids, false))
            tracks.emplace_back().ids.assign(stream.ids.begin() + first, stream.ids.begin() + last);
    return base->decode(tracks);
}

std::size_t MMM::count_errors(std::span<const TokenId> ids) const {
    std::size_t errors = 0;
    for (auto [first, last] : track_ranges(ids, false))
        errors += base->count_errors(ids.subspan(first, last - first));
    return errors;
}
} // namespace miditok
