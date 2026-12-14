#include "timing.h"

namespace miditok {
using namespace detail;

std::size_t TokSequence::size() const {
    if (width) {
        if (ids.size() % width)
            throw std::invalid_argument("Incomplete token row");
        return ids.size() / width;
    }
    if (row_offsets.empty() || row_offsets.front() != 0 || row_offsets.back() != ids.size())
        throw std::invalid_argument("Invalid row offsets");
    return row_offsets.size() - 1;
}

std::span<const TokenId> TokSequence::row(std::size_t step) const {
    if (step >= size())
        throw std::out_of_range("Token row outside sequence");
    const auto start = width ? step * width : row_offsets[step];
    const auto end = width ? start + width : row_offsets[step + 1];
    if (end <= start || end > ids.size())
        throw std::invalid_argument("Invalid token row");
    return std::span(ids).subspan(start, end - start);
}

CompoundTokenizer::CompoundTokenizer(TokenizerConfig config, Format layout, int limit)
    : MusicTokenizer([&] {
          config.use_sustain_pedals = config.use_pitch_bends = config.use_control_changes = false;
          config.program_changes = config.use_key_signatures = false;
          config.ac_polyphony_track = config.ac_polyphony_bar = config.ac_pitch_class_bar = false;
          config.ac_note_density_track = config.ac_note_density_bar = config.ac_note_duration_bar =
              false;
          config.ac_note_duration_track = config.ac_repetition_track = false;
          config.use_pitch_intervals = layout == Format::MuMIDI;
          if (layout != Format::CPWord)
              config.use_rests = false;
          if (layout == Format::Octuple) {
              config.use_chords = false;
              config.delete_equal_successive_tempo_changes = true;
          }
          if (layout == Format::MuMIDI) {
              config.use_time_signatures = false;
              config.use_programs = config.one_token_stream_for_programs = true;
              config.use_pitchdrum_tokens = true;
          }
          if (!config.use_note_duration_programs.empty())
              for (int p : config.programs)
                  if (std::find(config.use_note_duration_programs.begin(),
                                config.use_note_duration_programs.end(),
                                p) == config.use_note_duration_programs.end()) {
                      config.use_note_duration_programs = config.programs;
                      break;
                  }
          return std::move(config);
      }()),
      format(layout), max_bars(limit) {
    if (layout != Format::CPWord && limit <= 0)
        throw std::invalid_argument("max_bar_embedding must be positive");
    variable_width = layout == Format::MuMIDI;
    initialize_vocabulary();
}

void CompoundTokenizer::create_base_vocabulary() {
    // Keep global event IDs for extraction. Field-local IDs follow the 3.x order.
    add_note_tokens();
    add_additional_tokens();
    const bool cp = format == Format::CPWord;
    const int positions =
        std::max_element(signatures.begin(), signatures.end())->first * positions_per_beat;
    position = labels.size();
    for (int i = 0; i < positions; ++i)
        add("Position_" + std::to_string(i), Kind::Position, i);
    bar = labels.size();
    if (format == Format::Octuple) {
        for (int i = 0; i < max_bars; ++i)
            add("Bar_" + std::to_string(i), Kind::Bar, i);
    } else
        add("Bar_None", Kind::Bar);
    if (cp) {
        ignore = add("Ignore_None", Kind::Other);
        family = add("Family_Metric", Kind::Family);
        add("Family_Note", Kind::Family);
    } else if (variable_width) {
        bar_encoding = labels.size();
        for (int i = 0; i < max_bars; ++i)
            add("BarPosEnc_" + std::to_string(i), Kind::Bar, i);
        position_encoding = add("PositionPosEnc_None", Kind::Position, -1);
        for (int i = 0; i < positions; ++i)
            add("PositionPosEnc_" + std::to_string(i), Kind::Position, i);
    }

    auto field = [&](std::initializer_list<const char*> types) {
        const auto index = fields.size();
        fields.emplace_back();
        for (auto& special : settings.special_tokens)
            add_to_vocab(special, index);
        if (cp && index)
            add_to_vocab("Ignore_None", index);
        for (auto type : types) {
            field_indices[type] = int(index);
            for (auto id : type_ids.at(type))
                add_to_vocab(labels[id], index);
        }
        return index;
    };
    if (cp) {
        field({"Family"});
        field({"Bar", "Position"});
    }
    if (variable_width) {
        if (settings.use_chords)
            field({"Pitch", "PitchDrum", "Bar", "Position", "Program", "Chord"});
        else
            field({"Pitch", "PitchDrum", "Bar", "Position", "Program"});
        field({"BarPosEnc"});
        field({"PositionPosEnc"});
        if (settings.use_tempos)
            tempo_col = field({"Tempo"});
    } else {
        if (settings.use_pitchdrum_tokens)
            field({"Pitch", "PitchDrum"});
        else
            field({"Pitch"});
        field_indices.erase("PitchDrum");
        if (!cp) {
            field({"Position"});
            field({"Bar"});
        }
    }
    if (settings.use_velocities)
        velocity_col = field({"Velocity"});
    if (!settings.use_note_duration_programs.empty())
        duration_col = field({"Duration"});
    if (!variable_width) {
        if (settings.use_programs)
            program_col = field({"Program"});
        if (settings.use_chords)
            chord_col = field({"Chord"});
        if (settings.use_rests)
            rest_col = field({"Rest"});
        if (settings.use_tempos)
            tempo_col = field({"Tempo"});
        if (settings.use_time_signatures)
            meter_col = field({"TimeSig"});
    }
}

void MuMIDI::sort_events(Events& events) const {
    // A tempo change applies before all instruments at the same tick.
    std::stable_sort(events.begin(), events.end(), [&](const auto& a, const auto& b) {
        if (a.time != b.time)
            return a.time < b.time;
        auto program = [&](const auto& e) {
            return tokens[e.id].kind == Kind::Tempo ? -2 : e.program;
        };
        return program(a) < program(b);
    });
}

void MusicTokenizer::pack_rows(TokSequence& stream, const Events& events, bool ids_only) const {
    stream.width = row_width();
    stream.ids.reserve(events.size());
    if (variable_width)
        stream.row_offsets.push_back(0);
    if (!ids_only) {
        stream.tokens.reserve(events.size());
        if (!variable_width)
            stream.events.reserve(events.size());
    }
    for (std::size_t i = 0; i < events.size();) {
        const auto kind = tokens.at(events[i].id).kind;
        const auto count = compound_width(kind);
        const auto metric =
            !ids_only && kind == Kind::Family ? tokens.at(events.at(i + 1).id).kind : Kind::Other;
        for (std::size_t col = 0; col < count; ++col) {
            const auto& event = events.at(i++);
            auto id = fields[col].local_ids.at(event.id);
            if (id == UINT32_MAX)
                throw std::invalid_argument("Event outside field vocabulary");
            stream.ids.push_back(id);
            if (ids_only)
                continue;
            stream.tokens.push_back(labels[event.id]);
            if (variable_width)
                continue;
            auto& debug = stream.events.emplace_back(to_event(event));
            if (kind == Kind::Family) {
                // CPWord shares the metric description across all fields in a row.
                if (metric == Kind::Bar)
                    debug.desc = "Bar";
                else if (metric == Kind::Position)
                    debug.desc = "Position";
                else if (tokens[event.id].kind != Kind::Rest)
                    debug.desc = "";
            } else {
                if (tokens[event.id].kind == Kind::Bar)
                    debug.value = tokens[event.id].value;
                debug.desc = 0;
            }
        }
        if (variable_width)
            stream.row_offsets.push_back(i);
    }
}

Events CompoundTokenizer::add_time_events(const Events& input, int tpq) const {
    Events result;
    const auto& c = settings;
    const bool cp = format == Format::CPWord;
    const int note_fields = int(c.use_velocities) + int(!c.use_note_duration_programs.empty());
    // Each note expands to a full row. CPWord and MuMIDI also insert metric rows.
    const auto notes = input.size() / (1 + note_fields + int(c.use_programs));
    result.reserve(notes * fields.size() * (format == Format::Octuple ? 1 : 2));
    int step = tpq / positions_per_beat;
    if (step <= 0)
        throw std::invalid_argument("Invalid preprocessed resolution");
    int previous = -1, last_end = 0, last_program = -2, emitted_bar = -1;
    int meter_start = 0, meter_bar = 0, beats = 4;
    TokenId current_meter = 0, current_tempo = tempo;
    if (c.use_tempos)
        current_tempo += std::find(tempos.begin(), tempos.end(), default_tempo) - tempos.begin();
    if (c.use_time_signatures && meter_ids.contains({4, 4}))
        current_meter = meter_ids.at({4, 4});

    // All CPWord rows start with a family and placeholders for unused fields.
    auto cp_row = [&](int time, bool note = false) {
        auto start = result.size();
        result.resize(start + fields.size(), {ignore, time});
        result[start].id = family + note;
        return std::span(result).subspan(start);
    };
    for (std::size_t i = 0; i < input.size(); ++i) {
        const auto& event = input[i];
        const auto [kind, value, extra] = tokens.at(event.id);
        const int time = event.time;
        if (kind == Kind::Tempo)
            current_tempo = event.id;
        const bool note = kind == Kind::Pitch || kind == Kind::Drum;
        if (!note && kind != Kind::Chord && kind != Kind::Meter && !(cp && kind == Kind::Tempo))
            continue;

        const auto length = std::int64_t(beats) * positions_per_beat * step;
        const int bar_index = meter_bar + (time - meter_start) / length;
        const int pos = (time - meter_start) % length / step;
        if (max_bars && bar_index >= max_bars)
            break;

        if (cp && time != previous) {
            if (!rests.empty() && time - last_end >= rests.front() * step) {
                Events gaps;
                int cursor = last_end;
                append_time(gaps, cursor, time, step, rests, rest);
                for (auto gap : gaps)
                    cp_row(gap.time)[rest_col] = gap;
                emitted_bar =
                    std::max(emitted_bar, int(meter_bar + (cursor - meter_start) / length));
            }
            while (emitted_bar < bar_index) {
                ++emitted_bar;
                auto row = cp_row(tick(meter_start + (emitted_bar - meter_bar) * length));
                row[1].id = bar;
                if (c.use_time_signatures)
                    row[meter_col].id =
                        kind == Kind::Meter && emitted_bar == bar_index ? event.id : current_meter;
            }
            if (kind != Kind::Meter) {
                auto row = cp_row(time);
                row[1].id = position + pos;
                if (kind == Kind::Chord)
                    row[chord_col].id = event.id;
                if (c.use_tempos)
                    row[tempo_col].id = current_tempo;
                previous = time;
            }
        }
        if (kind == Kind::Meter) {
            meter_start = time;
            meter_bar = bar_index;
            current_meter = event.id;
            beats = value;
            step = tpq * 4 / extra / positions_per_beat;
            previous = -1;
        }
        last_end = std::max(last_end, note ? event.end : time);
        if (!note && !(variable_width && kind == Kind::Chord))
            continue;
        if (note && i + note_fields >= input.size())
            throw std::invalid_argument("Incomplete note fields");

        if (cp) {
            auto row = cp_row(time, true);
            row[2].id = event.id;
            for (int k = 1; k <= note_fields; ++k)
                row[2 + k].id = input[i + k].id;
            if (c.use_programs)
                row[program_col].id = program_ids.at(event.program + 1);
        } else if (variable_width) {
            // MuMIDI carries both positional embeddings on every row.
            auto emit = [&](TokenId id, int index, int offset) {
                result.push_back({id, time});
                result.push_back({bar_encoding + index, time});
                result.push_back({position_encoding + 1 + offset, time});
                if (c.use_tempos)
                    result.push_back({current_tempo, time});
            };
            if (time != previous) {
                while (emitted_bar < bar_index)
                    emit(bar, ++emitted_bar, -1);
                emit(position + pos, bar_index, pos);
                previous = time;
                last_program = -2;
            }
            if (last_program != event.program) {
                last_program = event.program;
                emit(program_ids.at(last_program + 1), bar_index, pos);
            }
            emit(event.id, bar_index, pos);
            if (note)
                for (int k = 1; k <= note_fields; ++k)
                    result.push_back(input[i + k]);
        } else {
            result.push_back({event.id, time});
            result.push_back({position + pos, time});
            result.push_back({bar + bar_index, time});
            for (int k = 1; k <= note_fields; ++k)
                result.push_back({input[i + k].id, time});
            if (c.use_programs)
                result.push_back({program_ids.at(event.program + 1), -1});
            if (c.use_tempos)
                result.push_back({current_tempo, -1});
            if (c.use_time_signatures)
                result.push_back({current_meter, -1});
        }
    }
    return result;
}
} // namespace miditok
