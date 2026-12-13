#include <deque>
#include <tuple>
#include <miditok/miditok.h>

namespace miditok {
Graph Structured::create_token_types_graph() const {
    Graph graph;
    const auto& c = settings;
    const std::set<std::string> pitches{"Pitch", "PitchDrum"};
    graph["TimeShift"] = c.use_programs ? std::set<std::string>{"Program"} : pitches;
    if (c.use_programs)
        graph["Program"] = pitches;
    if (c.use_velocities)
        graph["Pitch"] = {"Velocity"};
    auto& next = graph[c.use_velocities ? "Velocity" : "Pitch"];
    if (!c.use_note_duration_programs.empty()) {
        next.insert("Duration");
        graph["Duration"] = {"TimeShift"};
    }
    if (c.use_note_duration_programs.size() < 129)
        next.insert("TimeShift");
    graph["PitchDrum"] = graph["Pitch"];
    return graph;
}
Graph MusicTokenizer::create_token_types_graph() const {
    Graph result;
    std::set<std::string> types;
    for (const auto& label : labels)
        types.insert(label.substr(0, label.find('_')));
    const auto& c = settings;
    const bool programs = c.use_programs && !c.program_changes;
    const bool duration = !note_on_off && !c.use_note_duration_programs.empty();
    const bool optional = duration && c.use_note_duration_programs.size() < 129;
    const std::set<std::string> pitches{note_on_off ? "NoteOn" : "Pitch",
                                        note_on_off ? "DrumOn" : "PitchDrum", "PitchIntervalChord",
                                        "PitchIntervalTime"};
    auto notes = programs ? std::set<std::string>{"Program"} : pitches;
    if (c.program_changes)
        notes.insert("Program");
    auto following = notes;
    following.insert(
        {"Position", "Bar", "Rest", "Pedal", "PedalOff", "PitchBend", "ControlChange", "Chord"});
    const bool relative = types.contains("TimeShift");
    if (note_on_off)
        following.insert({"NoteOff", "DrumOff"});
    if (relative)
        following.insert({"TimeShift", "Tempo", "TimeSig", "KeySig"});
    for (const auto& type : types) {
        auto& next = result[type];
        if (type == "Bar") {
            if (c.use_time_signatures)
                next = {"TimeSig"};
            else
                next = {"Bar", "Position"};
            if (vocab().contains("Bar_End"))
                next.insert("Bar");
        } else if (type == "Position") {
            next = notes;
            next.insert({"Tempo", "KeySig", "Pedal", "PedalOff", "Chord"});
            if (!programs)
                next.insert({"PitchBend", "ControlChange"});
        } else if (pitches.contains(type) || type == "Velocity") {
            if (type != "Velocity" && c.use_velocities)
                next = {"Velocity"};
            else {
                if (!duration || optional)
                    next = following;
                if (duration)
                    next.insert("Duration");
            }
        } else if (type == "Program") {
            next = pitches;
            if (note_on_off)
                next.insert({"NoteOff", "DrumOff"});
            next.insert({"PitchBend", "ControlChange", "Chord", "KeySig"});
            if (!combine_tracks() && c.program_changes)
                next.insert({"Bar", "Rest"});
            if (relative && c.program_changes)
                next.insert(following.begin(), following.end());
        } else if (type == "Pedal" && c.sustain_pedal_duration)
            next = {"Duration"};
        else if (type == "Rest" && !relative)
            next = {"Rest", "Position", "Bar", "TimeSig"};
        else if (type == "Chord")
            next = notes;
        else {
            next = following;
            if (type == "Tempo" || type == "TimeSig" || type == "KeySig")
                next.insert("KeySig");
        }
        for (const auto& other : types) {
            if (other.starts_with("AC") || type.starts_with("AC"))
                next.insert(other);
        }
        std::erase_if(next, [&](auto& value) { return !types.contains(value); });
    }
    add_special_transitions(result);
    return result;
}

void MusicTokenizer::add_special_transitions(Graph& result) const {
    for (const auto& special : settings.special_tokens) {
        auto name = special.substr(0, special.find('_'));
        for (const auto& [type, ids] : type_ids)
            result[name].insert(type);
        for (auto& [type, next] : result)
            next.insert(name);
    }
    if (result.contains("EOS"))
        result["EOS"].clear();
    for (auto& [type, next] : result)
        next.erase("BOS");
}

double MusicTokenizer::tokens_errors(const TokSequence& input) const {
    if (!input.are_ids_encoded && !input.ids.empty())
        return double(count_errors(input.ids)) / input.ids.size();
    auto stream = input;
    complete_sequence(stream);
    if (stream.ids.empty())
        return 0;
    return double(count_errors(stream.ids)) /
           (input.ids.empty() ? stream.ids.size() : input.ids.size());
}

std::size_t MusicTokenizer::count_errors(std::span<const TokenId> ids) const {
    std::size_t errors = 0;
    int position = -1, program = 0;
    std::string previous;
    std::set<std::tuple<int, int, int>> pitches;
    std::map<int, int> onset, last;
    std::map<std::pair<int, int>, std::deque<std::int64_t>> active;
    std::int64_t time = 0;
    int step = division / positions_per_beat;
    int maximum = max_note_ticks(division);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto id = ids[i];
        const auto& label = labels.at(id);
        auto type = label.substr(0, label.find('_'));
        auto [kind, value, extra] = tokens[id];
        bool invalid =
            !previous.empty() && (!graph.contains(previous) || !graph.at(previous).contains(type));
        if (kind == Kind::TimeShift || kind == Kind::Bar || kind == Kind::Rest ||
            kind == Kind::Position) {
            if (kind == Kind::Position && value <= position)
                invalid = true;
            position = kind == Kind::Position ? value : -1;
            pitches.clear();
            if (note_on_off)
                time += std::int64_t(value) * step;
        } else if (kind == Kind::Meter && note_on_off) {
            step = division * 4 / extra / positions_per_beat;
            maximum = max_note_ticks(division * 4 / extra);
        } else if (kind == Kind::NoteOff || kind == Kind::DrumOff) {
            auto& starts = active[{program, value}];
            if (starts.empty())
                invalid = true;
            else {
                invalid |= time - starts.front() > maximum;
                starts.pop_front();
            }
        } else if (kind == Kind::Program)
            program = value;
        else if (kind == Kind::Pitch || kind == Kind::Drum || kind == Kind::Interval ||
                 kind == Kind::ChordInterval) {
            if (kind == Kind::Interval)
                value += onset[program];
            if (kind == Kind::ChordInterval)
                value += last[program];
            else
                onset[program] = value;
            last[program] = value;
            if (note_on_off && has_duration[program + 1])
                active[{program, value}].push_back(time);
            if (settings.remove_duplicated_notes) {
                // PerTok can play the same pitch twice within a single grid step.
                int offset = 0;
                if (i + 1 < ids.size() && tokens.at(ids[i + 1]).kind == Kind::MicroTiming)
                    offset = tokens[ids[i + 1]].value;
                if (!pitches.emplace(program, value, offset).second)
                    invalid = true;
            }
        }
        errors += invalid;
        previous = type;
    }
    for (const auto& [key, starts] : active)
        errors += starts.size();
    return errors;
}
} // namespace miditok
