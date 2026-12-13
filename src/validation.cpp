#include <miditok/miditok.h>

namespace miditok {
Graph REMI::create_token_types_graph() const {
    Graph result;
    std::set<std::string> types;
    for (const auto& label : labels)
        types.insert(label.substr(0, label.find('_')));
    const auto& c = settings;
    const bool programs = c.use_programs && !c.program_changes;
    const bool duration = !c.use_note_duration_programs.empty();
    const bool optional = duration && c.use_note_duration_programs.size() < 129;
    const std::set<std::string> pitches{"Pitch", "PitchDrum", "PitchIntervalChord",
                                        "PitchIntervalTime"};
    auto notes = programs ? std::set<std::string>{"Program"} : pitches;
    if (c.program_changes)
        notes.insert("Program");
    auto following = notes;
    following.insert(
        {"Position", "Bar", "Rest", "Pedal", "PedalOff", "PitchBend", "ControlChange", "Chord"});
    for (const auto& type : types) {
        auto& next = result[type];
        if (type == "Bar") {
            if (c.use_time_signatures)
                next = {"TimeSig"};
            else
                next = {"Bar", "Position"};
            if (bar_options.use_bar_end_tokens)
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
            next.insert({"PitchBend", "ControlChange", "Chord", "KeySig"});
            if (!one_token_stream() && c.program_changes)
                next.insert({"Bar", "Rest"});
        } else if (type == "Pedal" && c.sustain_pedal_duration)
            next = {"Duration"};
        else if (type == "Rest")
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
    for (const auto& special : c.special_tokens) {
        auto name = special.substr(0, special.find('_'));
        result[name] = types;
        for (auto& [type, next] : result)
            next.insert(name);
    }
    if (types.contains("EOS"))
        result["EOS"].clear();
    for (auto& [type, next] : result)
        next.erase("BOS");
    return result;
}

double MusicTokenizer::tokens_errors(const TokSequence& input) const {
    auto stream = input;
    complete_sequence(stream);
    if (stream.ids.empty())
        return 0;
    std::size_t errors = 0;
    int position = -1, program = 0;
    std::string previous;
    std::set<std::pair<int, int>> pitches;
    std::map<int, int> onset, last;
    for (auto id : stream.ids) {
        auto type = labels.at(id).substr(0, labels[id].find('_'));
        auto [kind, value, extra] = tokens[id];
        bool invalid =
            !previous.empty() && (!graph.contains(previous) || !graph.at(previous).contains(type));
        if (kind == Kind::Bar || kind == Kind::Rest || kind == Kind::Position) {
            if (kind == Kind::Position && value <= position)
                invalid = true;
            position = kind == Kind::Position ? value : -1;
            pitches.clear();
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
            if (settings.remove_duplicated_notes && !pitches.emplace(program, value).second)
                invalid = true;
        }
        errors += invalid;
        previous = type;
    }
    return double(errors) / (input.ids.empty() ? stream.ids.size() : input.ids.size());
}
} // namespace miditok
