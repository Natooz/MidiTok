#pragma once
#include <atomic>
#include <filesystem>
#include <future>
#include <miditok/miditok.h>
#include <stdexcept>
#include <vector>

namespace miditok::detail {
/// Compare extensions and potential output aliases without narrowing Windows paths.
inline std::filesystem::path lower_ascii(const std::filesystem::path& path) {
    auto text = path.native();
    for (auto& ch : text)
        if ('A' <= ch && ch <= 'Z')
            ch += 'a' - 'A';
    return text;
}

/// Snapshot inputs before writing, skipping a nested augmentation output directory.
inline std::vector<std::filesystem::path> music_files(const std::filesystem::path& root, bool abc,
                                                      const std::filesystem::path& exclude = {}) {
    namespace fs = std::filesystem;
    std::vector<fs::path> paths;
    for (fs::recursive_directory_iterator it(root), end; it != end; ++it) {
        const auto& path = it->path();
        if (path == exclude)
            it.disable_recursion_pending();
        const auto ext = lower_ascii(path.extension());
        if ((ext == ".mid" || ext == ".midi" || (abc && ext == ".abc")) && it->is_regular_file())
            paths.push_back(path);
    }
    return paths;
}

/// Select the input format before invoking Symusic.
inline Score load_music(const std::filesystem::path& path, ABCReader reader = abc::reader) {
    if (lower_ascii(path.extension()) != ".abc")
        return Score::read_midi(path);
    if (!reader)
        throw std::invalid_argument("ABC input requires MIDITOK_WITH_ABC or an ABC reader");
    return reader(path);
}

/// Skip unreadable music, but let conversion setup and preprocessing errors propagate.
inline std::optional<Score> read_music(const std::filesystem::path& path, ABCReader read_abc) {
    try {
        return load_music(path, read_abc);
    } catch (const symusic::ParseError&) {
        return std::nullopt;
    }
}

/// Visit each input once and propagate worker exceptions to the caller.
inline void for_each_file(std::size_t count, int workers, auto process) {
    std::atomic_size_t next = 0;
    auto worker = [&] {
        for (auto i = next++; i < count; i = next++)
            process(i);
    };
    std::vector<std::future<void>> tasks;
    for (int i = 1; i < workers && std::size_t(i) < count; ++i)
        tasks.push_back(std::async(std::launch::async, worker));
    worker();
    for (auto& task : tasks)
        task.get();
}

/// Normalize paths and find the directory whose relative tree should be preserved.
inline std::filesystem::path common_root(std::vector<std::filesystem::path>& paths) {
    namespace fs = std::filesystem;
    auto root = fs::absolute(paths.front()).lexically_normal().parent_path();
    for (auto& path : paths) {
        path = fs::absolute(path).lexically_normal();
        if (path.root_path() != root.root_path())
            throw std::invalid_argument("Dataset paths must share a root");
        while (*path.lexically_relative(root).begin() == "..")
            root = root.parent_path();
    }
    return root;
}
} // namespace miditok::detail
