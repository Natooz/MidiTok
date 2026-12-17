#include <miditok/miditok.h>
#include <uv.h>

#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace miditok::abc {
namespace {
constexpr std::size_t max_bytes = 64 * 1024 * 1024;
constexpr std::size_t header_size = 20;

/// Read one big-endian SMFS/SMFO field after checking the containing header.
std::uint32_t field(std::string_view bytes, std::size_t offset) {
    std::uint32_t value = 0;
    for (unsigned char byte : bytes.substr(offset, 4))
        value = (value << 8) | byte;
    return value;
}

/// Normalize ABC line breaks in place, including the CRLF used on Windows.
void normalize_lines(std::string& text) {
    std::size_t written = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const auto ch = text[i];
        if (ch == '\r' || ch == '\n') {
            if (i + 1 < text.size() && text[i + 1] == (ch == '\r' ? '\n' : '\r'))
                ++i;
            text[written++] = '\n';
        } else
            text[written++] = ch;
    }
    text.resize(written);
}

/// Only accept complete standard MIDI files, including on abc2midi exit code 1.
bool complete_midi(std::string_view midi) {
    if (midi.size() < 14 || !midi.starts_with("MThd") || field(midi, 4) != 6)
        return false;
    auto tracks = field(midi, 8) & 0xffff;
    midi.remove_prefix(14);
    if (!tracks)
        return false;
    while (tracks--) {
        if (midi.size() < 8 || !midi.starts_with("MTrk"))
            return false;
        const auto size = field(midi, 4);
        midi.remove_prefix(8);
        if (size < 4 || size > midi.size() ||
            !midi.substr(0, size).ends_with(std::string_view("\xff\x2f\0", 3)))
            return false;
        midi.remove_prefix(size);
    }
    return midi.empty();
}

/// One private event loop per conversion lets dataset workers run concurrently.
/// Pipe reads must run while writing stdin or a full diagnostics pipe can
/// deadlock.
struct Conversion {
    uv_loop_t loop{};
    uv_process_t child{};
    uv_timer_t timeout{};
    uv_pipe_t input{}, output{}, diagnostics{};
    uv_write_t write{};
    std::array<char, 16384> buffer;
    std::string response, errors;
    std::int64_t status = -1;
    int failure = 0;

    Conversion() {
        const auto result = uv_loop_init(&loop);
        if (result < 0)
            throw std::runtime_error(uv_strerror(result));
        loop.data = this;
    }
    ~Conversion() {
        uv_walk(
            &loop,
            [](uv_handle_t* h, void*) {
                if (!uv_is_closing(h))
                    uv_close(h, nullptr);
            },
            nullptr);
        uv_run(&loop, UV_RUN_DEFAULT);
        uv_loop_close(&loop);
    }

    /// Abort a failed transfer and reap the child before releasing pipe storage.
    void stop(int reason) {
        if (!failure)
            failure = reason;
        if (uv_is_active(reinterpret_cast<uv_handle_t*>(&child)))
            uv_process_kill(&child, SIGKILL);
        uv_read_stop(reinterpret_cast<uv_stream_t*>(&output));
        uv_read_stop(reinterpret_cast<uv_stream_t*>(&diagnostics));
    }

    void run(char** args, std::string& request) {
        uv_stdio_container_t stdio[3]{};
        uv_pipe_t* pipes[]{&input, &output, &diagnostics};
        for (int i = 0; i < 3; ++i) {
            const int rc = uv_pipe_init(&loop, pipes[i], 0);
            if (rc < 0)
                throw std::runtime_error(uv_strerror(rc));
            stdio[i].flags = static_cast<uv_stdio_flags>(
                UV_CREATE_PIPE | (i == 0 ? UV_READABLE_PIPE : UV_WRITABLE_PIPE));
            stdio[i].data.stream = reinterpret_cast<uv_stream_t*>(pipes[i]);
        }
        uv_process_options_t options{};
        options.file = args[0];
        options.args = args;
        options.stdio_count = 3;
        options.stdio = stdio;
        options.exit_cb = [](uv_process_t* p, std::int64_t code, int signal) {
            static_cast<Conversion*>(p->loop->data)->status = signal ? -1 : code;
        };
        int rc = uv_spawn(&loop, &child, &options);
        if (rc < 0)
            throw std::runtime_error(std::string(args[0]) + " failed to start: " + uv_strerror(rc));

        // The timer does not keep an otherwise completed transfer alive.
        rc = uv_timer_init(&loop, &timeout);
        if (!rc) {
            uv_unref(reinterpret_cast<uv_handle_t*>(&timeout));
            rc = uv_timer_start(
                &timeout,
                [](uv_timer_t* t) { static_cast<Conversion*>(t->loop->data)->stop(UV_ETIMEDOUT); },
                30000, 0);
        }
        for (int i = 1; i < 3 && !rc; ++i)
            rc = uv_read_start(
                stdio[i].data.stream,
                [](uv_handle_t* h, std::size_t, uv_buf_t* buf) {
                    auto& storage = static_cast<Conversion*>(h->loop->data)->buffer;
                    *buf = uv_buf_init(storage.data(), storage.size());
                },
                [](uv_stream_t* stream, ssize_t count, const uv_buf_t* buf) {
                    auto& op = *static_cast<Conversion*>(stream->loop->data);
                    if (count < 0) {
                        if (count != UV_EOF)
                            op.stop(static_cast<int>(count));
                        return;
                    }
                    const bool out = stream == reinterpret_cast<uv_stream_t*>(&op.output);
                    auto& dest = out ? op.response : op.errors;
                    if (dest.size() + count > (out ? max_bytes + header_size : 1024 * 1024))
                        op.stop(UV_EFBIG);
                    else
                        dest.append(buf->base, count);
                });
        auto data = uv_buf_init(request.data(), static_cast<unsigned>(request.size()));
        if (!rc)
            rc = uv_write(&write, stdio[0].data.stream, &data, 1, [](uv_write_t* req, int result) {
                uv_close(reinterpret_cast<uv_handle_t*>(req->handle), nullptr);
                if (result < 0)
                    static_cast<Conversion*>(req->handle->loop->data)->stop(result);
            });
        if (rc < 0)
            stop(rc);
        uv_run(&loop, UV_RUN_DEFAULT);
        if (failure)
            throw std::runtime_error(std::string(args[0]) + ": " + uv_strerror(failure));
    }
};

/// Exchange one virtual input file with a Symusic companion without invoking a
/// shell.
std::string convert(std::string_view bytes, bool to_midi) {
    if (bytes.size() > max_bytes)
        throw symusic::ParseError("ABC conversion input exceeds 64 MiB");
    std::string tool = to_midi ? "abc2midi" : "midi2abc";
#ifdef _WIN32
    tool += ".exe";
#endif
    if (const char* directory = std::getenv("MIDITOK_ABC_BIN")) {
        const auto path = (std::filesystem::path(directory) / tool).u8string();
        tool.assign(reinterpret_cast<const char*>(path.data()), path.size());
    }
    std::string input = to_midi ? "@memfs/input.abc" : "@memfs/input.mid";
    std::string output = to_midi ? "output.mid" : "output.abc";
    char flag[] = "-o", silent[] = "-silent";
    char* args[]{tool.data(), input.data(), flag, output.data(), to_midi ? silent : nullptr,
                 nullptr};

    std::string request = "SMFS";
    for (std::uint32_t n : {1u, 1u, unsigned(input.size()), unsigned(bytes.size())})
        for (int shift : {24, 16, 8, 0})
            request.push_back(static_cast<char>(n >> shift));
    request += input;
    request += bytes;
    Conversion op;
    op.run(args, request);

    const auto& frame = op.response;
    if ((op.status != 0 && !(to_midi && op.status == 1)) || frame.size() < header_size ||
        !frame.starts_with("SMFO") || field(frame, 4) != 1 || field(frame, 12) != op.status ||
        field(frame, 16) != frame.size() - header_size || (field(frame, 8) & 4))
        throw std::runtime_error(tool + " returned a failed or invalid response: " + op.errors);
    if ((field(frame, 8) & 3) != 3)
        throw symusic::ParseError(tool + " did not complete conversion: " + op.errors);
    op.response.erase(0, header_size);
    if (!to_midi)
        normalize_lines(op.response);
    if (to_midi ? !complete_midi(op.response) : !op.response.starts_with("X: 1\n"))
        throw symusic::ParseError(tool + " returned incomplete output: " + op.errors);
    return std::move(op.response);
}
} // namespace

Score read(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size < 0 || size > std::streamoff(max_bytes))
        throw symusic::ParseError("Unreadable ABC file or input exceeds 64 MiB");
    std::string text(static_cast<std::size_t>(size), '\0');
    if (!file.seekg(0).read(text.data(), size))
        throw symusic::ParseError("Failed to read ABC file");
    normalize_lines(text);
    if (text.starts_with("%%abc-include") || text.find("\n%%abc-include") != std::string::npos)
        throw symusic::ParseError("The ABC adapter requires a self-contained file");
    auto midi = convert(text, true);
    return Score::from_midi({reinterpret_cast<const std::uint8_t*>(midi.data()), midi.size()});
}

void write(const Score& score, const std::filesystem::path& path) {
    const auto midi = score.to_midi();
    auto text = convert({reinterpret_cast<const char*>(midi.data()), midi.size()}, false);
    constexpr std::string_view title = "T: from @memfs/input.mid\n";
    if (text.starts_with("X: 1\nT: from @memfs/input.mid\n"))
        text.erase(5, title.size());
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file << text;
    file.close();
}
} // namespace miditok::abc
