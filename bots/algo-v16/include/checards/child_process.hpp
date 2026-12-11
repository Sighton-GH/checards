#pragma once
// =============================================================================
// child_process.hpp — spawn a program and talk to it over stdin/stdout, one
// text line at a time, with read timeouts. POSIX (posix_spawnp + poll) and
// Windows (CreateProcess + anonymous pipes) implementations live in
// src/child_process.cpp. The child's stderr is inherited, so its diagnostics
// show up in the terminal that launched the trainer.
//
// Not thread-safe: one owner thread per instance (the training loop).
// =============================================================================

#include <string>
#include <vector>

namespace checards {

class ChildProcess {
public:
    enum class ReadStatus { Line, Timeout, Eof, Error };

    ChildProcess() = default;
    ~ChildProcess();
    ChildProcess(const ChildProcess&) = delete;
    ChildProcess& operator=(const ChildProcess&) = delete;

    // argv[0] is looked up on PATH. Returns false (and fills *err) if the
    // process could not be created. A process that starts and then dies
    // immediately (e.g. a script that fails to load) is detected on first read.
    bool start(const std::vector<std::string>& argv, std::string* err = nullptr);

    bool running() const { return started_; }

    // Writes `line` plus '\n'. False if the pipe is broken.
    bool writeLine(const std::string& line);

    // Reads one '\n'-terminated line (terminator and any '\r' stripped).
    // timeoutMs < 0 waits forever.
    ReadStatus readLine(std::string& out, int timeoutMs);

    // Kills the process (if still alive), reaps it and closes the pipes.
    // Safe to call repeatedly.
    void terminate();

private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool started_ = false;
    std::string rbuf_;
};

} // namespace checards
