#include "checards/child_process.hpp"

#include <chrono>
#include <cstring>

#ifdef _WIN32
// ---------------------------------------------------------------------------
// Windows
// ---------------------------------------------------------------------------
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace checards {

struct ChildProcess::Impl {
    HANDLE hProcess = nullptr;
    HANDLE hThread = nullptr;
    HANDLE hWrite = nullptr; // our end of the child's stdin
    HANDLE hRead = nullptr;  // our end of the child's stdout
};

namespace {
// Quotes one argument per the MSVCRT/CommandLineToArgvW rules.
std::string quoteArg(const std::string& a) {
    if (!a.empty() && a.find_first_of(" \t\n\v\"") == std::string::npos) return a;
    std::string out = "\"";
    size_t backslashes = 0;
    for (char c : a) {
        if (c == '\\') { backslashes++; continue; }
        if (c == '"') {
            out.append(backslashes * 2 + 1, '\\');
            out.push_back('"');
        } else {
            out.append(backslashes, '\\');
            out.push_back(c);
        }
        backslashes = 0;
    }
    out.append(backslashes * 2, '\\'); // double trailing backslashes before the closing quote
    out.push_back('"');
    return out;
}
} // namespace

ChildProcess::~ChildProcess() { terminate(); delete impl_; }

bool ChildProcess::start(const std::vector<std::string>& argv, std::string* err) {
    terminate();
    if (argv.empty()) { if (err) *err = "empty argv"; return false; }
    delete impl_;
    impl_ = new Impl();

    SECURITY_ATTRIBUTES sa;
    sa.nLength = sizeof(sa);
    sa.lpSecurityDescriptor = nullptr;
    sa.bInheritHandle = TRUE;

    HANDLE childInRead = nullptr, childInWrite = nullptr, childOutRead = nullptr, childOutWrite = nullptr;
    if (!CreatePipe(&childInRead, &childInWrite, &sa, 0) || !CreatePipe(&childOutRead, &childOutWrite, &sa, 0)) {
        if (err) *err = "CreatePipe failed (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    // The parent's ends must not be inherited by the child.
    SetHandleInformation(childInWrite, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(childOutRead, HANDLE_FLAG_INHERIT, 0);

    std::string cmd;
    for (size_t i = 0; i < argv.size(); i++) {
        if (i) cmd.push_back(' ');
        cmd += quoteArg(argv[i]);
    }

    STARTUPINFOA si;
    std::memset(&si, 0, sizeof(si));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = childInRead;
    si.hStdOutput = childOutWrite;
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);

    PROCESS_INFORMATION pi;
    std::memset(&pi, 0, sizeof(pi));
    std::string mutableCmd = cmd; // CreateProcessA may modify the buffer
    BOOL ok = CreateProcessA(nullptr, &mutableCmd[0], nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    // Child-side ends are no longer needed here either way.
    CloseHandle(childInRead);
    CloseHandle(childOutWrite);
    if (!ok) {
        if (err) *err = "CreateProcess failed for '" + cmd + "' (error " + std::to_string(GetLastError()) + ")";
        CloseHandle(childInWrite);
        CloseHandle(childOutRead);
        return false;
    }
    impl_->hProcess = pi.hProcess;
    impl_->hThread = pi.hThread;
    impl_->hWrite = childInWrite;
    impl_->hRead = childOutRead;
    started_ = true;
    rbuf_.clear();
    return true;
}

bool ChildProcess::writeLine(const std::string& line) {
    if (!started_ || !impl_) return false;
    std::string data = line;
    data.push_back('\n');
    size_t off = 0;
    while (off < data.size()) {
        DWORD wrote = 0;
        if (!WriteFile(impl_->hWrite, data.data() + off, static_cast<DWORD>(data.size() - off), &wrote, nullptr)) return false;
        if (wrote == 0) return false;
        off += wrote;
    }
    return true;
}

ChildProcess::ReadStatus ChildProcess::readLine(std::string& out, int timeoutMs) {
    if (!started_ || !impl_) return ReadStatus::Error;
    using clock = std::chrono::steady_clock;
    auto deadline = clock::now() + std::chrono::milliseconds(timeoutMs < 0 ? 0 : timeoutMs);
    while (true) {
        size_t nl = rbuf_.find('\n');
        if (nl != std::string::npos) {
            out = rbuf_.substr(0, nl);
            rbuf_.erase(0, nl + 1);
            if (!out.empty() && out.back() == '\r') out.pop_back();
            return ReadStatus::Line;
        }
        DWORD avail = 0;
        if (!PeekNamedPipe(impl_->hRead, nullptr, 0, nullptr, &avail, nullptr)) return ReadStatus::Eof; // broken pipe
        if (avail > 0) {
            char tmp[65536];
            DWORD got = 0;
            DWORD want = avail < sizeof(tmp) ? avail : static_cast<DWORD>(sizeof(tmp));
            if (!ReadFile(impl_->hRead, tmp, want, &got, nullptr) || got == 0) return ReadStatus::Eof;
            rbuf_.append(tmp, got);
            continue;
        }
        if (WaitForSingleObject(impl_->hProcess, 0) != WAIT_TIMEOUT) {
            // Process exited: drain whatever is left, then report EOF.
            if (!PeekNamedPipe(impl_->hRead, nullptr, 0, nullptr, &avail, nullptr) || avail == 0) return ReadStatus::Eof;
            continue;
        }
        if (timeoutMs >= 0 && clock::now() >= deadline) return ReadStatus::Timeout;
        Sleep(1);
    }
}

void ChildProcess::terminate() {
    if (!impl_) { started_ = false; return; }
    if (started_) {
        if (impl_->hWrite) { CloseHandle(impl_->hWrite); impl_->hWrite = nullptr; }
        if (WaitForSingleObject(impl_->hProcess, 200) == WAIT_TIMEOUT) TerminateProcess(impl_->hProcess, 1);
        WaitForSingleObject(impl_->hProcess, 2000);
        if (impl_->hRead) { CloseHandle(impl_->hRead); impl_->hRead = nullptr; }
        if (impl_->hProcess) { CloseHandle(impl_->hProcess); impl_->hProcess = nullptr; }
        if (impl_->hThread) { CloseHandle(impl_->hThread); impl_->hThread = nullptr; }
    }
    started_ = false;
    rbuf_.clear();
}

} // namespace checards

#else
// ---------------------------------------------------------------------------
// POSIX (Linux, macOS, WSL, MSYS2-with-posix-runtime)
// ---------------------------------------------------------------------------
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace checards {

struct ChildProcess::Impl {
    pid_t pid = -1;
    int wfd = -1; // our end of the child's stdin
    int rfd = -1; // our end of the child's stdout
};

namespace {
void setCloexec(int fd) {
    int flags = fcntl(fd, F_GETFD);
    if (flags >= 0) fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
}
void ignoreSigpipeOnce() {
    // Writing to a pipe whose reader died must surface as a failed write() (which we
    // report), not kill the whole trainer with SIGPIPE.
    static bool done = false;
    if (!done) { std::signal(SIGPIPE, SIG_IGN); done = true; }
}
} // namespace

ChildProcess::~ChildProcess() { terminate(); delete impl_; }

bool ChildProcess::start(const std::vector<std::string>& argv, std::string* err) {
    terminate();
    if (argv.empty()) { if (err) *err = "empty argv"; return false; }
    ignoreSigpipeOnce();
    delete impl_;
    impl_ = new Impl();

    int toChild[2] = {-1, -1}, fromChild[2] = {-1, -1};
    if (pipe(toChild) != 0 || pipe(fromChild) != 0) {
        if (err) *err = std::string("pipe() failed: ") + std::strerror(errno);
        return false;
    }
    // Our ends must not leak into any OTHER child we spawn later (a second TS bridge
    // would otherwise keep this one's pipes open and EOF detection would break).
    setCloexec(toChild[1]);
    setCloexec(fromChild[0]);

    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, toChild[0], 0);
    posix_spawn_file_actions_adddup2(&fa, fromChild[1], 1);
    posix_spawn_file_actions_addclose(&fa, toChild[0]);
    posix_spawn_file_actions_addclose(&fa, fromChild[1]);

    std::vector<char*> cargv;
    for (const auto& a : argv) cargv.push_back(const_cast<char*>(a.c_str()));
    cargv.push_back(nullptr);

    pid_t pid = -1;
    int rc = posix_spawnp(&pid, cargv[0], &fa, nullptr, cargv.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    close(toChild[0]);
    close(fromChild[1]);
    if (rc != 0) {
        if (err) *err = "could not run '" + argv[0] + "': " + std::strerror(rc);
        close(toChild[1]);
        close(fromChild[0]);
        return false;
    }
    impl_->pid = pid;
    impl_->wfd = toChild[1];
    impl_->rfd = fromChild[0];
    started_ = true;
    rbuf_.clear();
    return true;
}

bool ChildProcess::writeLine(const std::string& line) {
    if (!started_ || !impl_) return false;
    std::string data = line;
    data.push_back('\n');
    size_t off = 0;
    while (off < data.size()) {
        ssize_t n = ::write(impl_->wfd, data.data() + off, data.size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}

ChildProcess::ReadStatus ChildProcess::readLine(std::string& out, int timeoutMs) {
    if (!started_ || !impl_) return ReadStatus::Error;
    using clock = std::chrono::steady_clock;
    auto deadline = clock::now() + std::chrono::milliseconds(timeoutMs < 0 ? 0 : timeoutMs);
    while (true) {
        size_t nl = rbuf_.find('\n');
        if (nl != std::string::npos) {
            out = rbuf_.substr(0, nl);
            rbuf_.erase(0, nl + 1);
            if (!out.empty() && out.back() == '\r') out.pop_back();
            return ReadStatus::Line;
        }
        int waitMs = -1;
        if (timeoutMs >= 0) {
            auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - clock::now()).count();
            if (left <= 0) return ReadStatus::Timeout;
            waitMs = static_cast<int>(left > 1000000 ? 1000000 : left);
        }
        struct pollfd pfd;
        pfd.fd = impl_->rfd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, waitMs);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return ReadStatus::Error;
        }
        if (pr == 0) continue; // loop re-checks the deadline
        char tmp[65536];
        ssize_t n = ::read(impl_->rfd, tmp, sizeof(tmp));
        if (n < 0) {
            if (errno == EINTR) continue;
            return ReadStatus::Error;
        }
        if (n == 0) return ReadStatus::Eof; // child closed stdout (exited)
        rbuf_.append(tmp, static_cast<size_t>(n));
    }
}

void ChildProcess::terminate() {
    if (!impl_) { started_ = false; return; }
    if (started_) {
        if (impl_->wfd >= 0) { close(impl_->wfd); impl_->wfd = -1; } // EOF on its stdin: a polite "please exit"
        if (impl_->pid > 0) {
            int status = 0;
            // Give it a moment to exit by itself, then insist.
            bool reaped = false;
            for (int i = 0; i < 20 && !reaped; i++) {
                pid_t r = waitpid(impl_->pid, &status, WNOHANG);
                if (r == impl_->pid || (r < 0 && errno != EINTR)) reaped = true;
                else usleep(10 * 1000);
            }
            if (!reaped) {
                kill(impl_->pid, SIGKILL);
                while (waitpid(impl_->pid, &status, 0) < 0 && errno == EINTR) {}
            }
            impl_->pid = -1;
        }
        if (impl_->rfd >= 0) { close(impl_->rfd); impl_->rfd = -1; }
    }
    started_ = false;
    rbuf_.clear();
}

} // namespace checards
#endif
