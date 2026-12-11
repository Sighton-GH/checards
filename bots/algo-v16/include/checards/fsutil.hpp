#pragma once
// =============================================================================
// fsutil.hpp — the few file-system helpers the resumable trainer needs.
//
// writeFileAtomic() is the primitive every on-disk commit is built from: the bytes go to "<path>.tmp", are
// flushed and fsync'd, and only then renamed over <path>. rename() is atomic on POSIX file systems (Lustre
// included), so a reader — or a restarted job — sees either the complete old file or the complete new one,
// never a torn write, no matter when the process was killed.
// =============================================================================

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#ifdef _WIN32
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace checards {
namespace fsutil {

inline bool makeDirs(const std::string& path) {
    std::error_code ec;
    std::filesystem::create_directories(path, ec);
    return !ec;
}

inline bool exists(const std::string& path) {
    std::error_code ec;
    return std::filesystem::exists(path, ec);
}

inline void removeFile(const std::string& path) {
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

inline bool readFile(const std::string& path, std::string& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

// Best effort: make the rename itself durable. Not all platforms/file systems support fsync on a directory.
inline void syncDirOf(const std::string& path) {
#ifndef _WIN32
    std::filesystem::path p(path);
    std::string dir = p.has_parent_path() ? p.parent_path().string() : std::string(".");
    int fd = ::open(dir.c_str(), O_RDONLY);
    if (fd >= 0) {
        (void)::fsync(fd);
        ::close(fd);
    }
#else
    (void)path;
#endif
}

inline bool writeFileAtomic(const std::string& path, const std::string& bytes, bool doFsync = true) {
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    bool ok = bytes.empty() || std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    ok = (std::fflush(f) == 0) && ok;
    if (doFsync) {
#ifndef _WIN32
        ok = (::fsync(::fileno(f)) == 0) && ok;
#else
        ok = (_commit(_fileno(f)) == 0) && ok;
#endif
    }
    ok = (std::fclose(f) == 0) && ok;
    if (!ok) {
        std::remove(tmp.c_str());
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::remove(tmp.c_str());
        return false;
    }
    if (doFsync) syncDirOf(path);
    return true;
}

} // namespace fsutil
} // namespace checards
