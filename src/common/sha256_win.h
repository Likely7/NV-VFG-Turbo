#pragma once

#include <cstdint>
#include <string>

namespace nv_turbo {

struct FileIdentity {
    uint64_t sizeBytes = 0;
    std::string sha256Upper;
};

struct FileVersionInfo {
    uint16_t major = 0;
    uint16_t minor = 0;
    uint16_t build = 0;
    uint16_t revision = 0;
    bool valid = false;
};

bool computeFileIdentity(const wchar_t* path, FileIdentity& out, std::string& error);
FileVersionInfo queryFileVersion(const wchar_t* path);
bool verifyAuthenticodeSigned(const wchar_t* path);

} // namespace nv_turbo
