#include "sha256_win.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#include <bcrypt.h>
#include <wintrust.h>
#include <Softpub.h>

#include <array>
#include <cstdio>
#include <vector>

#pragma comment(lib, "bcrypt.lib")
#pragma comment(lib, "version.lib")
#pragma comment(lib, "wintrust.lib")

namespace nv_turbo {

bool computeFileIdentity(const wchar_t* path, FileIdentity& out, std::string& error) {
    out = {};
    error.clear();
    if (!path || !*path) {
        error = "empty file path";
        return false;
    }
    HANDLE hFile = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                               nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        error = "failed to open file for SHA-256";
        return false;
    }

    LARGE_INTEGER fileSize{};
    if (!GetFileSizeEx(hFile, &fileSize) || fileSize.QuadPart < 0) {
        CloseHandle(hFile);
        error = "GetFileSizeEx failed";
        return false;
    }
    out.sizeBytes = static_cast<uint64_t>(fileSize.QuadPart);

    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    auto cleanup = [&]() {
        if (hash) BCryptDestroyHash(hash);
        if (alg) BCryptCloseAlgorithmProvider(alg, 0);
        CloseHandle(hFile);
    };

    if (!BCRYPT_SUCCESS(BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0))) {
        cleanup();
        error = "BCryptOpenAlgorithmProvider failed";
        return false;
    }
    DWORD objSize = 0, cbData = 0;
    if (!BCRYPT_SUCCESS(BCryptGetProperty(alg, BCRYPT_OBJECT_LENGTH, reinterpret_cast<PUCHAR>(&objSize),
                                          sizeof(objSize), &cbData, 0))) {
        cleanup();
        error = "BCryptGetProperty(OBJECT_LENGTH) failed";
        return false;
    }
    std::vector<uint8_t> hashObj(objSize);
    if (!BCRYPT_SUCCESS(BCryptCreateHash(alg, &hash, hashObj.data(), objSize, nullptr, 0, 0))) {
        cleanup();
        error = "BCryptCreateHash failed";
        return false;
    }

    std::vector<uint8_t> buffer(1024u * 1024u);
    DWORD bytesRead = 0;
    while (ReadFile(hFile, buffer.data(), static_cast<DWORD>(buffer.size()), &bytesRead, nullptr)) {
        if (bytesRead == 0) break;
        if (!BCRYPT_SUCCESS(BCryptHashData(hash, buffer.data(), bytesRead, 0))) {
            cleanup();
            error = "BCryptHashData failed";
            return false;
        }
    }

    std::array<uint8_t, 32> digest{};
    if (!BCRYPT_SUCCESS(BCryptFinishHash(hash, digest.data(), static_cast<ULONG>(digest.size()), 0))) {
        cleanup();
        error = "BCryptFinishHash failed";
        return false;
    }

    static constexpr char kHex[] = "0123456789ABCDEF";
    out.sha256Upper.resize(64);
    for (size_t i = 0; i < 32; ++i) {
        out.sha256Upper[i * 2] = kHex[digest[i] >> 4];
        out.sha256Upper[i * 2 + 1] = kHex[digest[i] & 0x0F];
    }

    cleanup();
    return true;
}

FileVersionInfo queryFileVersion(const wchar_t* path) {
    FileVersionInfo info{};
    if (!path || !*path) return info;
    DWORD handle = 0;
    const DWORD size = GetFileVersionInfoSizeW(path, &handle);
    if (size == 0) return info;
    std::vector<uint8_t> buf(size);
    if (!GetFileVersionInfoW(path, handle, size, buf.data())) return info;
    VS_FIXEDFILEINFO* fixed = nullptr;
    UINT len = 0;
    if (!VerQueryValueW(buf.data(), L"\\", reinterpret_cast<void**>(&fixed), &len) || !fixed || len < sizeof(VS_FIXEDFILEINFO)) {
        return info;
    }
    info.major = HIWORD(fixed->dwFileVersionMS);
    info.minor = LOWORD(fixed->dwFileVersionMS);
    info.build = HIWORD(fixed->dwFileVersionLS);
    info.revision = LOWORD(fixed->dwFileVersionLS);
    info.valid = true;
    return info;
}

bool verifyAuthenticodeSigned(const wchar_t* path) {
    if (!path || !*path) return false;
    WINTRUST_FILE_INFO fileInfo{};
    fileInfo.cbStruct = sizeof(fileInfo);
    fileInfo.pcwszFilePath = path;

    WINTRUST_DATA trust{};
    trust.cbStruct = sizeof(trust);
    trust.dwUIChoice = WTD_UI_NONE;
    trust.fdwRevocationChecks = WTD_REVOKE_NONE;
    trust.dwUnionChoice = WTD_CHOICE_FILE;
    trust.pFile = &fileInfo;
    trust.dwStateAction = WTD_STATEACTION_VERIFY;
    trust.dwProvFlags = WTD_CACHE_ONLY_URL_RETRIEVAL;

    GUID action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    const LONG status = WinVerifyTrust(nullptr, &action, &trust);
    trust.dwStateAction = WTD_STATEACTION_CLOSE;
    WinVerifyTrust(nullptr, &action, &trust);
    return status == ERROR_SUCCESS;
}

} // namespace nv_turbo
