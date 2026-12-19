#pragma once

#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <string>
#include <system_error>

namespace ppcpp {

/**
 * Resolves the directory containing the runtime `data/` folder.
 *
 * Resolution order:
 * 1. `PPCPP_DATA_DIR` environment variable, if set and non-empty.
 * 2. `<parent of library/executable dir>/data`, if it exists (covers the
 *    distributed layout `dist/lib/libppcpp.so` + `dist/data`).
 * 3. The compile-time `PPCPP_DATA_DIR` fallback.
 *
 * Returns:
 *     Path to the data directory.
 */
inline std::filesystem::path data_dir() {
    if (const char* env = std::getenv("PPCPP_DATA_DIR");
        env != nullptr && *env != '\0') {
        return std::filesystem::path(env);
    }

    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&data_dir), &info) != 0 &&
        info.dli_fname != nullptr) {
        std::error_code ec;
        const auto module_path =
            std::filesystem::weakly_canonical(info.dli_fname, ec);
        if (!ec) {
            const auto candidate =
                module_path.parent_path().parent_path() / "data";
            if (std::filesystem::exists(candidate, ec) && !ec) {
                return candidate;
            }
        }
    }

#ifdef PPCPP_DATA_DIR
    return std::filesystem::path(PPCPP_DATA_DIR);
#else
    return std::filesystem::path("data");
#endif
}

} // namespace ppcpp
