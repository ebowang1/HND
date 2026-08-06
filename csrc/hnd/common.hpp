#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>

#include <cuda.h>
#include <cuda_runtime.h>
#include <nccl.h>

namespace hnd {

// A minimal exception type so that errors surface as Python exceptions
struct HNDException final : public std::exception {
    std::string message;

    explicit HNDException(const char* name, const char* file, const int line, const std::string& extra) {
        message = std::string("HND ") + name + " error at " + file + ":" + std::to_string(line) + ": " + extra;
    }

    const char* what() const noexcept override { return message.c_str(); }
};

#ifndef HND_HOST_ASSERT
#define HND_HOST_ASSERT(cond)\
do {                                                                                      \
    if (not (cond)) {                                                                      \
        throw hnd::HNDException("Assertion", __FILE__, __LINE__, #cond);                    \
    }                                                                                      \
} while (0)
#endif

#ifndef HND_HOST_ASSERT_MSG
#define HND_HOST_ASSERT_MSG(cond, msg)                                                    \
do {                                                                                      \
    if (not (cond)) {                                                                      \
        throw hnd::HNDException("Assertion", __FILE__, __LINE__, std::string(#cond) + " | " + (msg)); \
    }                                                                                      \
} while (0)
#endif

#ifndef CUDA_CHECK
#define CUDA_CHECK(cmd)                                                                   \
do {                                                                                      \
    const cudaError_t e = (cmd);                                                           \
    if (e != cudaSuccess) {                                                                \
        throw hnd::HNDException("CUDA", __FILE__, __LINE__, cudaGetErrorString(e));         \
    }                                                                                      \
} while (0)
#endif

#ifndef NCCL_CHECK
#define NCCL_CHECK(cmd)                                                                   \
do {                                                                                      \
    const ncclResult_t r = (cmd);                                                          \
    if (r != ncclSuccess) {                                                                \
        throw hnd::HNDException("NCCL", __FILE__, __LINE__, ncclGetErrorString(r));         \
    }                                                                                      \
} while (0)
#endif

// Read an integer environment variable
inline int get_env_int(const char* name, const int fallback = 0) {
    const auto* value = std::getenv(name);
    if (value == nullptr or *value == '\0')
        return fallback;
    return std::atoi(value);
}

inline bool is_debug() { return get_env_int("HND_DEBUG", 0) != 0; }

template <typename dtype_t>
inline dtype_t align_up(const dtype_t& value, const dtype_t& alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

}  // namespace hnd
