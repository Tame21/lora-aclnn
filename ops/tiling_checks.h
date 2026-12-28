// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdio>
#include "register/op_impl_registry.h"

// Only host-side tiling and shape inference use this header.
#define LORA_LOG_ERROR(...)                         \
    do {                                            \
        std::fprintf(stderr, "[LoRA] ");            \
        std::fprintf(stderr, __VA_ARGS__);          \
        std::fputc('\n', stderr);                   \
    } while (false)

#define LORA_FAIL_IF(condition, ...)                \
    do {                                            \
        if (condition) {                            \
            LORA_LOG_ERROR(__VA_ARGS__);            \
            return ge::GRAPH_FAILED;                \
        }                                           \
    } while (false)

#define LORA_CHECK_NOT_NULL(ptr) LORA_FAIL_IF((ptr) == nullptr, "%s is null", #ptr)

namespace lora {
// Callers check that the divisor is positive. Avoid overflow in n + d - 1.
template <typename T>
constexpr T CeilDiv(T n, T d)
{
    return n / d + static_cast<T>(n % d != 0);
}

template <typename T>
constexpr T CeilAlign(T n, T alignment)
{
    return CeilDiv(n, alignment) * alignment;
}
}  // namespace lora
