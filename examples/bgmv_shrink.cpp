// SPDX-License-Identifier: Apache-2.0
// Standalone Ascend 910B smoke test for the installed ACLNN operator.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_bgmv_shrink.h"

namespace {
void Check(int status, const char *call)
{
    if (status != 0) {
        throw std::runtime_error(std::string(call) + " failed with status " + std::to_string(status));
    }
}
#define CHECK(call) Check((call), #call)

using Buffer = std::unique_ptr<void, decltype(&aclrtFree)>;

Buffer Allocate(uint64_t bytes)
{
    void *ptr = nullptr;
    if (bytes != 0) {
        CHECK(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    return Buffer(ptr, aclrtFree);
}

struct Tensor {
    Buffer data;
    std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> desc{nullptr, aclDestroyTensor};

    template <class T>
    Tensor(const std::vector<T> &host, const std::vector<int64_t> &shape, aclDataType dtype)
        : data(Allocate(host.size() * sizeof(T)))
    {
        const auto bytes = host.size() * sizeof(T);
        CHECK(aclrtMemcpy(data.get(), bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        desc.reset(aclCreateTensor(shape.data(), shape.size(), dtype, nullptr, 0, ACL_FORMAT_ND,
                                   shape.data(), shape.size(), data.get()));
        if (!desc) {
            throw std::runtime_error("aclCreateTensor failed");
        }
    }
};

void Run(aclrtStream stream)
{
    constexpr int k = 32, rank = 8, rows = 4;
    const auto one = aclFloatToFloat16(1.0f);
    std::vector<aclFloat16> weights(2 * rank * k, one);
    std::fill(weights.begin() + rank * k, weights.end(), aclFloatToFloat16(2.0f));
    std::vector<float> result(rows * rank, -7.0f);
    Tensor x(std::vector<aclFloat16>(rows * k, one), {rows, k}, ACL_FLOAT16);
    Tensor w(weights, {2, rank, k}, ACL_FLOAT16);
    Tensor indices(std::vector<int64_t>{1, -1, 0, 2}, {rows}, ACL_INT64);
    Tensor y(result, {rows, rank}, ACL_FLOAT);

    uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    CHECK(aclnnBgmvShrinkGetWorkspaceSize(x.desc.get(), w.desc.get(), indices.desc.get(),
                                          y.desc.get(), 0.5, &bytes, &executor));
    auto workspace = Allocate(bytes);
    CHECK(aclnnBgmvShrink(workspace.get(), bytes, executor, stream));
    CHECK(aclrtSynchronizeStream(stream));
    const auto size = result.size() * sizeof(float);
    CHECK(aclrtMemcpy(result.data(), size, y.data.get(), size, ACL_MEMCPY_DEVICE_TO_HOST));

    // All dot products are exact. Negative and out-of-range slots must leave y untouched.
    constexpr float expected[rows] = {32.0f, -7.0f, 16.0f, -7.0f};
    for (int i = 0; i < rows * rank; ++i) {
        if (result[i] != expected[i / rank]) {
            std::fprintf(stderr, "y[%d,%d] expected %g, got %g\n", i / rank, i % rank, expected[i / rank], result[i]);
            throw std::runtime_error("BgmvShrink result mismatch");
        }
    }
}
}  // namespace

int main()
{
    bool initialized = false, deviceSet = false;
    aclrtStream stream = nullptr;
    int status = 0;
    try {
        CHECK(aclnnInit(nullptr));
        initialized = true;
        CHECK(aclrtSetDevice(0));
        deviceSet = true;
        CHECK(aclrtCreateStream(&stream));
        Run(stream);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        status = 1;
    }
    if (stream && aclrtDestroyStream(stream) != ACL_SUCCESS) status = 1;
    if (deviceSet && aclrtResetDevice(0) != ACL_SUCCESS) status = 1;
    if (initialized) aclnnFinalize();
    if (status == 0) std::puts("BgmvShrink PASS");
    return status;
}
