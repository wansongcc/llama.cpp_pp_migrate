#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 2) throw std::invalid_argument("usage: gpu-copy-probe HOST:PORT");
    ggml_backend_load_all();
    auto * rpc = ggml_backend_reg_by_name("RPC");
    using add_server_t = ggml_backend_reg_t (*)(const char *);
    auto add_server = rpc ? (add_server_t) ggml_backend_reg_get_proc_address(rpc, "ggml_backend_rpc_add_server") : nullptr;
    if (!add_server) throw std::runtime_error("RPC backend unavailable");
    auto * reg = add_server(argv[1]);
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) throw std::runtime_error("RPC device unavailable");
    auto * source = ggml_backend_cuda_init(0);
    auto * destination = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    if (!source || !destination) throw std::runtime_error("GPU backend initialization failed");

    ggml_init_params params = {ggml_tensor_overhead() * 4, nullptr, true};
    auto * src_ctx = ggml_init(params);
    auto * dst_ctx = ggml_init(params);
    const int64_t elements[] = {24576, 524288};
    ggml_tensor * src[2], * dst[2];
    for (int i = 0; i < 2; ++i) {
        src[i] = ggml_new_tensor_1d(src_ctx, GGML_TYPE_F32, elements[i]);
        dst[i] = ggml_new_tensor_1d(dst_ctx, GGML_TYPE_F32, elements[i]);
    }
    auto * src_buffer = ggml_backend_alloc_ctx_tensors(src_ctx, source);
    auto * dst_buffer = ggml_backend_alloc_ctx_tensors(dst_ctx, destination);
    if (!src_buffer || !dst_buffer) throw std::runtime_error("GPU allocation failed");
    std::vector<std::vector<uint8_t>> original(2);
    for (int i = 0; i < 2; ++i) {
        original[i].resize(ggml_nbytes(src[i]));
        for (size_t j = 0; j < original[i].size(); ++j) original[i][j] = uint8_t((j * 37 + i * 17) % 251);
        ggml_backend_tensor_set(src[i], original[i].data(), 0, original[i].size());
    }
    ggml_backend_synchronize(source);
    for (int run = -3; run < 20; ++run) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 2; ++i) ggml_backend_tensor_copy_async(source, destination, src[i], dst[i]);
        for (int i = 0; i < 2; ++i) {
            uint8_t fence;
            ggml_backend_tensor_get(dst[i], &fence, 0, 1);
        }
        const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
        if (run >= 0) std::printf("copy run=%d bytes=2195456 elapsed_us=%lld\n", run, (long long) elapsed);
    }
    for (int i = 0; i < 2; ++i) {
        std::vector<uint8_t> actual(original[i].size());
        ggml_backend_tensor_get(dst[i], actual.data(), 0, actual.size());
        if (actual != original[i]) throw std::runtime_error("GPU copy byte mismatch");
    }
    std::puts("copy verified=1");
    ggml_backend_buffer_free(dst_buffer);
    ggml_backend_buffer_free(src_buffer);
    ggml_free(dst_ctx);
    ggml_free(src_ctx);
    ggml_backend_free(destination);
    ggml_backend_free(source);
}
