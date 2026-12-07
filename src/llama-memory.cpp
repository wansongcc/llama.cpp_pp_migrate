#include "llama-memory.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <future>
#include <stdexcept>

llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1) {
    bool has_update = false;

    switch (s0) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s0;
            }
    }

    switch (s1) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s1;
            }
    }

    // if either status has an update, then the combined status has an update
    return has_update ? LLAMA_MEMORY_STATUS_SUCCESS : LLAMA_MEMORY_STATUS_NO_UPDATE;
}

bool llama_memory_status_is_fail(llama_memory_status status) {
    switch (status) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                return false;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return true;
            }
    }

    return false;
}

struct llama_memory_transfer::impl {
    struct snapshot {
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buffer;
        ggml_tensor * tensor = nullptr;
        ggml_tensor * source = nullptr;
        ggml_tensor * destination = nullptr;
    };
    std::vector<snapshot> snapshots;
    size_t chunk_bytes;
    std::atomic<size_t> copied {0};
    std::atomic<bool> stop {false};
    std::future<bool> worker;
    std::promise<void> gate;
    bool started = false;
    bool complete = false;
};

llama_memory_transfer::llama_memory_transfer(
        const std::vector<std::pair<ggml_tensor *, ggml_tensor *>> & tensors, size_t chunk_bytes) : data(new impl) {
    if (tensors.empty() || chunk_bytes == 0) {
        throw std::invalid_argument("empty migration transfer");
    }
    data->chunk_bytes = chunk_bytes;
    for (const auto & pair : tensors) {
        auto * source = pair.first;
        auto * destination = pair.second;
        if (!source || !destination || !source->buffer || !destination->buffer ||
                source->type != destination->type || !ggml_are_same_shape(source, destination) ||
                memcmp(source->nb, destination->nb, sizeof(source->nb)) != 0 ||
                !ggml_is_contiguous(source) || ggml_nbytes(source) == 0) {
            throw std::invalid_argument("invalid migration transfer tensors");
        }
        impl::snapshot item;
        ggml_init_params params = {ggml_tensor_overhead(), nullptr, true};
        item.ctx.reset(ggml_init(params));
        if (!item.ctx) {
            throw std::runtime_error("cannot allocate migration snapshot context");
        }
        item.tensor = ggml_dup_tensor(item.ctx.get(), source);
        item.destination = destination;
        item.source = source;
        auto * buft = ggml_backend_buffer_get_type(source->buffer);
        item.buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(item.ctx.get(), buft));
        if (!item.buffer) {
            throw std::runtime_error("cannot allocate migration snapshot");
        }
        ggml_backend_tensor_copy(source, item.tensor);
        // Readback confirms device completion, including on RPC backends.
        uint8_t fence;
        ggml_backend_tensor_get(item.tensor, &fence, 0, 1);
        data->snapshots.push_back(std::move(item));
    }
}

llama_memory_transfer::~llama_memory_transfer() {
    data->stop.store(true);
    if (data->worker.valid()) {
        if (!data->started) {
            data->gate.set_value();
        }
        data->worker.wait();
    }
}

bool llama_memory_transfer::matches(const std::vector<std::pair<ggml_tensor *, ggml_tensor *>> & tensors) const {
    if (data->started || data->complete || tensors.size() != data->snapshots.size()) {
        return false;
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (tensors[i].first != data->snapshots[i].source || tensors[i].second != data->snapshots[i].destination) {
            return false;
        }
    }
    return true;
}

void llama_memory_transfer::capture(size_t chunk_bytes) {
    if (data->started || data->complete || chunk_bytes == 0) {
        throw std::runtime_error("invalid migration snapshot refresh");
    }
    data->chunk_bytes = chunk_bytes;
    for (const auto & item : data->snapshots) {
        ggml_backend_tensor_copy(item.source, item.tensor);
        uint8_t fence;
        ggml_backend_tensor_get(item.tensor, &fence, 0, 1);
    }
}

void llama_memory_transfer::prepare_worker() {
    if (data->worker.valid() || data->started || data->complete) {
        throw std::runtime_error("migration worker already prepared");
    }
    auto * state = data.get();
    auto gate = data->gate.get_future();
    data->worker = std::async(std::launch::async, [state, gate = std::move(gate)]() mutable {
        gate.get();
        if (state->stop.load()) {
            return false;
        }
        std::vector<uint8_t> staging(state->chunk_bytes);
        for (const auto & item : state->snapshots) {
            const size_t bytes = ggml_nbytes(item.tensor);
            for (size_t offset = 0; offset < bytes; ) {
                if (state->stop.load()) {
                    return false;
                }
                const size_t size = std::min(staging.size(), bytes - offset);
                ggml_backend_tensor_get(item.tensor, staging.data(), offset, size);
                ggml_backend_tensor_set(item.destination, staging.data(), offset, size);
                offset += size;
                state->copied.fetch_add(size);
            }
            uint8_t fence;
            ggml_backend_tensor_get(item.destination, &fence, 0, 1);
        }
        return true;
    });
}

void llama_memory_transfer::start() {
    if (data->started || data->complete) {
        throw std::runtime_error("migration transfer already started");
    }
    if (!data->worker.valid()) {
        prepare_worker();
    }
    data->started = true;
    data->gate.set_value();
}

bool llama_memory_transfer::ready() const {
    return data->complete || (data->worker.valid() &&
            data->worker.wait_for(std::chrono::seconds(0)) == std::future_status::ready);
}

void llama_memory_transfer::copy_local() {
    if (data->worker.valid() || data->complete) {
        throw std::runtime_error("migration transfer already started");
    }
    for (const auto & item : data->snapshots) {
        auto * source_type = ggml_backend_buffer_get_type(item.buffer.get());
        auto * destination_type = ggml_backend_buffer_get_type(item.destination->buffer);
        if (ggml_backend_buft_get_device(source_type) != ggml_backend_buft_get_device(destination_type)) {
            throw std::invalid_argument("local snapshot copy requires the same device");
        }
    }
    for (const auto & item : data->snapshots) {
        ggml_backend_tensor_copy(item.tensor, item.destination);
        uint8_t fence;
        ggml_backend_tensor_get(item.destination, &fence, 0, 1);
        data->copied.fetch_add(ggml_nbytes(item.tensor));
    }
    data->complete = true;
}

bool llama_memory_transfer::wait() {
    if (data->worker.valid() && !data->started) {
        throw std::runtime_error("migration transfer not started");
    }
    if (data->worker.valid()) {
        data->complete = data->worker.get();
    }
    return data->complete;
}

size_t llama_memory_transfer::copied_bytes() const {
    return data->copied.load();
}
