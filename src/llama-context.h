#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-memory-hybrid.h"
#include "llama-gdn-transition.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <future>
#include <vector>

struct llama_model;
struct llama_model_context_guard;
class llama_batch_allocr;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_layer_migration_stats {
    size_t kv_bytes = 0;
    size_t kv_valid_bytes = 0;
    size_t recurrent_bytes = 0;
    int64_t snapshot_us = 0;
    int64_t transfer_launch_us = 0;
    bool prepared_checkpoint = false;
    bool prepared_replay = false;
    int64_t synchronize_us = 0;
    int64_t prepare_us = 0;
    int64_t copy_us = 0;
    int64_t switch_us = 0;
    int64_t reserve_us = 0;
    uint32_t reserve_calls = 0;
    int64_t total_us = 0;
    size_t journal_bytes = 0;
    size_t journal_peak_bytes = 0;
    size_t replay_compute_bytes = 0;
    size_t replay_tokens = 0;
    size_t replay_fences = 0;
    size_t replay_batches = 0;
    size_t early_capture_tokens = 0;
    size_t gdn_input_bytes = 0;
    size_t gdn_async_reads = 0;
    size_t gdn_async_chained = 0;
    size_t gdn_async_waits = 0;
    int64_t gdn_async_wait_us = 0;
    size_t gdn_operator_bytes = 0;
    size_t gdn_target_bytes = 0;
    size_t gdn_build_device_bytes = 0;
    size_t gdn_chained_batches = 0;
    int64_t gdn_build_us = 0;
    int64_t gdn_apply_us = 0;
    int64_t gdn_capture_us[4] = {};
    size_t gdn_capture_calls[4] = {};
    int64_t gdn_conv_capture_us = 0;
    size_t gdn_conv_capture_calls = 0;
    size_t foreground_tokens_during_replay = 0;
    size_t foreground_tokens_during_transfer = 0;
    size_t replay_layer_tokens = 0;
    int64_t journal_us = 0;
    int64_t replay_us = 0;
    std::vector<int64_t> replay_step_us;
    size_t shadow_shared_bytes = 0;
    int64_t shadow_us = 0;
};

struct llama_layer_migration_progress {
    bool valid = false;
    bool transfer_ready = false;
    uint64_t active_frontier = 0;
    uint64_t candidate_frontier = 0;
    size_t queued_tokens = 0;
    size_t inflight_tokens = 0;
};

struct llama_decode_graph_stats {
    bool reused = false;
    bool parameters_match = false;
    int64_t build_us = 0;
    int64_t allocate_us = 0;
    int64_t inputs_us = 0;
    int64_t submit_us = 0;
};

struct llama_sched_reserve_stats {
    uint32_t graph_reserve_calls = 0;
    uint32_t validation_graph_builds = 0;
    int64_t synchronize_us = 0;
    int64_t setup_us = 0;
    int64_t fused_probe_us = 0;
    int64_t graph_input_us = 0;
    int64_t graph_build_us = 0;
    int64_t validation_graph_build_us = 0;
    int64_t backend_plan_us = 0;
    int64_t total_us = 0;
};

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params,
            const std::vector<ggml_backend_dev_t> & layer_devices = {});

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    ggml_backend_dev_t get_layer_device(int32_t il) const;

    // Synchronous reference for the experimental layer migration path.
    void migrate_layers_sync(int32_t first, int32_t end, ggml_backend_dev_t destination, bool fail_after_switch = false);

    size_t prepare_layer_migration_candidate(int32_t first, int32_t end, ggml_backend_dev_t destination, int64_t warmup_frontier = -1, bool prepare_transfer = false, bool prepare_replay = false, bool prepare_source_capture = false);
    const llama_decode_graph_stats & get_last_decode_graph_stats() const;

    uint64_t migrate_layers_async_begin(int32_t first, int32_t end, ggml_backend_dev_t destination,
            size_t transfer_chunk_bytes = 0, size_t journal_capacity = 0, bool gdn_migration = false, bool gdn_target_gpu = false);
    bool layer_migration_transfer_ready(uint64_t request_id);
    bool progress_layer_migration(uint64_t request_id);
    llama_layer_migration_progress get_layer_migration_progress(uint64_t request_id) const;
    bool migrate_layers_async_commit(uint64_t request_id, bool fail_after_switch = false);
    void migrate_layers_async_cancel(uint64_t request_id);
    bool enable_layer_migration_shadow(uint64_t request_id);
    bool warmup_layer_migration_candidate(uint64_t request_id, uint32_t n_steps = 3);
    bool enable_layer_migration_replay(uint64_t request_id, size_t capacity_tokens);
    bool replay_layer_migration(uint64_t request_id, int32_t fail_after_tokens = -1);

    const llama_layer_migration_stats & get_last_layer_migration_stats() const;
    const llama_sched_reserve_stats & get_last_sched_reserve_stats() const;

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_nextn_layer_offset(int32_t offset);
    void set_causal_attn(bool value);
    void set_warmup(bool value);

    bool set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch                    & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    void extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    //
    // graph
    //

public:
    uint32_t graph_max_nodes(uint32_t n_tokens) const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    struct placement_runtime {
        std::vector<ggml_backend_dev_t> layer_devices;
        std::vector<const llama_layer *> layers;
        llama_memory_hybrid::execution_view_ptr memory_view;
        uint64_t placement_epoch = 0;
        uint64_t generation = 0;
        uint64_t state_frontier = 0;
        bool state_ready = false;
        bool reserve_ready = false;
        bool graph_ready = false;
        bool sched_need_reserve = true;
        int32_t capture_layer = -1;
        int32_t prepared_gdn_layer = -1;
        uint64_t prepared_source_view_generation = 0;
        int32_t replay_first = 0;
        int32_t replay_end = -1;
        const std::vector<const llama_layer *> * graph_layers_override = nullptr;

        std::vector<ggml_backend_ptr> replay_backends;
        ggml_backend_t replay_cpu = nullptr;
        ggml_backend_sched_ptr sched;
        std::vector<size_t> backend_buf_exp_size;
        llm_graph_result_ptr gf_res_prev;
        llm_graph_result_ptr gf_res_reserve;
        std::unique_ptr<llama_memory_transfer> prepared_transfer;
        std::unique_ptr<placement_runtime> prepared_replay;
        std::unique_ptr<placement_runtime> prepared_source_capture;
    };

    struct pending_migration {
        uint64_t request_id = 0;
        uint64_t source_generation = 0;
        uint64_t frontier = 0;
        uint64_t checkpoint_frontier = 0;
        int32_t first = 0;
        int32_t end = 0;
        ggml_backend_dev_t source = nullptr;
        ggml_backend_dev_t destination = nullptr;
        llama_memory_hybrid::execution_view_ptr candidate_view;
        std::vector<llama_memory_layer_move_ptr> moves;
        int64_t total_start_us = 0;
        bool shadow_enabled = false;
        bool replay_enabled = false;
        bool gdn_enabled = false;
        bool gdn_capture_profile = false;
        bool journal_valid = true;
        size_t journal_capacity = 0;
        uint64_t source_view_generation = 0;
        struct async_capture {
            std::vector<float> packed;
            std::array<size_t, 5> sizes;
            size_t conv_bytes = 0;
            bool compare = false;
            std::vector<uint8_t> expected_conv;
            std::future<void> done;
        };
        struct hidden_entry {
            std::vector<float> hidden;
            std::vector<llama_pos> positions;
            llama_token token = LLAMA_TOKEN_NULL;
            bool has_token = false;
            std::vector<float> gdn_key, gdn_value, gdn_gate, gdn_beta;
            std::vector<uint8_t> gdn_conv;
            size_t gdn_dim = 0, gdn_key_heads = 0, gdn_value_heads = 0;
            bool gdn_ready = false;
            std::unique_ptr<async_capture> capture;
        };
        std::vector<hidden_entry> journal;
        std::unique_ptr<placement_runtime> replay_runtime;
        std::unique_ptr<llama_memory_transfer> transfer;
        uint64_t recorded_frontier = 0;
        size_t inflight_tokens = 0;
        struct gpu_transition {
            ggml_backend_ptr backend;
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buffer;
            ggml_tensor * transform = nullptr;
            ggml_tensor * zero_state = nullptr;
            ggml_tensor * identity_template = nullptr;
            ggml_tensor * zero_template = nullptr;
            size_t dim = 0, key_heads = 0, value_heads = 0, tokens = 0;
        };
        struct replay_result {
            uint64_t frontier = 0;
            size_t tokens = 0;
            size_t fences = 0;
            size_t compute_bytes = 0;
            size_t gdn_target_bytes = 0;
            size_t gdn_build_device_bytes = 0;
            size_t gdn_operator_bytes = 0;
            int64_t gdn_build_us = 0;
            bool gdn_chained = false;
            int64_t elapsed_us = 0;
            std::vector<int64_t> steps;
            std::unique_ptr<gpu_transition> reusable_gpu;
        };
        ggml_backend_ptr gdn_backend;
        std::future<replay_result> replay_work;
        struct gdn_build_result {
            std::unique_ptr<llama_gdn_transition> transition;
            std::unique_ptr<gpu_transition> gpu;
            std::vector<hidden_entry> entries;
            size_t device_bytes = 0;
            int64_t elapsed_us = 0;
        };
        std::unique_ptr<llama_gdn_transition> gdn_transition;
        std::unique_ptr<gpu_transition> gdn_gpu_transition;
        std::vector<hidden_entry> gdn_entries;
        std::future<gdn_build_result> gdn_build_work;
    };

    std::vector<ggml_backend_dev_t> migration_layer_devices(int32_t first, int32_t end, ggml_backend_dev_t destination) const;
    llama_decode_graph_stats last_decode_graph_stats;

    bool warmup_placement_runtime(placement_runtime & runtime, uint32_t n_steps, uint64_t warmup_frontier);
    std::unique_ptr<placement_runtime> create_layer_replay_runtime(const placement_runtime & candidate, int32_t first, int32_t end, bool isolate_backends);
    void prepare_layer_replay(pending_migration & pending);
    bool progress_layer_gdn(pending_migration & pending);
    void finish_layer_gdn_capture(pending_migration::hidden_entry & entry, bool wait);
    void poll_layer_gdn_capture(pending_migration & pending);
    void record_migration_gdn_tensor(ggml_tensor * tensor);
    pending_migration::replay_result apply_layer_gdn(pending_migration & pending,
            std::unique_ptr<llama_gdn_transition> transition, std::vector<pending_migration::hidden_entry> entries);
    pending_migration::gdn_build_result build_layer_gdn_gpu(ggml_backend_dev_t destination,
            std::unique_ptr<pending_migration::gpu_transition> transition, std::vector<pending_migration::hidden_entry> entries);
    pending_migration::replay_result apply_layer_gdn_gpu(pending_migration & pending,
            std::unique_ptr<pending_migration::gpu_transition> transition, std::vector<pending_migration::hidden_entry> entries);
    pending_migration::replay_result run_layer_replay(pending_migration & pending,
            std::vector<pending_migration::hidden_entry> & entries, int32_t fail_after_tokens);
    void publish_layer_replay(pending_migration & pending, const pending_migration::replay_result & result);

    placement_runtime & active_runtime();
    const placement_runtime & active_runtime() const;

    void validate_layer_devices(const std::vector<ggml_backend_dev_t> & devices) const;
    void validate_layer_backends(const llm_graph_result & result, const placement_runtime & runtime) const;
    void validate_candidate_backends();

    void sched_reserve(placement_runtime & runtime);
    llm_graph_result * process_ubatch(
                placement_runtime & runtime,
                const llama_ubatch & ubatch,
                    llm_graph_type gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);
    ggml_status graph_compute(placement_runtime & runtime, ggml_cgraph * gf, bool batched);
    bool process_shadow_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype);
    void record_migration_hidden(const llama_ubatch & ubatch, const llm_graph_result & result, bool early = false);
    ggml_cgraph * graph_reserve(
        placement_runtime & runtime,
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    llm_graph_params graph_params(
              const placement_runtime & runtime,
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb(const placement_runtime & runtime) const;

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    void resolve_fused_ops(placement_runtime & runtime, const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;
    std::unique_ptr<llama_model_context_guard> model_context_guard;

    std::vector<std::vector<ggml_backend_dev_t>> validated_layer_placements;
    std::unique_ptr<placement_runtime> runtime_active;
    std::unique_ptr<placement_runtime> runtime_candidate;
    std::unique_ptr<placement_runtime> runtime_rollback;
    std::unique_ptr<pending_migration> migration_pending;
    uint64_t next_runtime_generation = 1;
    uint64_t next_migration_request_id = 1;
    llama_layer_migration_stats last_layer_migration_stats;
    llama_sched_reserve_stats last_sched_reserve_stats;
    bool record_sched_reserve_stats = false;

    llama_cparams cparams;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};
