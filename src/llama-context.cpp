#include "llama-context.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-memory-hybrid.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"

#include <cinttypes>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>

//
// llama_context
//

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ar_probe = {
    /*.op               =*/ LLM_FUSED_OP_GDN_AR,
    /*.name             =*/ "fused Gated Delta Net (autoregressive)",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ch_probe = {
    /*.op               =*/ LLM_FUSED_OP_GDN_CH,
    /*.name             =*/ "fused Gated Delta Net (chunked)",
    /*.n_tokens_per_seq =*/ 16,
};

static const llm_fused_op_probe llm_fused_op_lid_probe = {
    /*.op               =*/ LLM_FUSED_OP_LIGHTNING_INDEXER,
    /*.name             =*/ "Lightning Indexer",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params,
        const std::vector<ggml_backend_dev_t> & layer_devices) :
    model(model),
    model_context_guard(std::make_unique<llama_model_context_guard>(model, !layer_devices.empty())),
    runtime_active(std::make_unique<placement_runtime>()),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd())) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    runtime_active->layer_devices = layer_devices;
    runtime_active->generation = next_runtime_generation++;

    if (!layer_devices.empty()) {
        if ((model.arch != LLM_ARCH_QWEN3NEXT && model.arch != LLM_ARCH_QWEN35MOE) || model.split_mode() != LLAMA_SPLIT_MODE_LAYER ||
                model.has_tensor_overrides() || hparams.no_alloc || hparams.vocab_only ||
                layer_devices.size() != hparams.n_layer() || params.n_seq_max != 1 || params.n_rs_seq != 0 ||
                !params.offload_kqv || params.ctx_other || params.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT) {
            throw std::invalid_argument("experimental placement requires a single-sequence Qwen hybrid layer-split context");
        }
        for (size_t il = 0; il < layer_devices.size(); ++il) {
            auto * dev = layer_devices[il];
            if (!dev || std::none_of(model.devices.begin(), model.devices.end(),
                    [dev](const llama_device & d) { return d.dev == dev; })) {
                throw std::invalid_argument("placement device is not a model device");
            }
            runtime_active->layers.push_back(&model.layer_on_device(il, dev));
        }
        validate_layer_devices(layer_devices);
        runtime_active->placement_epoch = 1;
    }

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && !llm_arch_supports_rs_rollback(model.arch)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;
    cparams.warmup                  = false;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        }
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
                  float mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    cparams.fused_gdn_ar = true;
    cparams.fused_gdn_ch = true;
    cparams.auto_fgdn    = false;

    cparams.fused_lid = true;
    cparams.auto_flid = false;

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload = params.op_offload;
    cparams.kv_unified = params.kv_unified;

    // initialized later
    cparams.pipeline_parallel = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.layer_device =*/ {},
            /*.independent_layers =*/ false,
        };
        if (!layer_devices.empty()) {
            params_mem.layer_device = [this](int32_t il) { return get_layer_device(il); };
            params_mem.independent_layers = true;
        }

        memory.reset(model.create_memory(params_mem, cparams));
        if (auto * mem = dynamic_cast<llama_memory_hybrid *>(memory.get())) {
            runtime_active->memory_view = mem->get_active_view();
            runtime_active->state_frontier = runtime_active->memory_view->frontier;
            runtime_active->state_ready = true;
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        runtime_active->backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            runtime_active->backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides();

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        sched_reserve();
        validate_candidate_backends();

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
}

llama_context::~llama_context() {
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();
    if (migration_pending) {
        for (auto & move : migration_pending->moves) {
            move->wait();
        }
        migration_pending.reset();
    }
    if (runtime_candidate && runtime_candidate->sched) {
        ggml_backend_sched_synchronize(runtime_candidate->sched.get());
    }
    for (auto * runtime : {runtime_active.get(), runtime_candidate.get(), runtime_rollback.get()}) {
        if (runtime) {
            runtime->prepared_transfer.reset();
            runtime->prepared_replay.reset();
        }
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.hparams.no_alloc && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = active_runtime().backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(active_runtime().sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

llama_context::placement_runtime & llama_context::active_runtime() {
    GGML_ASSERT(runtime_active);
    return *runtime_active;
}

const llama_context::placement_runtime & llama_context::active_runtime() const {
    GGML_ASSERT(runtime_active);
    return *runtime_active;
}

ggml_backend_dev_t llama_context::get_layer_device(int32_t il) const {
    const auto & runtime = active_runtime();
    return runtime.layer_devices.empty() ? model.dev_layer(il) : runtime.layer_devices.at(il);
}

void llama_context::validate_layer_devices(const std::vector<ggml_backend_dev_t> & devices) const {
    size_t previous = 0;
    for (auto * dev : devices) {
        auto it = std::find_if(model.devices.begin(), model.devices.end(),
                [dev](const llama_device & d) { return d.dev == dev; });
        if (it == model.devices.end() || size_t(it - model.devices.begin()) < previous) {
            throw std::invalid_argument("layer placement must preserve PP device order");
        }
        previous = it - model.devices.begin();
    }
}

void llama_context::validate_layer_backends(const llm_graph_result & result, const placement_runtime & runtime) const {
    if (runtime.layer_devices.empty()) {
        return;
    }
    auto * graph = result.get_gf();
    auto ** nodes = ggml_graph_nodes(graph);
    const int n_nodes = ggml_graph_n_nodes(graph);
    std::vector<std::pair<int, int>> ranges(runtime.layer_devices.size(), {n_nodes, -1});
    for (const auto & node : result.get_layer_nodes()) {
        const auto it = std::find(nodes, nodes + n_nodes, node.tensor);
        if (it == nodes + n_nodes) {
            continue;
        }
        const int index = it - nodes;
        auto & range = ranges.at(node.il);
        range.first = std::min(range.first, index);
        range.second = std::max(range.second, index);
    }
    int previous_end = -1;
    for (size_t il = 0; il < ranges.size(); ++il) {
        const auto range = ranges[il];
        if (runtime.replay_end >= 0 && (int32_t(il) < runtime.replay_first || int32_t(il) >= runtime.replay_end)) {
            if (range.first <= range.second) {
                throw std::runtime_error("replay graph contains an out-of-range layer");
            }
            continue;
        }
        if (range.first > range.second || range.first <= previous_end) {
            throw std::runtime_error(format("experimental layer %zu has no isolated graph range", il));
        }
        for (int i = range.first; i <= range.second; ++i) {
            auto * tensor = nodes[i];
            if (tensor->op == GGML_OP_NONE || tensor->op == GGML_OP_RESHAPE || tensor->op == GGML_OP_VIEW ||
                    tensor->op == GGML_OP_PERMUTE || tensor->op == GGML_OP_TRANSPOSE) {
                continue;
            }
            auto * backend = ggml_backend_sched_get_tensor_backend(runtime.sched.get(), tensor);
            auto * actual = backend ? ggml_backend_get_device(backend) : nullptr;
            auto * expected = runtime.layer_devices.at(il);
            if (actual != expected) {
                throw std::runtime_error(format("experimental layer %zu node '%s' fell back from %s to %s", il,
                        ggml_get_name(tensor), ggml_backend_dev_name(expected), actual ? ggml_backend_dev_name(actual) : "none"));
            }
        }
        previous_end = range.second;
    }
}

void llama_context::validate_candidate_backends() {
    auto * mem = dynamic_cast<llama_memory_hybrid *>(memory.get());
    const auto & active = active_runtime();
    if (active.layer_devices.empty() || !mem) {
        return;
    }

    const auto available = [&](int32_t il, ggml_backend_dev_t dev) {
        const auto devices = model.layer_devices_available(il);
        return std::find(devices.begin(), devices.end(), dev) != devices.end();
    };

    validated_layer_placements = {active.layer_devices};
    std::vector<std::vector<ggml_backend_dev_t>> candidates;
    for (size_t run_first = 0; run_first < active.layer_devices.size();) {
        size_t run_end = run_first + 1;
        while (run_end < active.layer_devices.size() && active.layer_devices[run_end] == active.layer_devices[run_first]) {
            ++run_end;
        }

        const auto dev_it = std::find_if(model.devices.begin(), model.devices.end(),
                [&](const llama_device & d) { return d.dev == active.layer_devices[run_first]; });
        const size_t dev_index = dev_it - model.devices.begin();
        if (dev_index + 1 < model.devices.size()) {
            auto forward = active.layer_devices;
            auto * destination = model.devices[dev_index + 1].dev;
            for (size_t first = run_end; first > run_first && available(first - 1, destination);) {
                forward[--first] = destination;
                candidates.push_back(forward);
            }
        }
        if (dev_index > 0) {
            auto reverse = active.layer_devices;
            auto * destination = model.devices[dev_index - 1].dev;
            for (size_t end = run_first; end < run_end && available(end, destination); ++end) {
                reverse[end] = destination;
                candidates.push_back(reverse);
            }
        }
        run_first = run_end;
    }

    for (const auto & candidate : candidates) {
        placement_runtime runtime;
        runtime.layer_devices = candidate;
        runtime.layers = active.layers;
        runtime.placement_epoch = active.placement_epoch + 1;
        runtime.generation = next_runtime_generation++;
        runtime.backend_buf_exp_size.assign(backend_ptrs.size(), 0);
        runtime.memory_view = mem->clone_active_view(candidate);
        runtime.state_frontier = runtime.memory_view->frontier;
        runtime.state_ready = true;

        std::vector<llama_memory_layer_move_ptr> moves;
        for (size_t il = 0; il < candidate.size(); ++il) {
            if (candidate[il] == active.layer_devices[il]) {
                continue;
            }
            runtime.layers[il] = &model.layer_on_device(il, candidate[il]);
            moves.push_back(mem->prepare_layer_move(il, candidate[il]));
        }

        const auto saved_cparams = cparams;
        try {
            sched_reserve(runtime);
        } catch (...) {
            const auto failure = std::current_exception();
            cparams = saved_cparams;
            std::rethrow_exception(failure);
        }
        cparams = saved_cparams;
        validated_layer_placements.push_back(candidate);
    }
}

void llama_context::migrate_layers_sync(
        int32_t first, int32_t end, ggml_backend_dev_t destination, bool fail_after_switch) {
    const auto request_id = migrate_layers_async_begin(first, end, destination);
    if (!migrate_layers_async_commit(request_id, fail_after_switch)) {
        throw std::runtime_error("synchronous migration became stale");
    }
}

std::vector<ggml_backend_dev_t> llama_context::migration_layer_devices(
        int32_t first, int32_t end, ggml_backend_dev_t destination) const {
    const auto & active = active_runtime();
    if (active.layer_devices.empty() || first < 0 || first >= end || size_t(end) > active.layer_devices.size()) {
        throw std::invalid_argument("invalid experimental layer migration interval");
    }
    const auto source = active.layer_devices[first];
    auto next_devices = active.layer_devices;
    for (int32_t il = first; il < end; ++il) {
        if (active.layer_devices[il] != source || source == destination) {
            throw std::invalid_argument("migration must move a single PP stage interval to another device");
        }
        next_devices[il] = destination;
    }
    validate_layer_devices(next_devices);
    const auto device_index = [&](ggml_backend_dev_t dev) {
        return std::find_if(model.devices.begin(), model.devices.end(),
                [dev](const llama_device & d) { return d.dev == dev; }) - model.devices.begin();
    };
    if (std::abs(device_index(source) - device_index(destination)) != 1) {
        throw std::invalid_argument("migration destination must be an adjacent PP device");
    }
    if (std::find(validated_layer_placements.begin(), validated_layer_placements.end(), next_devices) ==
            validated_layer_placements.end()) {
        throw std::invalid_argument("migration layout was not validated before generation");
    }

    return next_devices;
}

size_t llama_context::prepare_layer_migration_candidate(
        int32_t first, int32_t end, ggml_backend_dev_t destination, int64_t warmup_frontier, bool prepare_transfer, bool prepare_replay, bool prepare_source_capture) {
    if (migration_pending) {
        throw std::runtime_error("another layer migration is pending");
    }
    auto * mem = dynamic_cast<llama_memory_hybrid *>(memory.get());
    if (!mem || !mem->is_append_only()) {
        throw std::invalid_argument("candidate preparation requires append-only hybrid memory");
    }
    if (prepare_replay && (!prepare_transfer || warmup_frontier < 0)) {
        throw std::invalid_argument("prepared replay requires transfer preparation and a warmup frontier");
    }
    auto devices = migration_layer_devices(first, end, destination);
    synchronize();
    std::vector<llama_memory_layer_move_ptr> moves;
    for (int32_t il = first; il < end; ++il) {
        moves.push_back(mem->prepare_layer_move(il, destination));
    }
    if (!runtime_candidate || runtime_candidate->layer_devices != devices) {
        runtime_candidate = std::make_unique<placement_runtime>();
        runtime_candidate->layer_devices = devices;
        runtime_candidate->layers = active_runtime().layers;
        for (int32_t il = first; il < end; ++il) {
            runtime_candidate->layers[il] = &model.layer_on_device(il, destination);
        }
        runtime_candidate->placement_epoch = active_runtime().placement_epoch + 1;
        runtime_candidate->generation = next_runtime_generation++;
        runtime_candidate->backend_buf_exp_size.assign(backend_ptrs.size(), 0);
    }
    runtime_candidate->prepared_transfer.reset();
    runtime_candidate->prepared_replay.reset();
    runtime_candidate->prepared_source_capture.reset();
    runtime_candidate->placement_epoch = active_runtime().placement_epoch + 1;
    runtime_candidate->memory_view = mem->clone_active_view(devices);
    runtime_candidate->state_ready = false;
    runtime_candidate->state_frontier = runtime_candidate->memory_view->frontier;
    sched_reserve(*runtime_candidate);
    if (warmup_frontier >= 0) {
        if (uint64_t(warmup_frontier) < runtime_candidate->memory_view->frontier ||
                uint64_t(warmup_frontier) + 3 > cparams.n_ctx || cparams.n_seq_max != 1 || cparams.cb_eval) {
            throw std::invalid_argument("invalid candidate warmup frontier");
        }
        warmup_placement_runtime(*runtime_candidate, 3, warmup_frontier);
        active_runtime().capture_layer = first;
    }
    if (prepare_replay) {
        auto replay = create_layer_replay_runtime(*runtime_candidate, first, end, true);
        warmup_placement_runtime(*replay, 3, warmup_frontier);
        runtime_candidate->prepared_replay = std::move(replay);
    }
    if (prepare_source_capture && prepare_replay && std::getenv("LLAMA_PP_GDN_PACK_CAPTURE") && std::getenv("LLAMA_PP_GDN_PACK_PREWARM") &&
            model.arch == LLM_ARCH_QWEN35MOE && end == first + 1 && model.hparams.is_recr(first)) {
        auto source_capture = std::make_unique<placement_runtime>();
        auto & active = active_runtime();
        source_capture->layer_devices = active.layer_devices;
        source_capture->layers = active.layers;
        source_capture->graph_layers_override = &active.layers;
        source_capture->placement_epoch = active.placement_epoch;
        source_capture->generation = active.generation;
        source_capture->memory_view = mem->clone_active_view();
        source_capture->prepared_source_view_generation = active.memory_view->generation;
        source_capture->state_frontier = source_capture->memory_view->frontier;
        source_capture->backend_buf_exp_size.assign(backend_ptrs.size(), 0);
        sched_reserve(*source_capture);
        source_capture->capture_layer = first;
        source_capture->prepared_gdn_layer = first;
        warmup_placement_runtime(*source_capture, 3, warmup_frontier);
        runtime_candidate->prepared_source_capture = std::move(source_capture);
    }
    if (prepare_transfer) {
        std::vector<std::pair<ggml_tensor *, ggml_tensor *>> tensors;
        for (int32_t il = first; il < end; ++il) {
            const auto src = mem->layer_state_tensors(il);
            const auto dst = mem->layer_state_tensors(runtime_candidate->memory_view, il);
            if (src.size() != dst.size()) {
                throw std::runtime_error("prepared transfer tensor count mismatch");
            }
            for (size_t i = 0; i < src.size(); ++i) {
                tensors.emplace_back(src[i], dst[i]);
            }
        }
        runtime_candidate->prepared_transfer = std::make_unique<llama_memory_transfer>(tensors, 65536);
        runtime_candidate->prepared_transfer->prepare_worker();
    }
    size_t bytes = 0;
    for (size_t size : runtime_candidate->backend_buf_exp_size) {
        bytes += size;
    }
    if (runtime_candidate->prepared_replay) {
        const auto & replay = *runtime_candidate->prepared_replay;
        for (const auto & backend : replay.replay_backends) {
            bytes += ggml_backend_sched_get_buffer_size(replay.sched.get(), backend.get());
        }
    }
    if (runtime_candidate->prepared_source_capture) {
        for (auto * backend : backend_ptrs) {
            bytes += ggml_backend_sched_get_buffer_size(runtime_candidate->prepared_source_capture->sched.get(), backend);
        }
    }
    return bytes;
}

const llama_decode_graph_stats & llama_context::get_last_decode_graph_stats() const {
    return last_decode_graph_stats;
}

uint64_t llama_context::migrate_layers_async_begin(
        int32_t first, int32_t end, ggml_backend_dev_t destination,
        size_t transfer_chunk_bytes, size_t journal_capacity, bool gdn_migration, bool gdn_target_gpu) {
    if (migration_pending) {
        throw std::runtime_error("another layer migration is pending");
    }
    if (transfer_chunk_bytes && (journal_capacity == 0 || cparams.n_seq_max != 1 || cparams.cb_eval ||
            model.hparams.n_embd_inp() != model.hparams.n_embd || model.hparams.f_embedding_scale != 0.0f || !loras->empty())) {
        throw std::invalid_argument("background migration requires single-sequence replay");
    }
    last_layer_migration_stats = {};
    const int64_t total_start_us = ggml_time_us();
    auto & active = active_runtime();
    if (active.layer_devices.empty() || first < 0 || first >= end || size_t(end) > active.layer_devices.size()) {
        throw std::invalid_argument("invalid experimental layer migration interval");
    }
    if (opt_ctx || !sampling.samplers.empty() || cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT ||
            cparams.embeddings_nextn || cparams.n_rs_seq != 0) {
        throw std::invalid_argument("layer migration requires ordinary host-sampled inference");
    }
    auto * mem = dynamic_cast<llama_memory_hybrid *>(memory.get());
    if (!mem) {
        throw std::runtime_error("layer migration requires hybrid memory");
    }
    if (!mem->is_append_only()) {
        throw std::invalid_argument("layer migration requires append-only state");
    }
    const bool gdn_enabled = transfer_chunk_bytes && (gdn_migration || std::getenv("LLAMA_PP_GDN_MIGRATION"));
    if (gdn_enabled && (model.arch != LLM_ARCH_QWEN35MOE || end != first + 1 || !model.hparams.is_recr(first))) {
        throw std::invalid_argument("GDN migration requires one Qwen35MoE recurrent layer");
    }
    const auto source = active.layer_devices[first];
    auto next_devices = migration_layer_devices(first, end, destination);
    auto next_layers = active.layers;
    for (int32_t il = first; il < end; ++il) {
        next_layers[il] = &model.layer_on_device(il, destination);
    }

    const int64_t synchronize_start_us = ggml_time_us();
    synchronize();
    last_layer_migration_stats.synchronize_us = ggml_time_us() - synchronize_start_us;

    auto candidate_view = mem->clone_active_view(next_devices);
    const uint64_t candidate_frontier = candidate_view->frontier;

    const int64_t prepare_start_us = ggml_time_us();
    auto pending = std::make_unique<pending_migration>();
    pending->request_id = next_migration_request_id++;
    pending->source_generation = active.generation;
    pending->source_view_generation = active.memory_view->generation;
    pending->gdn_enabled = gdn_enabled;
    pending->gdn_capture_profile = gdn_enabled && std::getenv("LLAMA_PP_GDN_CAPTURE_PROFILE");
    pending->frontier = candidate_frontier;
    pending->checkpoint_frontier = candidate_frontier;
    pending->recorded_frontier = candidate_frontier;
    pending->first = first;
    pending->end = end;
    pending->source = source;
    pending->destination = destination;
    pending->candidate_view = candidate_view;
    pending->total_start_us = total_start_us;
    for (int32_t il = first; il < end; ++il) {
        pending->moves.push_back(mem->prepare_layer_move(il, destination));
        last_layer_migration_stats.kv_bytes += pending->moves.back()->kv_bytes();
        last_layer_migration_stats.kv_valid_bytes += pending->moves.back()->kv_valid_bytes();
        last_layer_migration_stats.recurrent_bytes += pending->moves.back()->recurrent_bytes();
    }
    const auto find_backend = [&](ggml_backend_dev_t dev) -> ggml_backend_t {
        const auto it = std::find_if(backends.begin(), backends.end(), [dev](const ggml_backend_ptr & backend) {
            return ggml_backend_get_device(backend.get()) == dev;
        });
        return it == backends.end() ? nullptr : it->get();
    };
    auto * backend_src = find_backend(source);
    auto * backend_dst = find_backend(destination);
    if (!backend_src || !backend_dst) {
        throw std::runtime_error("migration backend is not initialized");
    }
    if (gdn_enabled && (gdn_target_gpu || std::getenv("LLAMA_PP_GDN_GPU_APPLY"))) {
        pending->gdn_backend.reset(ggml_backend_dev_init(destination, nullptr));
        if (!pending->gdn_backend) {
            throw std::runtime_error("cannot initialize GDN target backend");
        }
    }
    if (transfer_chunk_bytes) {
        std::vector<std::pair<ggml_tensor *, ggml_tensor *>> tensors;
        for (int32_t il = first; il < end; ++il) {
            const auto src = mem->layer_state_tensors(il);
            const auto dst = mem->layer_state_tensors(candidate_view, il);
            if (src.size() != dst.size()) {
                throw std::runtime_error("migration snapshot tensor count mismatch");
            }
            for (size_t i = 0; i < src.size(); ++i) {
                tensors.emplace_back(src[i], dst[i]);
            }
        }
        const int64_t snapshot_start = ggml_time_us();
        if (runtime_candidate && runtime_candidate->layer_devices == next_devices &&
                runtime_candidate->prepared_transfer && runtime_candidate->prepared_transfer->matches(tensors)) {
            pending->transfer = std::move(runtime_candidate->prepared_transfer);
            pending->transfer->capture(transfer_chunk_bytes);
            last_layer_migration_stats.prepared_checkpoint = true;
        } else {
            pending->transfer = std::make_unique<llama_memory_transfer>(tensors, transfer_chunk_bytes);
        }
        last_layer_migration_stats.snapshot_us = ggml_time_us() - snapshot_start;
        pending->journal_capacity = journal_capacity;
        pending->replay_enabled = true;
    } else {
        for (auto & move : pending->moves) {
            move->copy_async(backend_src, backend_dst);
            last_layer_migration_stats.copy_us += move->copy_us();
        }
    }
    last_layer_migration_stats.prepare_us = ggml_time_us() - prepare_start_us;

    if (!runtime_candidate || runtime_candidate->layer_devices != next_devices) {
        runtime_candidate = std::make_unique<placement_runtime>();
        runtime_candidate->layer_devices = next_devices;
        runtime_candidate->layers = next_layers;
        runtime_candidate->backend_buf_exp_size.assign(backend_ptrs.size(), 0);
    }
    runtime_candidate->prepared_transfer.reset();
    if (pending->transfer && runtime_candidate->prepared_replay &&
            runtime_candidate->prepared_replay->replay_first == first && runtime_candidate->prepared_replay->replay_end == end) {
        pending->replay_runtime = std::move(runtime_candidate->prepared_replay);
        pending->replay_runtime->memory_view = candidate_view;
        pending->replay_runtime->placement_epoch = active.placement_epoch + 1;
        last_layer_migration_stats.prepared_replay = true;
    }
    runtime_candidate->prepared_replay.reset();
    runtime_candidate->memory_view = candidate_view;
    runtime_candidate->placement_epoch = active.placement_epoch + 1;
    runtime_candidate->generation = next_runtime_generation++;
    runtime_candidate->state_frontier = candidate_frontier;
    runtime_candidate->state_ready = !pending->transfer;

    const int64_t reserve_start_us = ggml_time_us();
    last_layer_migration_stats.reserve_calls = runtime_candidate->sched_need_reserve ? 1 : 0;
    try {
        sched_reserve(*runtime_candidate);
    } catch (...) {
        for (auto & move : pending->moves) {
            move->wait();
        }
        runtime_candidate->state_ready = false;
        runtime_candidate->reserve_ready = false;
        runtime_candidate->sched_need_reserve = true;
        throw;
    }
    last_layer_migration_stats.reserve_us = ggml_time_us() - reserve_start_us;

    if (pending->transfer) {
        const int64_t launch_start = ggml_time_us();
        pending->transfer->start();
        last_layer_migration_stats.transfer_launch_us = ggml_time_us() - launch_start;
    }
    if (gdn_enabled && runtime_candidate->prepared_source_capture) {
        auto & prepared = *runtime_candidate->prepared_source_capture;
        if (prepared.prepared_gdn_layer != first || prepared.layer_devices != active.layer_devices || prepared.generation != active.generation ||
                prepared.prepared_source_view_generation != active.memory_view->generation ||
                prepared.placement_epoch != active.placement_epoch || prepared.graph_layers_override != &active.layers) {
            throw std::runtime_error("prepared source capture does not match the active runtime");
        }
        ggml_backend_sched_synchronize(active.sched.get());
        std::swap(active.sched, prepared.sched);
        std::swap(active.gf_res_prev, prepared.gf_res_prev);
        std::swap(active.gf_res_reserve, prepared.gf_res_reserve);
        std::swap(active.backend_buf_exp_size, prepared.backend_buf_exp_size);
        LLAMA_LOG_INFO("%s: activated prepared source capture for layer %d\n", __func__, first);
    }
    runtime_candidate->prepared_source_capture.reset();
    const auto request_id = pending->request_id;
    migration_pending = std::move(pending);
    return request_id;
}

bool llama_context::layer_migration_transfer_ready(uint64_t request_id) {
    if (!migration_pending || migration_pending->request_id != request_id || !runtime_candidate ||
            !migration_pending->journal_valid) {
        return false;
    }
    auto & pending = *migration_pending;
    if (!pending.transfer) {
        return runtime_candidate->state_ready;
    }
    if (const char * hold = std::getenv("LLAMA_PP_HOLD_TRANSFER_TOKENS")) {
        const int count = std::max(0, std::atoi(hold));
        if (pending.recorded_frontier < pending.checkpoint_frontier + uint64_t(count)) {
            return false;
        }
    }
    if (!pending.transfer->ready()) {
        return false;
    }
    runtime_candidate->state_ready = pending.transfer->wait();
    return runtime_candidate->state_ready;
}

bool llama_context::migrate_layers_async_commit(uint64_t request_id, bool fail_after_switch) {
    if (!migration_pending || migration_pending->request_id != request_id) {
        throw std::invalid_argument("unknown layer migration request");
    }
    auto * mem = dynamic_cast<llama_memory_hybrid *>(memory.get());
    GGML_ASSERT(mem);
    auto & pending = *migration_pending;
    if (pending.transfer && !progress_layer_migration(request_id)) {
        return false;
    }

    for (auto & move : pending.moves) {
        move->wait();
    }

    const auto & active = active_runtime();
    if (active.generation != pending.source_generation || active.memory_view->generation != pending.source_view_generation ||
            active.memory_view->frontier != pending.frontier || !mem->is_append_only() || !pending.journal_valid) {
        runtime_candidate->state_ready = false;
        migration_pending.reset();
        return false;
    }
    if (!runtime_candidate->state_ready || !runtime_candidate->reserve_ready ||
            runtime_candidate->state_frontier != active.memory_view->frontier ||
            runtime_candidate->memory_view->frontier != active.memory_view->frontier) {
        throw std::runtime_error("candidate runtime is not ready at the active frontier");
    }

    const int64_t switch_start_us = ggml_time_us();
    for (auto & move : pending.moves) {
        move->swap();
    }
    mem->exchange_active_view(pending.candidate_view, pending.frontier);
    runtime_candidate->memory_view = mem->get_active_view();
    runtime_active->memory_view = pending.candidate_view;
    runtime_rollback = std::move(runtime_active);
    runtime_active = std::move(runtime_candidate);
    last_layer_migration_stats.switch_us = ggml_time_us() - switch_start_us;
    try {
        if (fail_after_switch) {
            throw std::runtime_error("injected migration failure after placement switch");
        }
    } catch (...) {
        const auto failure = std::current_exception();
        runtime_candidate = std::move(runtime_active);
        runtime_active = std::move(runtime_rollback);
        for (auto & move : pending.moves) {
            move->swap();
        }
        mem->exchange_active_view(pending.candidate_view, pending.frontier);
        runtime_active->memory_view = mem->get_active_view();
        runtime_candidate->memory_view = pending.candidate_view;
        migration_pending.reset();
        std::rethrow_exception(failure);
    }
    runtime_candidate = std::move(runtime_rollback);
    last_layer_migration_stats.total_us = ggml_time_us() - pending.total_start_us;
    LLAMA_LOG_INFO("%s: layers [%d, %d) moved from %s to %s, epoch %" PRIu64 "\n", __func__,
            pending.first, pending.end, ggml_backend_dev_name(pending.source), ggml_backend_dev_name(pending.destination), active_runtime().placement_epoch);
    migration_pending.reset();
    return true;
}

void llama_context::migrate_layers_async_cancel(uint64_t request_id) {
    if (!migration_pending || migration_pending->request_id != request_id) {
        throw std::invalid_argument("unknown layer migration request");
    }
    for (auto & move : migration_pending->moves) {
        move->wait();
    }
    if (runtime_candidate) {
        runtime_candidate->state_ready = false;
    }
    migration_pending.reset();
}

bool llama_context::enable_layer_migration_shadow(uint64_t request_id) {
    if (!migration_pending || migration_pending->request_id != request_id || !runtime_candidate || migration_pending->replay_enabled) {
        return false;
    }
    for (auto & move : migration_pending->moves) {
        move->wait();
    }
    if (active_runtime().generation != migration_pending->source_generation ||
            active_runtime().memory_view->frontier != migration_pending->frontier ||
            runtime_candidate->memory_view->frontier != migration_pending->frontier ||
            !runtime_candidate->state_ready || !runtime_candidate->reserve_ready) {
        return false;
    }
    migration_pending->shadow_enabled = true;
    return true;
}

bool llama_context::enable_layer_migration_replay(uint64_t request_id, size_t capacity_tokens) {
    if (!migration_pending || migration_pending->request_id != request_id || !runtime_candidate ||
            migration_pending->shadow_enabled || migration_pending->replay_enabled || capacity_tokens == 0 ||
            cparams.n_seq_max != 1 || model.hparams.n_embd_inp() != model.hparams.n_embd ||
            model.hparams.f_embedding_scale != 0.0f || !loras->empty()) {
        return false;
    }
    auto & pending = *migration_pending;
    for (auto & move : pending.moves) {
        move->wait();
    }
    if (active_runtime().memory_view->frontier != pending.frontier ||
            active_runtime().generation != pending.source_generation ||
            active_runtime().memory_view->generation != pending.source_view_generation ||
            !dynamic_cast<llama_memory_hybrid *>(memory.get())->is_append_only() ||
            !runtime_candidate->state_ready) {
        return false;
    }
    pending.journal_capacity = capacity_tokens;
    pending.replay_enabled = true;
    return true;
}

static int llama_gdn_capture_kind(const ggml_tensor * tensor, int layer) {
    const std::string suffix = "-" + std::to_string(layer);
    const std::string name = tensor->name;
    if (name == "k_conv_predelta" + suffix) return 1;
    if (name == "v_conv_predelta" + suffix) return 2;
    if (name == "gate" + suffix) return 3;
    if (name == "beta_sigmoid" + suffix) return 4;
    return 0;
}

void llama_context::record_migration_gdn_tensor(ggml_tensor * tensor) {
    auto & pending = *migration_pending;
    if (!pending.gdn_enabled || pending.journal.empty()) {
        throw std::runtime_error("GDN input captured without a pending token");
    }
    auto & entry = pending.journal.back();
    const int kind = llama_gdn_capture_kind(tensor, pending.first);
    if (!kind || tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor)) {
        throw std::runtime_error("invalid GDN input tensor");
    }
    auto & values = kind == 1 ? entry.gdn_key : kind == 2 ? entry.gdn_value : kind == 3 ? entry.gdn_gate : entry.gdn_beta;
    values.resize(ggml_nelements(tensor));
    const int64_t capture_start = pending.gdn_capture_profile ? ggml_time_us() : 0;
    ggml_backend_tensor_get(tensor, values.data(), 0, ggml_nbytes(tensor));
    if (pending.gdn_capture_profile) {
        last_layer_migration_stats.gdn_capture_us[kind - 1] += ggml_time_us() - capture_start;
        ++last_layer_migration_stats.gdn_capture_calls[kind - 1];
    }
    if (kind == 1) {
        entry.gdn_dim = tensor->ne[0];
        entry.gdn_key_heads = tensor->ne[1];
    } else if (kind == 2) {
        entry.gdn_value_heads = tensor->ne[1];
    }
    last_layer_migration_stats.gdn_input_bytes += ggml_nbytes(tensor);
}

void llama_context::finish_layer_gdn_capture(pending_migration::hidden_entry & entry, bool wait) {
    if (!entry.capture || (!wait && entry.capture->done.wait_for(std::chrono::seconds(0)) != std::future_status::ready)) {
        return;
    }
    auto & capture = *entry.capture;
    capture.done.get();
    size_t offset = 0;
    auto unpack = [&](std::vector<float> & dst, size_t n) {
        if (capture.compare && (dst.size() != n || memcmp(dst.data(), capture.packed.data() + offset, n * sizeof(float)) != 0)) {
            throw std::runtime_error("asynchronous GDN capture differs from callback capture");
        }
        dst.assign(capture.packed.begin() + offset, capture.packed.begin() + offset + n);
        offset += n;
    };
    unpack(entry.gdn_key, capture.sizes[0]);
    unpack(entry.gdn_value, capture.sizes[1]);
    unpack(entry.gdn_gate, capture.sizes[2]);
    unpack(entry.gdn_beta, capture.sizes[3]);
    entry.gdn_conv.resize(capture.sizes[4] * sizeof(float));
    memcpy(entry.gdn_conv.data(), capture.packed.data() + offset, entry.gdn_conv.size());
    if (capture.compare && entry.gdn_conv != capture.expected_conv) {
        throw std::runtime_error("asynchronous GDN convolution differs from state");
    }
    if (capture.compare) {
        LLAMA_LOG_INFO("%s: asynchronous GDN inputs and convolution match at position %d\n", __func__, entry.positions[0]);
    }
    if (!entry.gdn_dim || entry.gdn_key.size() != entry.gdn_dim * entry.gdn_key_heads ||
            entry.gdn_value.size() != entry.gdn_dim * entry.gdn_value_heads ||
            entry.gdn_gate.size() != entry.gdn_value_heads || entry.gdn_beta.size() != entry.gdn_value_heads ||
            entry.gdn_conv.size() != capture.conv_bytes) {
        throw std::runtime_error("invalid asynchronous GDN capture");
    }
    entry.capture.reset();
    entry.gdn_ready = true;

}

void llama_context::poll_layer_gdn_capture(pending_migration & pending) {
    for (auto & entry : pending.journal) {
        finish_layer_gdn_capture(entry, false);
    }
}

void llama_context::record_migration_hidden(const llama_ubatch & ubatch, const llm_graph_result & result, bool early) {
    if (!migration_pending || !migration_pending->replay_enabled || !migration_pending->journal_valid) {
        return;
    }
    auto & pending = *migration_pending;
    if (!early && pending.transfer && ubatch.n_tokens == 1 &&
            pending.recorded_frontier == uint64_t(ubatch.pos[0]) + 1) {
        if (pending.gdn_enabled) {
            poll_layer_gdn_capture(pending);
            auto * capture_backend = result.t_gdn_capture ? ggml_backend_sched_get_tensor_backend(active_runtime().sched.get(), result.t_gdn_capture) : nullptr;
            const bool async_capture = std::getenv("LLAMA_PP_GDN_ASYNC_CAPTURE") && std::getenv("LLAMA_PP_GDN_PACK_COPY") &&
                    capture_backend &&
                    strncmp(ggml_backend_name(capture_backend), "RPC", 3) == 0;
            if (async_capture) {
                size_t outstanding = 0;
                pending_migration::async_capture * oldest = nullptr;
                for (auto & item : pending.journal) {
                    if (item.capture) {
                        ++outstanding;
                        if (!oldest) oldest = item.capture.get();
                    }
                }
                const size_t limit = pending.replay_work.valid() && std::getenv("LLAMA_PP_GDN_ASYNC_CHAIN") ? 3 : 4;
                if (outstanding >= limit) {
                    const int64_t wait_start = ggml_time_us();
                    oldest->done.wait();
                    ++last_layer_migration_stats.gdn_async_waits;
                    last_layer_migration_stats.gdn_async_wait_us += ggml_time_us() - wait_start;
                    poll_layer_gdn_capture(pending);
                }
                auto & entry = pending.journal.back();
                auto * tensor = result.t_gdn_capture;
                auto * device = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
                if (device != active_runtime().layer_devices.at(pending.first)) {
                    throw std::runtime_error("packed GDN capture is not on the source device");
                }
                const auto & sizes = result.gdn_capture_sizes;
                const size_t total = sizes[0] + sizes[1] + sizes[2] + sizes[3] + sizes[4];
                if (ggml_nelements(tensor) != int64_t(total)) {
                    throw std::runtime_error("invalid packed GDN capture size");
                }
                auto * hybrid = dynamic_cast<llama_memory_hybrid *>(memory.get());
                const auto tensors = hybrid->layer_state_tensors(pending.first);
                if (tensors.size() != 2) {
                    throw std::runtime_error("unexpected GDN migration state");
                }
                auto capture = std::make_unique<pending_migration::async_capture>();
                capture->packed.resize(total);
                std::copy(sizes.begin(), sizes.end(), capture->sizes.begin());
                capture->conv_bytes = ggml_nbytes(tensors[0]);
                capture->compare = std::getenv("LLAMA_PP_GDN_PACK_COMPARE") != nullptr;
                if (capture->compare) {
                    capture->expected_conv.resize(capture->conv_bytes);
                    ggml_backend_tensor_get(tensors[0], capture->expected_conv.data(), 0, capture->conv_bytes);
                }
                entry.gdn_dim = result.gdn_capture_dim;
                entry.gdn_key_heads = result.gdn_capture_key_heads;
                entry.gdn_value_heads = result.gdn_capture_value_heads;
                auto * event = ggml_backend_event_new(device);
                if (!event) {
                    throw std::runtime_error("RPC GDN capture event unavailable");
                }
                ggml_backend_tensor_get_async(capture_backend, tensor, capture->packed.data(), 0, total * sizeof(float));
                ggml_backend_event_record(event, capture_backend);
                try {
                    capture->done = std::async(std::launch::async, [event]() {
                        ggml_backend_event_synchronize(event);
                        ggml_backend_event_free(event);
                    });
                } catch (...) {
                    ggml_backend_event_synchronize(event);
                    ggml_backend_event_free(event);
                    throw;
                }
                entry.capture = std::move(capture);
                ++last_layer_migration_stats.gdn_async_reads;
                last_layer_migration_stats.gdn_input_bytes += (std::getenv("LLAMA_PP_GDN_PACK_COMPARE") ? sizes[4] : total) * sizeof(float);
                progress_layer_migration(pending.request_id);
                return;
            }
            auto & entry = pending.journal.back();
            if (result.t_gdn_capture) {
                auto * capture_device = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(result.t_gdn_capture->buffer));
                if (capture_device != active_runtime().layer_devices.at(pending.first)) {
                    throw std::runtime_error("packed GDN capture is not on the source device");
                }
                const auto & sizes = result.gdn_capture_sizes;
                const size_t total = sizes[0] + sizes[1] + sizes[2] + sizes[3] + sizes[4];
                if (ggml_nelements(result.t_gdn_capture) != int64_t(total)) {
                    throw std::runtime_error("invalid packed GDN capture size");
                }
                std::vector<float> packed(total);
                ggml_backend_tensor_get(result.t_gdn_capture, packed.data(), 0, total * sizeof(float));
                size_t offset = 0;
                auto unpack = [&](std::vector<float> & dst, size_t n) {
                    std::vector<float> values(packed.begin() + offset, packed.begin() + offset + n);
                    offset += n;
                    if (std::getenv("LLAMA_PP_GDN_PACK_COMPARE") &&
                            (dst.size() != values.size() || memcmp(dst.data(), values.data(), n * sizeof(float)) != 0)) {
                        throw std::runtime_error("packed GDN capture differs from callback capture");
                    }
                    dst = std::move(values);
                };
                unpack(entry.gdn_key, sizes[0]);
                unpack(entry.gdn_value, sizes[1]);
                unpack(entry.gdn_gate, sizes[2]);
                unpack(entry.gdn_beta, sizes[3]);
                entry.gdn_dim = result.gdn_capture_dim;
                entry.gdn_key_heads = result.gdn_capture_key_heads;
                entry.gdn_value_heads = result.gdn_capture_value_heads;
                entry.gdn_conv.resize(sizes[4] * sizeof(float));
                memcpy(entry.gdn_conv.data(), packed.data() + offset, entry.gdn_conv.size());
                last_layer_migration_stats.gdn_input_bytes += (std::getenv("LLAMA_PP_GDN_PACK_COMPARE") ? sizes[4] : total) * sizeof(float);
            }
            if (!entry.gdn_dim || entry.gdn_key.size() != entry.gdn_dim * entry.gdn_key_heads ||
                    entry.gdn_value.size() != entry.gdn_dim * entry.gdn_value_heads ||
                    entry.gdn_gate.size() != entry.gdn_value_heads || entry.gdn_beta.size() != entry.gdn_value_heads) {
                throw std::runtime_error("incomplete GDN migration inputs");
            }
            auto * hybrid = dynamic_cast<llama_memory_hybrid *>(memory.get());
            const auto tensors = hybrid->layer_state_tensors(pending.first);
            if (tensors.size() != 2) {
                throw std::runtime_error("unexpected GDN migration state");
            }
            if (!result.t_gdn_capture || std::getenv("LLAMA_PP_GDN_PACK_COMPARE")) {
                std::vector<uint8_t> conv(ggml_nbytes(tensors[0]));
                const int64_t capture_start = pending.gdn_capture_profile ? ggml_time_us() : 0;
                ggml_backend_tensor_get(tensors[0], conv.data(), 0, conv.size());
                if (pending.gdn_capture_profile) {
                    last_layer_migration_stats.gdn_conv_capture_us += ggml_time_us() - capture_start;
                    ++last_layer_migration_stats.gdn_conv_capture_calls;
                }
                if (result.t_gdn_capture && entry.gdn_conv != conv) {
                    throw std::runtime_error("packed GDN convolution differs from state");
                }
                if (result.t_gdn_capture) {
                    LLAMA_LOG_INFO("%s: packed GDN inputs and convolution match at position %d\n", __func__, ubatch.pos[0]);
                }
                if (!result.t_gdn_capture) {
                    entry.gdn_conv = std::move(conv);
                    last_layer_migration_stats.gdn_input_bytes += entry.gdn_conv.size();
                }
            }
            if (entry.gdn_conv.size() != ggml_nbytes(tensors[0])) {
                throw std::runtime_error("invalid packed GDN convolution size");
            }
            entry.gdn_ready = true;
            progress_layer_migration(pending.request_id);
        }
        return;
    }
    if (pending.transfer && !pending.transfer->ready()) {
        last_layer_migration_stats.foreground_tokens_during_transfer += ubatch.n_tokens;
    }
    if (pending.replay_work.valid() &&
            pending.replay_work.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        last_layer_migration_stats.foreground_tokens_during_replay += ubatch.n_tokens;
    }
    const auto invalidate = [&]() {
        pending.journal_valid = false;
        runtime_candidate->state_ready = false;
        LLAMA_LOG_WARN("%s: candidate journal invalidated\n", __func__);
    };
    if (active_runtime().memory_view->generation != pending.source_view_generation ||
            !dynamic_cast<llama_memory_hybrid *>(memory.get())->is_append_only() ||
            ubatch.n_tokens != 1 ||
            pending.journal.size() + pending.inflight_tokens + ubatch.n_tokens > pending.journal_capacity) {
        invalidate();
        return;
    }
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.n_seq_id[i] != 1 || ubatch.seq_id[i][0] != 0 ||
                uint64_t(ubatch.pos[i]) != (pending.transfer ? pending.recorded_frontier : pending.frontier + pending.journal.size()) + i) {
            invalidate();
            return;
        }
    }
    const int64_t start = ggml_time_us();
    auto * tensor = result.get_layer_inp(pending.first);
    if (!tensor || tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor)) {
        invalidate();
        return;
    }
    if (!early) {
        ggml_backend_sched_synchronize(active_runtime().sched.get());
    }
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        pending_migration::hidden_entry entry;
        entry.hidden.resize(model.hparams.n_embd);
        entry.positions.resize(model.hparams.n_pos_per_embd());
        entry.has_token = ubatch.token != nullptr;
        entry.token = entry.has_token ? ubatch.token[i] : LLAMA_TOKEN_NULL;
        for (size_t p = 0; p < entry.positions.size(); ++p) {
            entry.positions[p] = ubatch.pos[p * ubatch.n_tokens + i];
        }
        const size_t bytes = entry.hidden.size() * sizeof(float);
        ggml_backend_tensor_get(tensor, entry.hidden.data(), i * bytes, bytes);
        pending.journal.push_back(std::move(entry));
        if (pending.transfer) {
            ++pending.recorded_frontier;
        }
        last_layer_migration_stats.journal_bytes += bytes;
        last_layer_migration_stats.journal_peak_bytes = std::max(last_layer_migration_stats.journal_peak_bytes,
                (pending.journal.size() + pending.inflight_tokens) * (bytes + model.hparams.n_pos_per_embd() * sizeof(llama_pos) + sizeof(llama_token)));
    }
    last_layer_migration_stats.journal_us += ggml_time_us() - start;
    if (early) {
        last_layer_migration_stats.early_capture_tokens += ubatch.n_tokens;
    }
    if (pending.transfer && !pending.gdn_enabled) {
        progress_layer_migration(pending.request_id);
    }
}

std::unique_ptr<llama_context::placement_runtime> llama_context::create_layer_replay_runtime(
        const placement_runtime & candidate, int32_t first, int32_t end, bool isolate_backends) {
    auto runtime = std::make_unique<placement_runtime>();
    runtime->layer_devices = candidate.layer_devices;
    runtime->layers = candidate.layers;
    runtime->memory_view = candidate.memory_view;
    runtime->placement_epoch = candidate.placement_epoch;
    runtime->backend_buf_exp_size.assign(backend_ptrs.size(), 0);
    const size_t max_nodes = graph_max_nodes(1);
    runtime->gf_res_prev.reset(new llm_graph_result(max_nodes));
    auto replay_ptrs = backend_ptrs;
    auto replay_buft = backend_buft;
    if (isolate_backends) {
        replay_ptrs.clear();
        replay_buft.clear();
        for (auto * backend : backend_ptrs) {
            auto * device = ggml_backend_get_device(backend);
            auto * isolated = ggml_backend_dev_init(device, nullptr);
            if (!isolated) {
                throw std::runtime_error("cannot initialize isolated replay backend");
            }
            runtime->replay_backends.emplace_back(isolated);
            replay_ptrs.push_back(isolated);
            replay_buft.push_back(ggml_backend_get_default_buffer_type(isolated));
            if (ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                runtime->replay_cpu = isolated;
            }
            auto * reg = ggml_backend_dev_backend_reg(device);
            auto set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (set_threads) {
                set_threads(isolated, cparams.n_threads);
            }
        }
    }
    runtime->sched.reset(ggml_backend_sched_new(replay_ptrs.data(), replay_buft.data(),
            replay_ptrs.size(), max_nodes, false, cparams.op_offload));
    runtime->replay_first = first;
    runtime->replay_end = end;
    return runtime;
}

void llama_context::prepare_layer_replay(pending_migration & pending) {
    if (!pending.replay_runtime) {
        pending.replay_runtime = create_layer_replay_runtime(*runtime_candidate, pending.first, pending.end, bool(pending.transfer));
        pending.replay_runtime->memory_view = pending.candidate_view;
    }
}

llama_context::pending_migration::replay_result llama_context::run_layer_replay(
        pending_migration & pending, std::vector<pending_migration::hidden_entry> & entries, int32_t fail_after_tokens) {
    auto * mem = dynamic_cast<llama_memory_hybrid *>(memory.get());
    pending_migration::replay_result result;
    const int64_t start = ggml_time_us();
    const char * one_fence_env = std::getenv("LLAMA_PP_REPLAY_ONE_FENCE");
    const bool one_fence = one_fence_env && strcmp(one_fence_env, "1") == 0;
    if (one_fence && !pending.replay_runtime->replay_backends.empty()) {
        for (int32_t il = pending.first; il < pending.end; ++il) {
            for (auto * tensor : mem->layer_state_tensors(pending.candidate_view, il)) {
                if (ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer)) != pending.destination) {
                    throw std::invalid_argument("one replay fence requires state on the destination device");
                }
            }
        }
    }
    int32_t completed = 0;
    for (auto & entry : entries) {
        const int64_t step_start = ggml_time_us();
        int32_t n_seq_id = 1;
        llama_seq_id seq_id = 0;
        llama_seq_id * seq_ids = &seq_id;
        int8_t output = 1;
        llama_batch batch = {1, entry.has_token ? &entry.token : nullptr, entry.hidden.data(), entry.positions.data(), &n_seq_id, &seq_ids, &output};
        llama_batch_allocr replay_balloc(model.hparams.n_pos_per_embd());
        if (!replay_balloc.init(batch, model.vocab, nullptr, model.hparams.n_embd, 1, false)) {
            throw std::runtime_error("invalid replay batch");
        }
        auto mctx = mem->init_batch(pending.candidate_view, replay_balloc, 1, false);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS || fail_after_tokens == 0) {
            throw std::runtime_error("replay preparation failed");
        }
        if (pending.replay_runtime->replay_backends.empty()) {
            n_outputs = 1;
        }
        ggml_status status;
        if (!process_ubatch(*pending.replay_runtime, mctx->get_ubatch(), LLM_GRAPH_TYPE_DEFAULT, mctx.get(), status)) {
            throw std::runtime_error("replay computation failed");
        }
        ggml_backend_sched_synchronize(pending.replay_runtime->sched.get());
        if (!pending.replay_runtime->replay_backends.empty()) {
            if (one_fence) {
                // All moved state is on one device. One readback fences its replay graph.
                const auto tensors = mem->layer_state_tensors(pending.candidate_view, pending.end - 1);
                GGML_ASSERT(!tensors.empty());
                uint8_t fence;
                ggml_backend_tensor_get(tensors.back(), &fence, 0, 1);
                ++result.fences;
            } else {
                for (int32_t il = pending.first; il < pending.end; ++il) {
                    for (auto * tensor : mem->layer_state_tensors(pending.candidate_view, il)) {
                        uint8_t fence;
                        ggml_backend_tensor_get(tensor, &fence, 0, 1);
                        ++result.fences;
                    }
                }
            }
        }
        size_t compute_bytes = 0;
        if (pending.replay_runtime->replay_backends.empty()) {
            for (auto * backend : backend_ptrs) {
                compute_bytes += ggml_backend_sched_get_buffer_size(pending.replay_runtime->sched.get(), backend);
            }
        } else {
            for (const auto & backend : pending.replay_runtime->replay_backends) {
                compute_bytes += ggml_backend_sched_get_buffer_size(pending.replay_runtime->sched.get(), backend.get());
            }
        }
        result.compute_bytes = std::max(result.compute_bytes, compute_bytes);
        ++result.tokens;
        if (result.steps.size() < 1024) {
            result.steps.push_back(ggml_time_us() - step_start);
        }
        if (++completed == fail_after_tokens) {
            throw std::runtime_error("injected failure after replay computation");
        }
    }
    result.frontier = pending.candidate_view->frontier;
    result.elapsed_us = ggml_time_us() - start;
    return result;
}

void llama_context::publish_layer_replay(pending_migration & pending, const pending_migration::replay_result & result) {
    pending.frontier = result.frontier;
    runtime_candidate->state_frontier = result.frontier;
    last_layer_migration_stats.replay_compute_bytes = std::max(last_layer_migration_stats.replay_compute_bytes, result.compute_bytes);
    last_layer_migration_stats.replay_tokens += result.tokens;
    last_layer_migration_stats.replay_fences += result.fences;
    last_layer_migration_stats.replay_layer_tokens += result.tokens * (pending.end - pending.first);
    last_layer_migration_stats.replay_us += result.elapsed_us;
    if (pending.gdn_enabled) {
        last_layer_migration_stats.gdn_apply_us += result.elapsed_us;
        last_layer_migration_stats.gdn_target_bytes += result.gdn_target_bytes;
        last_layer_migration_stats.gdn_build_us += result.gdn_build_us;
        last_layer_migration_stats.gdn_build_device_bytes += result.gdn_build_device_bytes;
        last_layer_migration_stats.gdn_operator_bytes = std::max(last_layer_migration_stats.gdn_operator_bytes, result.gdn_operator_bytes);
        last_layer_migration_stats.gdn_chained_batches += result.gdn_chained;
    }
    for (auto step : result.steps) {
        if (last_layer_migration_stats.replay_step_us.size() < 1024) {
            last_layer_migration_stats.replay_step_us.push_back(step);
        }
    }
}

llama_context::pending_migration::gdn_build_result llama_context::build_layer_gdn_gpu(
        ggml_backend_dev_t destination, std::unique_ptr<pending_migration::gpu_transition> transition,
        std::vector<pending_migration::hidden_entry> entries) {
    const int64_t start = ggml_time_us();
    const auto & first = entries.front();
    const size_t d = first.gdn_dim, kh = first.gdn_key_heads, vh = first.gdn_value_heads, n = entries.size();
    const auto device_type = ggml_backend_dev_type(destination);
    if (device_type != GGML_BACKEND_DEVICE_TYPE_GPU && device_type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
        throw std::runtime_error("GDN GPU composition requires a GPU destination");
    }
    std::vector<float> keys, values, gates, betas;
    for (const auto & entry : entries) {
        if (entry.gdn_dim != d || entry.gdn_key_heads != kh || entry.gdn_value_heads != vh ||
                entry.gdn_key.size() != d * kh || entry.gdn_value.size() != d * vh ||
                entry.gdn_gate.size() != vh || entry.gdn_beta.size() != vh) {
            throw std::runtime_error("GDN input shape changed during GPU composition");
        }
        keys.insert(keys.end(), entry.gdn_key.begin(), entry.gdn_key.end());
        values.insert(values.end(), entry.gdn_value.begin(), entry.gdn_value.end());
        gates.insert(gates.end(), entry.gdn_gate.begin(), entry.gdn_gate.end());
        betas.insert(betas.end(), entry.gdn_beta.begin(), entry.gdn_beta.end());
    }
    size_t device_bytes = 0;
    if (!transition) {
        transition = std::make_unique<pending_migration::gpu_transition>();
        transition->dim = d;
        transition->key_heads = kh;
        transition->value_heads = vh;
        transition->backend.reset(ggml_backend_dev_init(destination, nullptr));
        ggml_init_params params = {ggml_tensor_overhead() * 6, nullptr, true};
        transition->ctx.reset(ggml_init(params));
        if (!transition->backend || !transition->ctx) {
            throw std::runtime_error("cannot initialize resident GDN operator");
        }
        transition->transform = ggml_new_tensor_4d(transition->ctx.get(), GGML_TYPE_F32, d, d, vh, 1);
        transition->zero_state = ggml_new_tensor_4d(transition->ctx.get(), GGML_TYPE_F32, d, d, vh, 1);
        if (std::getenv("LLAMA_PP_GDN_GPU_REUSE")) {
            transition->identity_template = ggml_new_tensor_4d(transition->ctx.get(), GGML_TYPE_F32, d, d, vh, 1);
            transition->zero_template = ggml_new_tensor_4d(transition->ctx.get(), GGML_TYPE_F32, d, d, vh, 1);
        }
        transition->buffer.reset(ggml_backend_alloc_ctx_tensors(transition->ctx.get(), transition->backend.get()));
        if (!transition->buffer) {
            throw std::runtime_error("cannot allocate resident GDN operator");
        }
        std::vector<float> identity(d * d * vh, 0.0f), zero(d * d * vh, 0.0f);
        for (size_t h = 0; h < vh; ++h) for (size_t i = 0; i < d; ++i) identity[(h * d + i) * d + i] = 1.0f;
        ggml_backend_tensor_set(transition->transform, identity.data(), 0, ggml_nbytes(transition->transform));
        ggml_backend_tensor_set(transition->zero_state, zero.data(), 0, ggml_nbytes(transition->zero_state));
        device_bytes += ggml_nbytes(transition->transform) + ggml_nbytes(transition->zero_state);
        if (transition->identity_template) {
            ggml_backend_tensor_set(transition->identity_template, identity.data(), 0, ggml_nbytes(transition->identity_template));
            ggml_backend_tensor_set(transition->zero_template, zero.data(), 0, ggml_nbytes(transition->zero_template));
            device_bytes += ggml_nbytes(transition->identity_template) + ggml_nbytes(transition->zero_template);
        }
    } else if (transition->dim != d || transition->key_heads != kh || transition->value_heads != vh) {
        throw std::runtime_error("resident GDN operator shape changed");
    }
    ggml_init_params params = {ggml_tensor_overhead() * 28 + ggml_graph_overhead_custom(64, false), nullptr, true};
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) throw std::runtime_error("cannot create resident GDN graph");
    auto * key = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, kh, n, 1);
    auto * value = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, vh, n, 1);
    auto * value_zero = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, vh, n, 1);
    auto * gate = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 1, vh, n, 1);
    auto * beta = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 1, vh, n, 1);
    auto * a = ggml_gated_delta_net(ctx.get(), key, key, value_zero, gate, beta, transition->transform, 1);
    auto * u = ggml_gated_delta_net(ctx.get(), key, key, value, gate, beta, transition->zero_state, 1);
    if (!ggml_backend_dev_supports_op(destination, a) || !ggml_backend_dev_supports_op(destination, u)) {
        throw std::runtime_error("resident GDN composition is unsupported on destination");
    }
    const size_t offset = n * d * vh * sizeof(float);
    const size_t nb1 = d * sizeof(float), nb2 = d * nb1, nb3 = vh * nb2;
    auto * a_state = ggml_view_4d(ctx.get(), a, d, d, vh, 1, nb1, nb2, nb3, offset);
    auto * u_state = ggml_view_4d(ctx.get(), u, d, d, vh, 1, nb1, nb2, nb3, offset);
    auto * store_a = ggml_cpy(ctx.get(), a_state, transition->transform);
    auto * store_u = ggml_cpy(ctx.get(), u_state, transition->zero_state);
    auto * graph = ggml_new_graph_custom(ctx.get(), 64, false);
    ggml_build_forward_expand(graph, store_a);
    ggml_build_forward_expand(graph, store_u);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), transition->backend.get()));
    if (!buffer) throw std::runtime_error("cannot allocate resident GDN graph");
    std::vector<float> zero_values(values.size(), 0.0f);
    ggml_backend_tensor_set(key, keys.data(), 0, ggml_nbytes(key));
    ggml_backend_tensor_set(value, values.data(), 0, ggml_nbytes(value));
    ggml_backend_tensor_set(value_zero, zero_values.data(), 0, ggml_nbytes(value_zero));
    ggml_backend_tensor_set(gate, gates.data(), 0, ggml_nbytes(gate));
    ggml_backend_tensor_set(beta, betas.data(), 0, ggml_nbytes(beta));
    device_bytes += ggml_nbytes(key) + ggml_nbytes(value) + ggml_nbytes(value_zero) + ggml_nbytes(gate) + ggml_nbytes(beta);
    if (ggml_backend_graph_compute(transition->backend.get(), graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("resident GDN composition failed");
    }
    transition->tokens += n;
    pending_migration::gdn_build_result result;
    result.gpu = std::move(transition);
    result.entries = std::move(entries);
    result.device_bytes = device_bytes;
    result.elapsed_us = ggml_time_us() - start;
    return result;
}

llama_context::pending_migration::replay_result llama_context::apply_layer_gdn_gpu(
        pending_migration & pending, std::unique_ptr<pending_migration::gpu_transition> transition,
        std::vector<pending_migration::hidden_entry> entries) {
    const int64_t start = ggml_time_us();
    auto * mem = dynamic_cast<llama_memory_hybrid *>(memory.get());
    const auto tensors = mem->layer_state_tensors(pending.candidate_view, pending.first);
    const size_t dim = transition->dim, heads = transition->value_heads;
    if (tensors.size() != 2 || entries.empty() || tensors[1]->type != GGML_TYPE_F32 ||
            ggml_nelements(tensors[1]) != int64_t(dim * dim * heads) || entries.back().gdn_conv.size() != ggml_nbytes(tensors[0])) {
        throw std::runtime_error("invalid resident GDN candidate state");
    }
    ggml_backend_tensor_set(tensors[0], entries.back().gdn_conv.data(), 0, entries.back().gdn_conv.size());
    ggml_init_params params = {ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(32, false), nullptr, true};
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) throw std::runtime_error("cannot create resident GDN apply graph");
    auto * state = ggml_view_3d(ctx.get(), tensors[1], dim, dim, heads, dim * sizeof(float), dim * dim * sizeof(float), 0);
    auto * transform = ggml_view_3d(ctx.get(), transition->transform, dim, dim, heads, dim * sizeof(float), dim * dim * sizeof(float), 0);
    auto * zero_state = ggml_view_3d(ctx.get(), transition->zero_state, dim, dim, heads, dim * sizeof(float), dim * dim * sizeof(float), 0);
    auto * transposed = ggml_cont(ctx.get(), ggml_transpose(ctx.get(), transform));
    auto * product = ggml_mul_mat(ctx.get(), transposed, state);
    ggml_mul_mat_set_prec(product, GGML_PREC_F32);
    auto * store = ggml_cpy(ctx.get(), ggml_add(ctx.get(), product, zero_state), state);
    auto * graph = ggml_new_graph_custom(ctx.get(), 32, false);
    ggml_build_forward_expand(graph, store);
    if (transition->identity_template) {
        ggml_build_forward_expand(graph, ggml_cpy(ctx.get(), transition->identity_template, transition->transform));
        ggml_build_forward_expand(graph, ggml_cpy(ctx.get(), transition->zero_template, transition->zero_state));
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), transition->backend.get()));
    if (!buffer) throw std::runtime_error("cannot allocate resident GDN apply graph");
    if (ggml_backend_graph_compute(transition->backend.get(), graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("resident GDN apply failed");
    }
    uint8_t fence;
    ggml_backend_tensor_get(tensors[1], &fence, 0, 1);
    for (auto & entry : entries) {
        int32_t n_seq_id = 1;
        llama_seq_id seq_id = 0;
        llama_seq_id * seq_ids = &seq_id;
        int8_t output = 1;
        llama_batch batch = {1, entry.has_token ? &entry.token : nullptr, entry.hidden.data(), entry.positions.data(), &n_seq_id, &seq_ids, &output};
        llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
        if (!balloc.init(batch, model.vocab, nullptr, model.hparams.n_embd, 1, false)) throw std::runtime_error("invalid GDN metadata batch");
        auto mctx = mem->init_batch(pending.candidate_view, balloc, 1, false);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS || !mctx->apply()) throw std::runtime_error("GDN metadata update failed");
    }
    pending_migration::replay_result result;
    result.frontier = pending.candidate_view->frontier;
    result.tokens = entries.size();
    result.fences = 1;
    result.compute_bytes = (transition->identity_template ? 4 : 2) * dim * dim * heads * sizeof(float);
    result.gdn_target_bytes = entries.back().gdn_conv.size() + 1;
    result.elapsed_us = ggml_time_us() - start;
    if (transition->identity_template) {
        transition->tokens = 0;
        result.reusable_gpu = std::move(transition);
    }
    return result;
}

llama_context::pending_migration::replay_result llama_context::apply_layer_gdn(
        pending_migration & pending, std::unique_ptr<llama_gdn_transition> transition,
        std::vector<pending_migration::hidden_entry> entries) {
    const int64_t start = ggml_time_us();
    auto * mem = dynamic_cast<llama_memory_hybrid *>(memory.get());
    const auto tensors = mem->layer_state_tensors(pending.candidate_view, pending.first);
    if (tensors.size() != 2 || tensors[1]->type != GGML_TYPE_F32 || entries.empty()) {
        throw std::runtime_error("invalid GDN candidate state");
    }
    const size_t dim = transition->head_dim();
    const size_t heads = transition->n_heads();
    if (ggml_nelements(tensors[1]) != int64_t(dim * dim * heads) ||
            entries.back().gdn_conv.size() != ggml_nbytes(tensors[0])) {
        throw std::runtime_error("GDN candidate state size changed");
    }
    ggml_backend_tensor_set(tensors[0], entries.back().gdn_conv.data(), 0, entries.back().gdn_conv.size());
    if (pending.gdn_backend) {
        ggml_init_params params = {ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(32, false), nullptr, true};
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            throw std::runtime_error("cannot create GDN apply graph");
        }
        auto * transform = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, dim, dim, heads);
        auto * zero_state = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, dim, dim, heads);
        auto * state = ggml_view_3d(ctx.get(), tensors[1], dim, dim, heads,
                dim * sizeof(float), dim * dim * sizeof(float), 0);
        auto * transposed = ggml_cont(ctx.get(), ggml_transpose(ctx.get(), transform));
        auto * product = ggml_mul_mat(ctx.get(), transposed, state);
        ggml_mul_mat_set_prec(product, GGML_PREC_F32);
        auto * output = ggml_add(ctx.get(), product, zero_state);
        auto * store = ggml_cpy(ctx.get(), output, state);
        auto * graph = ggml_new_graph_custom(ctx.get(), 32, false);
        ggml_build_forward_expand(graph, store);
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), pending.gdn_backend.get()));
        if (!buffer) {
            throw std::runtime_error("cannot allocate GDN apply graph");
        }
        ggml_backend_tensor_set(transform, transition->transform_data(), 0, ggml_nbytes(transform));
        ggml_backend_tensor_set(zero_state, transition->zero_state_data(), 0, ggml_nbytes(zero_state));
        if (ggml_backend_graph_compute(pending.gdn_backend.get(), graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("GDN target graph failed");
        }
        uint8_t fence;
        ggml_backend_tensor_get(tensors[1], &fence, 0, 1);
    } else {
        std::vector<float> state(ggml_nelements(tensors[1]));
        ggml_backend_tensor_get(tensors[1], state.data(), 0, ggml_nbytes(tensors[1]));
        const auto assembled = transition->apply(state.data());
        ggml_backend_tensor_set(tensors[1], assembled.data(), 0, ggml_nbytes(tensors[1]));
        uint8_t fence;
        ggml_backend_tensor_get(tensors[1], &fence, 0, 1);
    }
    for (auto & entry : entries) {
        int32_t n_seq_id = 1;
        llama_seq_id seq_id = 0;
        llama_seq_id * seq_ids = &seq_id;
        int8_t output = 1;
        llama_batch batch = {1, entry.has_token ? &entry.token : nullptr, entry.hidden.data(), entry.positions.data(), &n_seq_id, &seq_ids, &output};
        llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
        if (!balloc.init(batch, model.vocab, nullptr, model.hparams.n_embd, 1, false)) {
            throw std::runtime_error("invalid GDN metadata batch");
        }
        auto mctx = mem->init_batch(pending.candidate_view, balloc, 1, false);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS || !mctx->apply()) {
            throw std::runtime_error("GDN metadata update failed");
        }
    }
    pending_migration::replay_result result;
    result.frontier = pending.candidate_view->frontier;
    result.tokens = entries.size();
    result.fences = 1;
    result.compute_bytes = transition->size_bytes();
    result.gdn_target_bytes = 2 * ggml_nbytes(tensors[1]) + entries.back().gdn_conv.size() + 1;
    result.elapsed_us = ggml_time_us() - start;
    return result;
}

bool llama_context::progress_layer_gdn(pending_migration & pending) {
    poll_layer_gdn_capture(pending);
    if (pending.replay_work.valid()) {
        if (pending.replay_work.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            return false;
        }
        auto result = pending.replay_work.get();
        publish_layer_replay(pending, result);
        pending.gdn_gpu_transition = std::move(result.reusable_gpu);
        pending.inflight_tokens = 0;
    }
    if (pending.gdn_build_work.valid()) {
        if (pending.gdn_build_work.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            return false;
        }
        auto result = pending.gdn_build_work.get();
        pending.gdn_transition = std::move(result.transition);
        pending.gdn_gpu_transition = std::move(result.gpu);
        const size_t operator_bytes = pending.gdn_gpu_transition ?
                2 * pending.gdn_gpu_transition->dim * pending.gdn_gpu_transition->dim * pending.gdn_gpu_transition->value_heads * sizeof(float) :
                pending.gdn_transition->size_bytes();
        last_layer_migration_stats.gdn_operator_bytes = std::max(last_layer_migration_stats.gdn_operator_bytes,
                operator_bytes);
        last_layer_migration_stats.gdn_build_us += result.elapsed_us;
        last_layer_migration_stats.gdn_build_device_bytes += result.device_bytes;
        for (auto & entry : result.entries) {
            pending.gdn_entries.push_back(std::move(entry));
        }
    }
    const bool transfer_ready = layer_migration_transfer_ready(pending.request_id);
    const bool batch_held_tokens = std::getenv("LLAMA_PP_HOLD_TRANSFER_TOKENS") != nullptr;
    if (pending.gdn_gpu_transition && !pending.gdn_entries.empty() && transfer_ready && (!batch_held_tokens || pending.journal.empty())) {
        auto transition = std::move(pending.gdn_gpu_transition);
        auto entries = std::move(pending.gdn_entries);
        pending.gdn_entries.clear();
        ++last_layer_migration_stats.replay_batches;
        pending.replay_work = std::async(std::launch::async,
                [this, &pending, transition = std::move(transition), entries = std::move(entries)]() mutable {
            return apply_layer_gdn_gpu(pending, std::move(transition), std::move(entries));
        });
        return false;
    }
    if (pending.gdn_transition && transfer_ready && (!batch_held_tokens || pending.journal.empty())) {
        auto transition = std::move(pending.gdn_transition);
        auto entries = std::move(pending.gdn_entries);
        pending.gdn_entries.clear();
        ++last_layer_migration_stats.replay_batches;
        pending.replay_work = std::async(std::launch::async,
                [this, &pending, transition = std::move(transition), entries = std::move(entries)]() mutable {
            return apply_layer_gdn(pending, std::move(transition), std::move(entries));
        });
        return false;
    }
    if (!pending.journal.empty()) {
        const bool async_chain = std::getenv("LLAMA_PP_GDN_ASYNC_CHAIN") &&
                std::getenv("LLAMA_PP_GDN_GPU_RESIDENT") && std::getenv("LLAMA_PP_GDN_GPU_CHAIN") &&
                transfer_ready && !batch_held_tokens && pending.gdn_entries.empty();
        size_t ready = 0;
        while (ready < pending.journal.size() && pending.journal[ready].gdn_ready) {
            ++ready;
        }
        if (async_chain && ready < pending.journal.size() && pending.journal[ready].capture) {
            ++last_layer_migration_stats.gdn_async_chained;
            ++ready;
        }
        if (!ready) {
            return false;
        }
        std::vector<pending_migration::hidden_entry> entries;
        entries.reserve(ready);
        for (size_t i = 0; i < ready; ++i) {
            entries.push_back(std::move(pending.journal[i]));
        }
        pending.journal.erase(pending.journal.begin(), pending.journal.begin() + ready);
        pending.inflight_tokens += entries.size();
        if (std::getenv("LLAMA_PP_GDN_GPU_RESIDENT")) {
            if (!std::getenv("LLAMA_PP_GDN_GPU_BUILD") || !pending.gdn_backend) {
                throw std::runtime_error("resident GDN requires GPU build and apply");
            }
            auto transition = std::move(pending.gdn_gpu_transition);
            const auto destination = pending.destination;
            if (std::getenv("LLAMA_PP_GDN_GPU_CHAIN") && transfer_ready && pending.gdn_entries.empty()) {
                ++last_layer_migration_stats.replay_batches;
                pending.replay_work = std::async(std::launch::async,
                        [this, &pending, destination, transition = std::move(transition), entries = std::move(entries)]() mutable {
                    for (auto & entry : entries) {
                        finish_layer_gdn_capture(entry, true);
                    }
                    auto build = build_layer_gdn_gpu(destination, std::move(transition), std::move(entries));
                    const size_t operator_bytes = 2 * build.gpu->dim * build.gpu->dim * build.gpu->value_heads * sizeof(float);
                    auto result = apply_layer_gdn_gpu(pending, std::move(build.gpu), std::move(build.entries));
                    result.gdn_build_us = build.elapsed_us;
                    result.gdn_build_device_bytes = build.device_bytes;
                    result.gdn_operator_bytes = operator_bytes;
                    result.gdn_chained = true;
                    return result;
                });
                return false;
            }
            pending.gdn_build_work = std::async(std::launch::async,
                    [this, destination, transition = std::move(transition), entries = std::move(entries)]() mutable {
                return build_layer_gdn_gpu(destination, std::move(transition), std::move(entries));
            });
            return false;
        }
        auto transition = std::move(pending.gdn_transition);
        const bool gpu_build = std::getenv("LLAMA_PP_GDN_GPU_BUILD") != nullptr;
        const auto destination = pending.destination;
        pending.gdn_build_work = std::async(std::launch::async,
                [transition = std::move(transition), entries = std::move(entries), gpu_build, destination]() mutable {
            const int64_t start = ggml_time_us();
            size_t device_bytes = 0;
            if (!transition) {
                const auto & first = entries.front();
                transition = std::make_unique<llama_gdn_transition>(first.gdn_dim, first.gdn_value_heads, first.gdn_key_heads);
            }
            if (gpu_build) {
                const auto device_type = ggml_backend_dev_type(destination);
                if (device_type != GGML_BACKEND_DEVICE_TYPE_GPU && device_type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                    throw std::runtime_error("GDN GPU composition requires a GPU destination");
                }
                const auto & first = entries.front();
                const size_t d = first.gdn_dim, kh = first.gdn_key_heads, vh = first.gdn_value_heads, n = entries.size();
                std::vector<float> keys, values, gates, betas;
                keys.reserve(n * d * kh);
                values.reserve(n * d * vh);
                gates.reserve(n * vh);
                betas.reserve(n * vh);
                for (const auto & entry : entries) {
                    if (entry.gdn_dim != d || entry.gdn_key_heads != kh || entry.gdn_value_heads != vh ||
                            entry.gdn_key.size() != d * kh || entry.gdn_value.size() != d * vh ||
                            entry.gdn_gate.size() != vh || entry.gdn_beta.size() != vh) {
                        throw std::runtime_error("GDN input shape changed during GPU composition");
                    }
                    keys.insert(keys.end(), entry.gdn_key.begin(), entry.gdn_key.end());
                    values.insert(values.end(), entry.gdn_value.begin(), entry.gdn_value.end());
                    gates.insert(gates.end(), entry.gdn_gate.begin(), entry.gdn_gate.end());
                    betas.insert(betas.end(), entry.gdn_beta.begin(), entry.gdn_beta.end());
                }
                ggml_backend_ptr backend(ggml_backend_dev_init(destination, nullptr));
                if (!backend) {
                    throw std::runtime_error("cannot initialize GDN composition backend");
                }
                ggml_init_params params = {ggml_tensor_overhead() * 24 + ggml_graph_overhead_custom(32, false), nullptr, true};
                ggml_context_ptr ctx(ggml_init(params));
                if (!ctx) {
                    throw std::runtime_error("cannot create GDN composition graph");
                }
                auto * key = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, kh, n, 1);
                auto * value = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, vh, n, 1);
                auto * value_zero = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, vh, n, 1);
                auto * gate = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 1, vh, n, 1);
                auto * beta = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 1, vh, n, 1);
                auto * transform = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, d, vh, 1);
                auto * zero_state = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, d, vh, 1);
                auto * a = ggml_gated_delta_net(ctx.get(), key, key, value_zero, gate, beta, transform, 1);
                auto * u = ggml_gated_delta_net(ctx.get(), key, key, value, gate, beta, zero_state, 1);
                if (!ggml_backend_dev_supports_op(destination, a) || !ggml_backend_dev_supports_op(destination, u)) {
                    throw std::runtime_error("GDN composition is unsupported on the destination backend");
                }
                auto * graph = ggml_new_graph_custom(ctx.get(), 32, false);
                ggml_build_forward_expand(graph, a);
                ggml_build_forward_expand(graph, u);
                ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
                if (!buffer) {
                    throw std::runtime_error("cannot allocate GDN composition graph");
                }
                std::vector<float> zeros(values.size(), 0.0f);
                ggml_backend_tensor_set(key, keys.data(), 0, ggml_nbytes(key));
                ggml_backend_tensor_set(value, values.data(), 0, ggml_nbytes(value));
                ggml_backend_tensor_set(value_zero, zeros.data(), 0, ggml_nbytes(value_zero));
                ggml_backend_tensor_set(gate, gates.data(), 0, ggml_nbytes(gate));
                ggml_backend_tensor_set(beta, betas.data(), 0, ggml_nbytes(beta));
                ggml_backend_tensor_set(transform, transition->transform_data(), 0, ggml_nbytes(transform));
                ggml_backend_tensor_set(zero_state, transition->zero_state_data(), 0, ggml_nbytes(zero_state));
                if (ggml_backend_graph_compute(backend.get(), graph) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("GDN composition graph failed");
                }
                std::vector<float> new_a(d * d * vh), new_u(d * d * vh);
                const size_t offset = n * d * vh * sizeof(float);
                ggml_backend_tensor_get(a, new_a.data(), offset, ggml_nbytes(transform));
                ggml_backend_tensor_get(u, new_u.data(), offset, ggml_nbytes(zero_state));
                device_bytes = ggml_nbytes(key) + ggml_nbytes(value) + ggml_nbytes(value_zero) +
                        ggml_nbytes(gate) + ggml_nbytes(beta) + 2 * (ggml_nbytes(transform) + ggml_nbytes(zero_state));
                transition->replace(new_a.data(), new_u.data(), n);
            } else {
                for (const auto & entry : entries) {
                    transition->append(entry.gdn_key.data(), entry.gdn_value.data(), entry.gdn_gate.data(), entry.gdn_beta.data());
                }
            }
            pending_migration::gdn_build_result result;
            result.transition = std::move(transition);
            result.entries = std::move(entries);
            result.device_bytes = device_bytes;
            result.elapsed_us = ggml_time_us() - start;
            return result;
        });
        return false;
    }
    if (!transfer_ready) {
        return false;
    }
    return pending.frontier == active_runtime().memory_view->frontier;
}

llama_layer_migration_progress llama_context::get_layer_migration_progress(uint64_t request_id) const {
    llama_layer_migration_progress result;
    if (!migration_pending || migration_pending->request_id != request_id) {
        return result;
    }
    const auto & pending = *migration_pending;
    result.valid = pending.journal_valid;
    result.transfer_ready = !pending.transfer || pending.transfer->ready();
    result.active_frontier = active_runtime().memory_view->frontier;
    result.candidate_frontier = pending.frontier;
    result.queued_tokens = pending.journal.size();
    result.inflight_tokens = pending.inflight_tokens;
    return result;
}

bool llama_context::progress_layer_migration(uint64_t request_id) {
    if (!migration_pending || migration_pending->request_id != request_id || !runtime_candidate) {
        return false;
    }
    auto & pending = *migration_pending;
    if (!pending.transfer || !pending.journal_valid) {
        return false;
    }
    if (active_runtime().generation != pending.source_generation ||
            active_runtime().memory_view->generation != pending.source_view_generation ||
            !dynamic_cast<llama_memory_hybrid *>(memory.get())->is_append_only()) {
        pending.journal_valid = false;
        return false;
    }
    try {
        if (pending.gdn_enabled) {
            return progress_layer_gdn(pending);
        }
        if (!layer_migration_transfer_ready(request_id)) {
            return false;
        }
        if (pending.replay_work.valid()) {
            if (pending.replay_work.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                return false;
            }
            publish_layer_replay(pending, pending.replay_work.get());
            pending.inflight_tokens = 0;
        }
        if (!pending.journal.empty()) {
            auto entries = std::move(pending.journal);
            pending.journal.clear();
            pending.inflight_tokens = entries.size();
            ++last_layer_migration_stats.replay_batches;
            pending.replay_work = std::async(std::launch::async, [this, &pending, entries = std::move(entries)]() mutable {
                prepare_layer_replay(pending);
                return run_layer_replay(pending, entries, -1);
            });
            return false;
        }
    } catch (const std::exception & error) {
        pending.journal_valid = false;
        runtime_candidate->state_ready = false;
        LLAMA_LOG_WARN("%s: replay worker failed: %s\n", __func__, error.what());
        return false;
    }
    return pending.frontier == active_runtime().memory_view->frontier;
}

bool llama_context::replay_layer_migration(uint64_t request_id, int32_t fail_after_tokens) {
    if (!migration_pending || migration_pending->request_id != request_id || !runtime_candidate) {
        return false;
    }
    auto & pending = *migration_pending;
    if (pending.replay_work.valid()) {
        return false;
    }
    if (pending.transfer && !layer_migration_transfer_ready(request_id)) {
        return false;
    }
    auto * mem = dynamic_cast<llama_memory_hybrid *>(memory.get());
    if (!pending.replay_enabled || !pending.journal_valid || !runtime_candidate->state_ready ||
            !mem->is_append_only() || active_runtime().generation != pending.source_generation ||
            active_runtime().memory_view->generation != pending.source_view_generation ||
            active_runtime().memory_view->frontier != pending.frontier + pending.journal.size()) {
        pending.journal_valid = false;
        runtime_candidate->state_ready = false;
        return false;
    }
    synchronize();
    const auto saved_n_outputs = n_outputs;
    const auto saved_n_reused = n_reused;
    try {
        if (!pending.journal.empty()) {
            prepare_layer_replay(pending);
            publish_layer_replay(pending, run_layer_replay(pending, pending.journal, fail_after_tokens));
        }
        pending.frontier = pending.candidate_view->frontier;
        runtime_candidate->state_frontier = pending.frontier;
        pending.journal.clear();
    } catch (...) {
        if (pending.replay_runtime) {
            ggml_backend_sched_synchronize(pending.replay_runtime->sched.get());
        }
        pending.journal_valid = false;
        runtime_candidate->state_ready = false;
        n_outputs = saved_n_outputs;
        n_reused = saved_n_reused;
        throw;
    }
    n_outputs = saved_n_outputs;
    n_reused = saved_n_reused;
    LLAMA_LOG_INFO("%s: layers [%d, %d), frontier %" PRIu64 ", tokens %zu, hidden bytes %zu, replay %.3f ms\n",
            __func__, pending.first, pending.end, pending.frontier, last_layer_migration_stats.replay_tokens,
            last_layer_migration_stats.journal_bytes, last_layer_migration_stats.replay_us / 1000.0);
    return true;
}

bool llama_context::process_shadow_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype) {
    if (!migration_pending || !migration_pending->shadow_enabled || !runtime_candidate) {
        return true;
    }
    auto * mem = dynamic_cast<llama_memory_hybrid *>(memory.get());
    if (!mem || !mem->is_append_only() || !runtime_candidate->state_ready || !runtime_candidate->reserve_ready ||
            active_runtime().generation != migration_pending->source_generation ||
            active_runtime().memory_view->frontier != migration_pending->frontier ||
            runtime_candidate->memory_view->frontier != migration_pending->frontier) {
        runtime_candidate->state_ready = false;
        migration_pending->shadow_enabled = false;
        return false;
    }
    const int64_t shadow_start = ggml_time_us();

    struct tensor_snapshot {
        ggml_tensor * tensor;
        std::vector<uint8_t> data;
    };
    std::vector<tensor_snapshot> shared;
    std::unordered_set<ggml_tensor *> seen;
    for (uint32_t il = 0; il < model.hparams.n_layer(); ++il) {
        if (il >= (uint32_t) migration_pending->first && il < (uint32_t) migration_pending->end) {
            continue;
        }
        for (auto * tensor : mem->layer_state_tensors(runtime_candidate->memory_view, il)) {
            if (!tensor || !seen.insert(tensor).second) {
                continue;
            }
            shared.push_back({tensor, std::vector<uint8_t>(ggml_nbytes(tensor))});
            ggml_backend_tensor_get(tensor, shared.back().data.data(), 0, shared.back().data.size());
            last_layer_migration_stats.shadow_shared_bytes += 2 * shared.back().data.size();
        }
    }

    auto restore_shared = [&]() {
        ggml_backend_sched_synchronize(runtime_candidate->sched.get());
        for (const auto & snapshot : shared) {
            ggml_backend_tensor_set(snapshot.tensor, snapshot.data.data(), 0, snapshot.data.size());
        }
    };

    auto mctx = mem->init_ubatches(runtime_candidate->memory_view, {ubatch});
    if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
        runtime_candidate->state_ready = false;
        migration_pending->shadow_enabled = false;
        return false;
    }
    const int32_t saved_n_reused = n_reused;
    ggml_status status = GGML_STATUS_SUCCESS;
    llm_graph_result * result = nullptr;
    try {
        result = process_ubatch(*runtime_candidate, ubatch, gtype, mctx.get(), status);
    } catch (...) {
        restore_shared();
        n_reused = saved_n_reused;
        runtime_candidate->state_ready = false;
        migration_pending->shadow_enabled = false;
        throw;
    }
    restore_shared();
    n_reused = saved_n_reused;
    if (!result) {
        runtime_candidate->state_ready = false;
        migration_pending->shadow_enabled = false;
        return false;
    }
    runtime_candidate->state_frontier = runtime_candidate->memory_view->frontier;
    migration_pending->frontier = runtime_candidate->state_frontier;
    runtime_candidate->graph_ready = true;
    last_layer_migration_stats.shadow_us += ggml_time_us() - shadow_start;
    return true;
}

bool llama_context::warmup_layer_migration_candidate(uint64_t request_id, uint32_t n_steps) {
    if (migration_pending && migration_pending->request_id == request_id && migration_pending->transfer &&
            !progress_layer_migration(request_id)) {
        return false;
    }
    if (!migration_pending || migration_pending->request_id != request_id || !runtime_candidate ||
            migration_pending->shadow_enabled || !runtime_candidate->state_ready ||
            !runtime_candidate->reserve_ready || n_steps < 2) {
        return false;
    }
    auto * mem = dynamic_cast<llama_memory_hybrid *>(memory.get());
    if (!mem) {
        return false;
    }
    for (auto & move : migration_pending->moves) {
        move->wait();
    }
    if (active_runtime().generation != migration_pending->source_generation ||
            active_runtime().memory_view->frontier != migration_pending->frontier ||
            runtime_candidate->memory_view->frontier != migration_pending->frontier || !mem->is_append_only()) {
        return false;
    }

    return warmup_placement_runtime(*runtime_candidate, n_steps, runtime_candidate->memory_view->frontier);
}

bool llama_context::warmup_placement_runtime(placement_runtime & runtime, uint32_t n_steps, uint64_t warmup_frontier) {
    auto * mem = dynamic_cast<llama_memory_hybrid *>(memory.get());
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> tensors;
    std::unordered_set<ggml_tensor *> seen;
    for (uint32_t il = 0; il < model.hparams.n_layer(); ++il) {
        for (auto * tensor : mem->layer_state_tensors(runtime.memory_view, il)) {
            if (!tensor || !seen.insert(tensor).second) {
                continue;
            }
            tensors.emplace_back(tensor, tensor);
        }
    }
    llama_memory_transfer checkpoint(tensors, 65536);

    auto metadata_attn = std::make_shared<llama_kv_cache::metadata>(*runtime.memory_view->attn);
    metadata_attn->v_cells = std::make_shared<llama_kv_cells_vec>(*runtime.memory_view->attn->v_cells);
    const auto metadata_recurrent = std::make_shared<llama_memory_recurrent::metadata>(*runtime.memory_view->recurrent);
    const uint64_t frontier = runtime.memory_view->frontier;
    const bool append_only = runtime.memory_view->append_only;
    const uint32_t saved_n_outputs = n_outputs;
    const int32_t saved_n_reused = n_reused;

    const auto restore = [&]() {
        ggml_backend_sched_synchronize(runtime.sched.get());
        checkpoint.copy_local();
        *runtime.memory_view->attn = *metadata_attn;
        *runtime.memory_view->recurrent = *metadata_recurrent;
        runtime.memory_view->frontier = frontier;
        runtime.memory_view->append_only = append_only;
        runtime.state_frontier = frontier;
        n_outputs = saved_n_outputs;
        n_reused = saved_n_reused;
    };

    try {
        llama_token token = 0;
        std::vector<float> hidden(runtime.replay_end >= 0 ? model.hparams.n_embd : 0, 0.0f);
        llama_pos pos = frontier;
        int32_t n_seq_id = 1;
        llama_seq_id seq_id = 0;
        llama_seq_id * seq_ids = &seq_id;
        int8_t logits_flag = 1;
        llama_batch batch = {
            /*.n_tokens =*/ 1,
            /*.token    =*/ &token,
            /*.embd     =*/ hidden.empty() ? nullptr : hidden.data(),
            /*.pos      =*/ &pos,
            /*.n_seq_id =*/ &n_seq_id,
            /*.seq_id   =*/ &seq_ids,
            /*.logits   =*/ &logits_flag,
        };

        for (uint64_t step = frontier; step < warmup_frontier + n_steps; ++step) {
            pos = step;
            llama_batch_allocr warmup_balloc(model.hparams.n_pos_per_embd());
            if (!warmup_balloc.init(batch, model.vocab, nullptr, model.hparams.n_embd_inp(), 1, false)) {
                throw std::runtime_error("failed to initialize candidate warmup batch");
            }
            auto mctx = mem->init_batch(runtime.memory_view, warmup_balloc, 1, false);
            if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
                throw std::runtime_error("failed to initialize candidate warmup memory");
            }
            if (step < warmup_frontier) {
                // Plan input shapes without evaluating hypothetical prefix tokens.
                if (!mctx->apply()) {
                    throw std::runtime_error("candidate warmup metadata preparation failed");
                }
                continue;
            }
            n_outputs = 1;
            ggml_status status = GGML_STATUS_SUCCESS;
            const auto & ubatch = mctx->get_ubatch();
            if (!process_ubatch(runtime, ubatch, LLM_GRAPH_TYPE_DEFAULT, mctx.get(), status)) {
                throw std::runtime_error("candidate warmup graph failed");
            }
            ggml_backend_sched_synchronize(runtime.sched.get());
        }
        runtime.graph_ready = true;
    } catch (...) {
        restore();
        runtime.graph_ready = false;
        throw;
    }
    restore();
    return true;
}

const llama_layer_migration_stats & llama_context::get_last_layer_migration_stats() const {
    return last_layer_migration_stats;
}

const llama_sched_reserve_stats & llama_context::get_last_sched_reserve_stats() const {
    return last_sched_reserve_stats;
}

void llama_context::resolve_fused_ops(placement_runtime & runtime, const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(runtime, n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : runtime.gf_res_reserve->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(runtime.sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = runtime.layer_devices.empty() ? model.dev_layer(node.il) : runtime.layer_devices.at(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    if (cparams.auto_fgdn) {
        LLAMA_LOG_INFO("%s: resolving fused Gated Delta Net support:\n", func);
        resolve(llm_fused_op_gdn_ar_probe, cparams.fused_gdn_ar);
        resolve(llm_fused_op_gdn_ch_probe, cparams.fused_gdn_ch);
        cparams.auto_fgdn = false;
    }

    if (cparams.auto_flid) {
        LLAMA_LOG_INFO("%s: resolving fused Lightning Indexer support:\n", func);
        resolve(llm_fused_op_lid_probe, cparams.fused_lid);
        cparams.auto_flid = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }
}

void llama_context::sched_reserve() {
    sched_reserve(active_runtime());
}

void llama_context::sched_reserve(placement_runtime & runtime) {
    if (!runtime.sched_need_reserve) {
        return;
    }
    if (&runtime == runtime_active.get() && migration_pending && migration_pending->replay_enabled) {
        migration_pending->journal_valid = false;
        runtime_candidate->state_ready = false;
    }

    runtime.sched_need_reserve = false;
    last_sched_reserve_stats = {};
    record_sched_reserve_stats = true;
    struct record_guard {
        bool & active;
        ~record_guard() { active = false; }
    } guard = { record_sched_reserve_stats };
    const int64_t reserve_start_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    const int64_t synchronize_start_us = ggml_time_us();
    if (&runtime == runtime_active.get()) {
        synchronize();
    } else if (runtime.sched) {
        ggml_backend_sched_synchronize(runtime.sched.get());
    }
    last_sched_reserve_stats.synchronize_us = ggml_time_us() - synchronize_start_us;

    const int64_t t_start_us = ggml_time_us();
    const int64_t setup_start_us = t_start_us;

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes(n_tokens);

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    runtime.gf_res_prev.reset(new llm_graph_result(max_nodes));
    runtime.gf_res_reserve.reset(new llm_graph_result(max_nodes));

    runtime.sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, cparams.pipeline_parallel, cparams.op_offload));

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        if (auto * mem = dynamic_cast<llama_memory_hybrid *>(memory.get()); mem && runtime.memory_view) {
            mctx = mem->init_full(runtime.memory_view);
        } else {
            mctx = memory->init_full();
        }
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }
    last_sched_reserve_stats.setup_us = ggml_time_us() - setup_start_us;

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    const int64_t fused_probe_start_us = ggml_time_us();
    resolve_fused_ops(runtime, mctx.get(), n_seqs);
    last_sched_reserve_stats.fused_probe_us = ggml_time_us() - fused_probe_start_us;

    // reserve worst-case graph
    int n_splits_pp = -1;
    int n_nodes_pp  = -1;

    int n_splits_tg = -1;
    int n_nodes_tg  = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(runtime, n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.hparams.no_alloc, model.hparams.no_alloc ? runtime.backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                runtime.sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, false, cparams.op_offload));
                gf = graph_reserve(runtime, n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp = ggml_backend_sched_get_n_splits(runtime.sched.get());
        n_nodes_pp  = ggml_graph_n_nodes(gf);
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    {
        auto * gf = graph_reserve(runtime, n_seqs, n_seqs, n_seqs, mctx.get(), model.hparams.no_alloc);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg = ggml_backend_sched_get_n_splits(runtime.sched.get());
        n_nodes_tg  = ggml_graph_n_nodes(gf);
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_MINIMAX_01:
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(runtime, n_tokens, 1,      n_outputs_pp, mctx.get(), model.hparams.no_alloc);
                break;
            default:
                gf = graph_reserve(runtime, n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.hparams.no_alloc);
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.hparams.no_alloc) {
            runtime.backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(runtime.sched.get(), backend);
        }
        if (runtime.backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    runtime.backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    if (n_nodes_pp == n_nodes_tg) {
        LLAMA_LOG_INFO("%s: graph nodes  = %d\n", __func__, n_nodes_pp);
    } else {
        LLAMA_LOG_INFO("%s: graph nodes  = %d (with bs=%d), %d (with bs=1)\n", __func__, n_nodes_pp, n_tokens, n_nodes_tg);
    }

    if (n_splits_pp == n_splits_tg) {
        LLAMA_LOG_INFO("%s: graph splits = %d\n", __func__, n_splits_pp);
    } else {
        LLAMA_LOG_INFO("%s: graph splits = %d (with bs=%d), %d (with bs=1)\n", __func__, n_splits_pp, n_tokens, n_splits_tg);
    }

    const int64_t t_end_us = ggml_time_us();
    last_sched_reserve_stats.total_us = t_end_us - reserve_start_us;

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(runtime.sched.get()));
    LLAMA_LOG_INFO("%s: phases sync/setup/fused/input/build/validation/backend/total = %.2f/%.2f/%.2f/%.2f/%.2f/%.2f/%.2f/%.2f ms, graph reserves = %u, validation builds = %u\n",
            __func__, last_sched_reserve_stats.synchronize_us/1000.0, last_sched_reserve_stats.setup_us/1000.0,
            last_sched_reserve_stats.fused_probe_us/1000.0, last_sched_reserve_stats.graph_input_us/1000.0,
            last_sched_reserve_stats.graph_build_us/1000.0, last_sched_reserve_stats.validation_graph_build_us/1000.0,
            last_sched_reserve_stats.backend_plan_us/1000.0, last_sched_reserve_stats.total_us/1000.0,
            last_sched_reserve_stats.graph_reserve_calls, last_sched_reserve_stats.validation_graph_builds);
    runtime.reserve_ready = true;
}

void llama_context::synchronize() {
    auto & runtime = active_runtime();
    if (!runtime.sched) {
        return;
    }

    ggml_backend_sched_synchronize(runtime.sched.get());

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return active_runtime().sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph result to make sure that it won't be reused
        // TODO: change the mctx->apply() to return information if a graph reserve is needed
        //       reset the graph result only if the memory module did reset the scheduler
        active_runtime().gf_res_prev->reset();

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    cparams.embeddings = value;

    // TODO: not sure yet if we want to reserve here
    //sched_need_reserve = true;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    active_runtime().sched_need_reserve = true;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.causal_attn == value) {
        return;
    }

    cparams.causal_attn = value;

    active_runtime().sched_need_reserve = true;
}

void llama_context::set_warmup(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.warmup == value) {
        return;
    }

    cparams.warmup = value;

    // warmups are usually with small batches, so no need to reserve
    //sched_need_reserve = true;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    if (sampler && !active_runtime().layer_devices.empty()) {
        LLAMA_LOG_ERROR("%s: backend sampling is disabled with experimental layer placement\n", __func__);
        return false;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            active_runtime().sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        active_runtime().sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            active_runtime().sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    active_runtime().sched_need_reserve = true;

    return true;
}

bool llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return true;
    }
    if (!active_runtime().layer_devices.empty()) {
        for (size_t i = 0; i < n_adapters; ++i) {
            if (scales[i] != 0.0f) {
                LLAMA_LOG_ERROR("%s: runtime adapters are disabled with experimental layer placement\n", __func__);
                return false;
            }
        }
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    active_runtime().sched_need_reserve = true;
    return true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    if (!active_runtime().layer_devices.empty() && data != nullptr) {
        LLAMA_LOG_ERROR("%s: runtime control vectors are disabled with experimental layer placement\n", __func__);
        return false;
    }

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    active_runtime().sched_need_reserve = true;

    return res;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    return process_ubatch(active_runtime(), ubatch, gtype, mctx, ret);
}

llm_graph_result * llama_context::process_ubatch(
        placement_runtime & runtime,
        const llama_ubatch & ubatch,
        llm_graph_type gtype,
        llama_memory_context_i * mctx,
        ggml_status & ret) {
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    auto * res = runtime.gf_res_prev.get();
    auto * gf  = res->get_gf();

    static const bool profile = std::getenv("LLAMA_PP_PROFILE") != nullptr;
    llama_decode_graph_stats stats;

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(runtime, res, ubatch, mctx, gtype);

    stats.parameters_match = ggml_graph_n_nodes(res->get_gf()) > 0 && res->params_match(gparams);
    stats.reused = !graph_reuse_disable && res->can_reuse(gparams);
    if (stats.reused) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        // with pipeline parallelism, the previous graph_compute_async may still be running
        // on the GPU. we must synchronize before set_inputs to avoid overwriting input tensors
        // that the previous compute is still reading.
        if (cparams.pipeline_parallel) {
            ggml_backend_sched_synchronize(runtime.sched.get());
        }

        if (runtime.replay_backends.empty()) {
            n_reused++;
        }
    } else {
        res->reset();

        ggml_backend_sched_reset(runtime.sched.get());
        ggml_backend_sched_set_eval_callback(runtime.sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        const int64_t build_start = profile ? ggml_time_us() : 0;
        gf = model.build_graph(gparams);
        stats.build_us = profile ? ggml_time_us() - build_start : 0;

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        const int64_t allocate_start = profile ? ggml_time_us() : 0;
        if (!ggml_backend_sched_alloc_graph(runtime.sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }
        stats.allocate_us = profile ? ggml_time_us() - allocate_start : 0;
        if (runtime.replay_end >= 0) {
            validate_layer_backends(*res, runtime);
            if (res->get_logits()) {
                throw std::runtime_error("replay graph contains an LM head");
            }
        }
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        const int64_t inputs_start = profile ? ggml_time_us() : 0;
        res->set_inputs(&ubatch);
        stats.inputs_us = profile ? ggml_time_us() - inputs_start : 0;

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    struct capture_data {
        llama_context * ctx;
        const llama_ubatch * ubatch;
        const llm_graph_result * result;
        ggml_tensor * tensor;
    } capture {this, &ubatch, res, nullptr};
    const bool early_capture = &runtime == runtime_active.get() && migration_pending &&
            migration_pending->transfer && migration_pending->replay_enabled && migration_pending->journal_valid;
    const char * reuse_views = std::getenv("GGML_SCHED_REUSE_CALLBACK_GRAPHS");
    const bool prepared_capture = &runtime == runtime_active.get() && runtime.capture_layer >= 0 &&
            !cparams.cb_eval && reuse_views && strcmp(reuse_views, "1") == 0;
    const char * moe_trace_env = std::getenv("LLAMA_PP_MOE_TRACE_POS");
    const bool moe_trace = moe_trace_env && &runtime == runtime_active.get() && ubatch.n_tokens == 1 && ubatch.pos &&
            ubatch.pos[0] == std::atoi(moe_trace_env);
    if (early_capture || prepared_capture || moe_trace) {
        const bool capture_layer_input = early_capture || prepared_capture;
        capture.tensor = capture_layer_input ? res->get_layer_inp(early_capture ? migration_pending->first : runtime.capture_layer) : nullptr;
        ggml_backend_sched_set_eval_callback(runtime.sched.get(), [](ggml_tensor * tensor, bool ask, void * user_data) {
            auto & data = *static_cast<capture_data *>(user_data);
            const bool gdn_tensor = (!data.result->t_gdn_capture || std::getenv("LLAMA_PP_GDN_PACK_COMPARE")) && data.ctx->migration_pending && data.ctx->migration_pending->gdn_enabled &&
                    llama_gdn_capture_kind(tensor, data.ctx->migration_pending->first);
            const char * trace_pos = std::getenv("LLAMA_PP_MOE_TRACE_POS");
            const bool moe_tensor = trace_pos && data.ubatch->pos && data.ubatch->n_tokens == 1 &&
                    data.ubatch->pos[0] == std::atoi(trace_pos) && strncmp(ggml_get_name(tensor), "ffn_moe_topk-", 13) == 0;
            if (ask) {
                return tensor == data.tensor || gdn_tensor || moe_tensor;
            }
            if (moe_tensor) {
                if (tensor->type != GGML_TYPE_I32 || !ggml_is_contiguous_rows(tensor)) {
                    LLAMA_LOG_WARN("invalid MoE trace tensor %s\n", ggml_get_name(tensor));
                    return true;
                }
                std::vector<int32_t> ids(tensor->ne[0]);
                ggml_backend_tensor_get(tensor, ids.data(), 0, ids.size() * sizeof(int32_t));
                printf("PP MOE TRACE pos=%d tensor=%s ids=", data.ubatch->pos[0], ggml_get_name(tensor));
                for (size_t i = 0; i < ids.size(); ++i) printf("%s%d", i ? "," : "", ids[i]);
                printf("\n");
            }
            if (tensor == data.tensor || gdn_tensor) {
                try {
                    if (tensor == data.tensor) {
                        data.ctx->record_migration_hidden(*data.ubatch, *data.result, true);
                    } else {
                        data.ctx->record_migration_gdn_tensor(tensor);
                    }
                } catch (const std::exception & error) {
                    data.ctx->migration_pending->journal_valid = false;
                    data.ctx->runtime_candidate->state_ready = false;
                    LLAMA_LOG_WARN("early migration capture failed: %s\n", error.what());
                }
            }
            return true;
        }, &capture);
    }
    const int64_t submit_start = profile ? ggml_time_us() : 0;
    const auto status = graph_compute(runtime, res->get_gf(), ubatch.n_tokens > 1);
    stats.submit_us = profile ? ggml_time_us() - submit_start : 0;
    if (&runtime == runtime_active.get()) {
        last_decode_graph_stats = stats;
    }
    if (profile) {
        LLAMA_LOG_INFO("PP GRAPH pos=%d replay=%d epoch=%" PRIu64 " reused=%d parameters=%d build_us=%" PRId64 " allocate_us=%" PRId64 " inputs_us=%" PRId64 " submit_us=%" PRId64 "\n",
                ubatch.pos ? ubatch.pos[0] : -1, runtime.replay_end >= 0, runtime.placement_epoch,
                stats.reused, stats.parameters_match, stats.build_us, stats.allocate_us, stats.inputs_us, stats.submit_us);
    }
    if (early_capture || prepared_capture || moe_trace) {
        ggml_backend_sched_set_eval_callback(runtime.sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch & batch_inp) {
    // MTP hook batches carry both token (next-token id) and embd (h_nextn row),
    // so accept either present rather than requiring exactly one.
    GGML_ASSERT(batch_inp.token || batch_inp.embd);

    if (batch_inp.n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_embd = hparams.n_embd_inp_enc();
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we always pass the full sequence starting from pos = 0
    if (!balloc->init(batch_inp, model.vocab, nullptr, n_embd, cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max, true)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    GGML_ASSERT(cparams.n_ubatch >= n_tokens && "encoder requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    // reserve output buffer
    if (output_reserve(n_tokens) < n_tokens) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_tokens);
        return -2;
    };

    for (uint32_t i = 0; i < n_tokens; ++i) {
        output_ids[i] = i;
    }

    n_outputs = n_tokens;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(active_runtime().sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_tokens*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(active_runtime().sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_tokens*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_tokens*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(active_runtime().sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_tokens*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_tokens*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

int llama_context::decode(const llama_batch & batch_inp) {
    // MTP hook batches carry both token (next-token id) and embd (h_nextn row),
    // so accept either present rather than requiring exactly one.
    GGML_ASSERT(batch_inp.token || batch_inp.embd);

    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();
    const bool    mtp_embd = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && batch_inp.embd;
    // DFlash embd batches carry the fused target features at the encoder input width
    const bool    dflash_embd = model.arch == LLM_ARCH_DFLASH && batch_inp.embd;
    const int64_t n_embd  = mtp_embd ? hparams.n_embd_out() : dflash_embd ? hparams.n_embd_inp_enc() : hparams.n_embd_inp();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // embedding contexts output every token even when batch.logits is not set
    if (has_samplers && (output_all || batch_inp.logits)) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (int32_t i = 0; i < batch_inp.n_tokens; ++i) {
            if (!output_all && batch_inp.logits[i] == 0) {
                continue;
            }

            const int ns = batch_inp.n_seq_id ? batch_inp.n_seq_id[i] : 1;

            for (int32_t s = 0; s < ns; ++s) {
                const llama_seq_id seq_id = batch_inp.seq_id ? batch_inp.seq_id[i][s] : 0;

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, memory.get(), n_embd, n_seq_max, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();

    sched_reserve();

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    while (true) {
        mctx = memory->init_batch(*balloc, cparams.n_ubatch, output_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    do {
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        if (!process_shadow_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type))) {
            LLAMA_LOG_WARN("%s: shadow migration runtime became invalid; active decode continues\n", __func__);
        }

        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        try {
            record_migration_hidden(ubatch, *res);
        } catch (const std::exception & error) {
            migration_pending->journal_valid = false;
            runtime_candidate->state_ready = false;
            LLAMA_LOG_WARN("%s: hidden capture failed: %s\n", __func__, error.what());
        }
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(active_runtime().sched.get(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        }

        // extract embeddings
        if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(active_runtime().sched.get(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(active_runtime().sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_out();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
            }
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, active_runtime().sched.get());
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, active_runtime().sched.get(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, active_runtime().sched.get(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, active_runtime().sched.get(), &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    } while (mctx->next());

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits     = true;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

void llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(active_runtime().sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
    }
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (embd_layer_inp.size() > 0) {
            for (int lid = 0; lid < (int) embd_layer_inp.size(); ++lid) {
                if (embd_layer_inp[lid].size > 0) {
                    for (uint64_t k = 0; k < n_embd; ++k) {
                        std::swap(embd_layer_inp[lid].data[i0*n_embd + k], embd_layer_inp[lid].data[i1*n_embd + k]);
                    }
                }
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes(uint32_t n_tokens) const {
    uint32_t res;
    if (model.arch == LLM_ARCH_KIMI_K3) {
        // the n_tokens*40 budget below is exhausted at ubatch 3840
        res = std::max<uint32_t>(n_tokens * 160, 64u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_QWEN3NEXT ||
        model.arch == LLM_ARCH_KIMI_LINEAR ||
        model.arch == LLM_ARCH_BAILINGMOE3 ||
        model.arch == LLM_ARCH_QWEN35 ||
        model.arch == LLM_ARCH_QWEN35MOE ||
        model.arch == LLM_ARCH_QWEN4EXP ||
        model.arch == LLM_ARCH_DEEPSEEK4 ||
        (model.arch == LLM_ARCH_DFLASH && model.hparams.dsv4_hc_mult > 0) ||
        model.arch == LLM_ARCH_NANBEIGE ||
        model.arch == LLM_ARCH_MINIMAX_01 ||
        model.arch == LLM_ARCH_MINIMAX_M3) {
        res = std::max<uint32_t>(n_tokens * 40, 32u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_DFLASH && model.hparams.dflash_selector_rank > 0) {
        // DFlash2's convolutions and selector are shape work rather than matmuls,
        // so they cost ~8.6 nodes per tensor against ~5.9 for a plain DFlash draft
        res = std::max<uint32_t>(1024u, 12u*model.n_tensors());
    } else {
        res = std::max<uint32_t>(1024u, 8u*model.n_tensors());
        for (const auto & lora : model.loras) {
            res += lora->get_n_nodes();
        }
    }

    uint32_t n_sampling_nodes = 0;
    uint32_t n_sampling_nodes_max = 0;
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        const uint32_t n_nodes = llama_sampler_backend_n_nodes(sampler);
        n_sampling_nodes += n_nodes;
        if (cparams.n_outputs_max_per_seq > 1) {
            n_sampling_nodes_max = std::max(n_sampling_nodes_max, n_nodes);
        }
    }

    const uint32_t n_sampling_outputs_max = std::min<uint64_t>(
            std::min(n_tokens, cparams.n_outputs_max),
            (uint64_t) cparams.n_seq_max * cparams.n_outputs_max_per_seq);

    res += n_sampling_nodes;
    if (n_sampling_outputs_max > 1) {
        res += (n_sampling_outputs_max - 1) * n_sampling_nodes_max;
    }
    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return active_runtime().gf_res_reserve.get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    return graph_reserve(active_runtime(), n_tokens, n_seqs, n_outputs, mctx, split_only, sizes);
}

ggml_cgraph * llama_context::graph_reserve(
        placement_runtime & runtime,
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    const bool record_stats = record_sched_reserve_stats;
    const int64_t input_start_us = record_stats ? ggml_time_us() : 0;
    if (record_stats) {
        last_sched_reserve_stats.graph_reserve_calls++;
    }
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(runtime.sched.get());

    // when the scheduler is reset, we cannot reuse the old graph, so we reset the previous graph result to prevent that
    runtime.gf_res_prev->reset();

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = runtime.gf_res_reserve.get();

    const auto gparams = graph_params(runtime, res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    const int64_t build_start_us = record_stats ? ggml_time_us() : 0;
    if (record_stats) {
        last_sched_reserve_stats.graph_input_us += build_start_us - input_start_us;
    }
    auto * gf = model.build_graph(gparams);
    if (record_stats) {
        last_sched_reserve_stats.graph_build_us += ggml_time_us() - build_start_us;
    }

    this->n_outputs = save_n_outputs;

    // initialize scheduler with the specified graph
    if (split_only) {
        const int64_t backend_start_us = record_stats ? ggml_time_us() : 0;
        if (sizes) {
            ggml_backend_sched_reserve_size(runtime.sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(runtime.sched.get(), gf);
        }
        if (record_stats) {
            last_sched_reserve_stats.backend_plan_us += ggml_time_us() - backend_start_us;
        }
    } else {
        if (!runtime.layer_devices.empty()) {
            auto validation = std::make_unique<llm_graph_result>(res->get_max_nodes());
            auto validation_params = gparams;
            validation_params.res = validation.get();
            const int64_t validation_start_us = record_stats ? ggml_time_us() : 0;
            model.build_graph(validation_params);
            if (record_stats) {
                last_sched_reserve_stats.validation_graph_builds++;
                last_sched_reserve_stats.validation_graph_build_us += ggml_time_us() - validation_start_us;
            }
            const int64_t backend_start_us = record_stats ? ggml_time_us() : 0;
            ggml_backend_sched_split_graph(runtime.sched.get(), validation->get_gf());
            validate_layer_backends(*validation, runtime);
            ggml_backend_sched_reset(runtime.sched.get());
            if (record_stats) {
                last_sched_reserve_stats.backend_plan_us += ggml_time_us() - backend_start_us;
            }
        }
        const int64_t backend_start_us = record_stats ? ggml_time_us() : 0;
        if (!ggml_backend_sched_reserve(runtime.sched.get(), gf)) {
            GGML_ASSERT(!sizes);
            LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
            return nullptr;
        }
        if (record_stats) {
            last_sched_reserve_stats.backend_plan_us += ggml_time_us() - backend_start_us;
        }
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
              const placement_runtime & runtime,
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return {
        /*.arch        =*/ model.arch,
        /*.hparams     =*/ model.hparams,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ runtime.sched.get(),
        /*.backend_cpu =*/ runtime.replay_backends.empty() ? backend_cpu : runtime.replay_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ runtime.replay_end >= 0 ? 1 : n_outputs,
        /*.cb          =*/ graph_get_cb(runtime),
        /*.res         =*/ res,
        /*.active_layers =*/ runtime.graph_layers_override ? runtime.graph_layers_override : runtime.layers.empty() ? nullptr : &runtime.layers,
        /*.placement_epoch =*/ runtime.placement_epoch,
        /*.replay_first =*/ runtime.replay_first,
        /*.replay_end =*/ runtime.replay_end,
        /*.capture_layer =*/ &runtime == runtime_active.get() && migration_pending &&
            migration_pending->replay_enabled && migration_pending->journal_valid ? migration_pending->first : runtime.capture_layer,
        /*.capture_gdn_layer =*/ runtime.prepared_gdn_layer >= 0 ? runtime.prepared_gdn_layer : &runtime == runtime_active.get() && migration_pending &&
            migration_pending->gdn_enabled && migration_pending->journal_valid && ubatch.n_tokens == 1 &&
            std::getenv("LLAMA_PP_GDN_PACK_CAPTURE") ? migration_pending->first : -1,
        /*.capture_gdn_copy =*/ std::getenv("LLAMA_PP_GDN_PACK_COPY") != nullptr,
    };
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    return graph_compute(active_runtime(), gf, batched);
}

ggml_status llama_context::graph_compute(
            placement_runtime & runtime,
            ggml_cgraph * gf,
                   bool   batched) {
    if (!runtime.replay_backends.empty()) {
        return ggml_backend_sched_graph_compute_async(runtime.sched.get(), gf);
    }
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    auto status = ggml_backend_sched_graph_compute_async(runtime.sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

llm_graph_cb llama_context::graph_get_cb(const placement_runtime & runtime) const {
    return [&, runtime_ptr = &runtime](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (runtime_ptr->replay_end >= 0 && strcmp(name, "inp_embd") == 0) {
            const auto device = runtime_ptr->layer_devices.at(runtime_ptr->replay_first);
            for (const auto & backend : runtime_ptr->replay_backends.empty() ? backends : runtime_ptr->replay_backends) {
                if (ggml_backend_get_device(backend.get()) == device) {
                    ggml_backend_sched_set_tensor_backend(runtime_ptr->sched.get(), cur, backend.get());
                    break;
                }
            }
        }
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0 || strcmp(name, "gdn_capture") == 0 || strcmp(name, "gdn_capture_copy") == 0)) {
                const auto dev_layer = runtime_ptr->layer_devices.empty() ? model.dev_layer(il) : runtime_ptr->layer_devices.at(il);
                for (const auto & backend : runtime_ptr->replay_backends.empty() ? backends : runtime_ptr->replay_backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(runtime_ptr->sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        // TODO: add backend support to batch tensor_get? or some other way to speed this up
        for (const auto & winfo : winfos) {
            ggml_backend_tensor_get(winfo.tensor, winfo.ptr, winfo.offset, winfo.size);
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        // flush the reads
        for (const auto & rinfo : rinfos) {
            ggml_backend_tensor_set(rinfo.tensor, rinfo.ptr, rinfo.offset, rinfo.size);
        }
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            const int64_t n = winfo.size/ggml_element_size(winfo.tensor);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                ggml_backend_tensor_copy(mbuf_cur.org[i], mbuf_cur.cpy[i]);
            }
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            const int64_t n = rinfo.size/ggml_element_size(rinfo.tensor);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_tensor_copy(mbuf_cur.cpy[i], mbuf.org[i]);
                    }
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                const size_t   el   = ggml_element_size(src_t);
                const int64_t n_el = (int64_t) (n_copy / el);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                ggml_backend_tensor_copy(src_v, dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        // create a temporary io to read the magic and the src seq_id
        io = std::make_unique<llama_io_read_host>(src, size);

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        GGML_ASSERT(mem_storage.find(seq_id_read) != mem_storage.end());

        io = std::make_unique<llama_io_read_device>(src, size, mem_storage[seq_id_read]);
    } else {
        io = std::make_unique<llama_io_read_host>(src, size);
    }

    try {
        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.hparams.no_alloc) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(active_runtime().sched.get(), backend);
            ret[buft].compute += active_runtime().backend_buf_exp_size[i];
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(active_runtime().sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(active_runtime().sched.get(), backend);
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;

        // the graph changes without flash attention, need to reserve again
        active_runtime().sched_need_reserve = true;
        sched_reserve();
    }

    ggml_opt_params opt_params = ggml_opt_default_params(active_runtime().sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch                    & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.n_tokens = n_batch;
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            batch.token   [pos_batch]    = tokens[pos_ctx + pos_batch];
            batch.pos     [pos_batch]    = pos_ctx + pos_batch;
            batch.n_seq_id[pos_batch]    = 1;
            batch.seq_id  [pos_batch][0] = 0;
            batch.logits  [pos_batch]    = true;
        }

        if (!balloc->init(batch, model.vocab, nullptr, model.hparams.n_embd_inp(), cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = active_runtime().gf_res_prev.get();

            const auto gparams = graph_params(active_runtime(), res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    struct llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    llama_batch_free(batch);
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.defrag_thold                =*/ -1.0f,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

// deprecated
llama_context * llama_new_context_with_model(
                 llama_model * model,
        llama_context_params   params) {
    return llama_init_from_model(model, params);
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

void llama_set_warmup(llama_context * ctx, bool warmup) {
    ctx->set_warmup(warmup);
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    return ctx->set_adapters_lora(adapters, n_adapters, scales) ? 0 : -1;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// deprecated
size_t llama_get_state_size(llama_context * ctx) {
    return llama_state_get_size(ctx);
}

// deprecated
size_t llama_copy_state_data(llama_context * ctx, uint8_t * dst) {
    return llama_state_get_data(ctx, dst, -1);
}

// deprecated
size_t llama_set_state_data(llama_context * ctx, const uint8_t * src) {
    return llama_state_set_data(ctx, src, -1);
}

// deprecated
bool llama_load_session_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    return llama_state_load_file(ctx, path_session, tokens_out, n_token_capacity, n_token_count_out);
}

// deprecated
bool llama_save_session_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    return llama_state_save_file(ctx, path_session, tokens, n_token_count);
}

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}
