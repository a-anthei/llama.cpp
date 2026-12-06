#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(_MSC_VER) && defined(_M_X64)
#include <immintrin.h>
#include <intrin.h>
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#include <immintrin.h>
#endif

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        if (hparams.ple_n_heads == 0 || hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %u is out of range", hparams.ple_n_heads));
        }

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, trunk_flags);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // RMS per hc stream of the trunk residual, so the gammas load as [n_embd, hc] like the mixer norms
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject) {
        inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
        cb(inject, "hc_inject", il);
    }

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject);
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);

    // The Qwen4-35B-A3B draft uses the mixed attention input.
    const bool capture_attn_mix = model.type == LLM_TYPE_35B_A3B;
    for (int il = 0; il < n_layer; ++il) {
        const bool capture_layer = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];
        if (capture_layer && !capture_attn_mix) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        hc_mix attn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                il);
        ggml_tensor * cur = attn_mix.cur;
        if (capture_layer && capture_attn_mix) {
            res->t_layer_inp[il] = cur;
            cb(cur, "layer_inp", il);
        }

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
        }

        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            // everything below is per token, so drop the rows that produce no output
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

        hc_mix ffn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                il);
        cur = ffn_mix.cur;

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

        // "l_last" is the layer output name that build_cvec and imatrix look for
        cb(res_hc, "l_last", il);
    }

    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_out() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_out());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_out());

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        tok_embd = ggml_get_rows(ctx0, model.tok_embd, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0 && hparams.dsv4_compress_ratios[il] > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * h_norm = build_norm(ggml_reshape_3d(ctx0, h, n_embd, hc, n_tokens), layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_concat(ctx0, e_norm, h_norm, 0)); // [n_embd, hc, n_tokens]
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
    ggml_tensor * cur    = attn_mix.cur;
    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

    hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
    cur    = ffn_mix.cur;
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, il);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos, new_pool_gpu_slot, scatter_gpu_pool);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        bool res = true;

        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= pool_cells->ne[0] == mctx->get_n_kpool();
        res &= pool_mask->ne[1]  == params.ubatch.n_tokens;
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();
        res &= (new_pool_gpu_slot != nullptr) == mctx->has_gpu_pool();

        return res;
    }

    ggml_tensor * k_idxs            = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_cells        = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs         = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask         = nullptr; // F16 [n_pool, n_tokens]
    ggml_tensor * tail_idxs         = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs     = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat     = nullptr; // I32 [kpool*n_new]    view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep      = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos      = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member
    ggml_tensor * new_pool_gpu_slot = nullptr; // I64 [n_new]          row in GPU pooled indexer mirror
    bool          scatter_gpu_pool  = false;

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
};

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool);

    inp->k_idxs     = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
    inp->pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_mask  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    ggml_set_input(inp->pool_cells);
    ggml_set_input(inp->pool_idxs);
    ggml_set_input(inp->pool_mask);
    ggml_set_input(inp->tail_idxs);

    // set_input fills them all, so keep them allocated even when no op reads them
    ggml_build_forward_expand(gf, inp->pool_cells);
    ggml_build_forward_expand(gf, inp->pool_idxs);
    ggml_build_forward_expand(gf, inp->pool_mask);
    ggml_build_forward_expand(gf, inp->tail_idxs);

    inp->n_kv  = mctx_idx->get_n_kv();
    inp->n_new = mctx_hyb->get_n_kpool_new();
    // the top blocks plus the tail
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);

    if (mctx_hyb->has_gpu_pool()) {
        inp->new_pool_gpu_slot = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
        ggml_set_input(inp->new_pool_gpu_slot);
        ggml_build_forward_expand(gf, inp->new_pool_gpu_slot);
    }

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

static bool qwen4exp_kv_stream_enabled() {
    const char * env = getenv("LLAMA_QWEN4_KV_STREAM");
    return !env || atoi(env) != 0;
}

static int64_t qwen4exp_gpu_pool_min_pools(int64_t n_tokens) {
    if (n_tokens > 8) {
        return 0;
    }
    const char * env = std::getenv("LLAMA_QWEN4_GPU_POOL_MIN_POOLS");
    if (env && env[0] != '\0') {
        const int v = std::atoi(env);
        return v > 0 ? (int64_t) v : 0;
    }
    return n_tokens > 1 ? 4096 : 16384;
}

static int64_t qwen4exp_prefill_compact_cap() {
    const char * env = std::getenv("LLAMA_QWEN4_PREFILL_CAP");
    if (env && env[0] != '\0') {
        const int64_t v = std::atoll(env);
        return std::max<int64_t>(32768, v);
    }
    return 262144;
}

static inline void qwen4exp_prefetch_r(const void * ptr) {
#if (defined(_MSC_VER) && defined(_M_X64)) || ((defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__))
    _mm_prefetch((const char *) ptr, _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 1);
#else
    (void) ptr;
#endif
}

static bool qwen4exp_idx_type_direct(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}

static ggml_tensor * qwen4exp_concat_tree(ggml_context * ctx, std::vector<ggml_tensor *> tensors, int dim) {
    GGML_ASSERT(!tensors.empty());
    while (tensors.size() > 1) {
        std::vector<ggml_tensor *> next;
        next.reserve((tensors.size() + 1) / 2);
        for (size_t i = 0; i < tensors.size(); i += 2) {
            if (i + 1 < tensors.size()) {
                next.push_back(ggml_concat(ctx, tensors[i], tensors[i + 1], dim));
            } else {
                next.push_back(tensors[i]);
            }
        }
        tensors = std::move(next);
    }
    return tensors[0];
}

#if defined(_MSC_VER) && defined(_M_X64)
static bool qwen4exp_cpu_has_avx2_fma() {
    int info1[4] = {};
    __cpuid(info1, 1);
    const bool has_fma     = (info1[2] & (1 << 12)) != 0;
    const bool has_osxsave = (info1[2] & (1 << 27)) != 0;
    const bool has_avx     = (info1[2] & (1 << 28)) != 0;
    if (!has_fma || !has_osxsave || !has_avx) {
        return false;
    }
    if ((_xgetbv(0) & 0x6) != 0x6) {
        return false;
    }
    int info7[4] = {};
    __cpuidex(info7, 7, 0);
    return (info7[1] & (1 << 5)) != 0;
}
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
static bool qwen4exp_cpu_has_avx2_fma() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}
#endif

#if (defined(_MSC_VER) && defined(_M_X64)) || ((defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__))
#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline, target("avx2,fma")))
#endif
static float qwen4exp_score4_avx2_fma(
        const float * k,
        const float * q0,
        const float * q1,
        const float * q2,
        const float * q3,
        int64_t       idx_dim,
        float         scale) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    int64_t d = 0;
    for (; d + 8 <= idx_dim; d += 8) {
        const __m256 vk = _mm256_loadu_ps(k + d);
        s0 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(q0 + d), s0);
        s1 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(q1 + d), s1);
        s2 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(q2 + d), s2);
        s3 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(q3 + d), s3);
    }
    float buf[4][8];
    _mm256_storeu_ps(buf[0], s0);
    _mm256_storeu_ps(buf[1], s1);
    _mm256_storeu_ps(buf[2], s2);
    _mm256_storeu_ps(buf[3], s3);
    _mm256_zeroupper();

    float d0 = (buf[0][0] + buf[0][4]) + (buf[0][1] + buf[0][5]) + (buf[0][2] + buf[0][6]) + (buf[0][3] + buf[0][7]);
    float d1 = (buf[1][0] + buf[1][4]) + (buf[1][1] + buf[1][5]) + (buf[1][2] + buf[1][6]) + (buf[1][3] + buf[1][7]);
    float d2 = (buf[2][0] + buf[2][4]) + (buf[2][1] + buf[2][5]) + (buf[2][2] + buf[2][6]) + (buf[2][3] + buf[2][7]);
    float d3 = (buf[3][0] + buf[3][4]) + (buf[3][1] + buf[3][5]) + (buf[3][2] + buf[3][6]) + (buf[3][3] + buf[3][7]);
    for (; d < idx_dim; ++d) {
        const float kv = k[d];
        d0 += kv * q0[d];
        d1 += kv * q1[d];
        d2 += kv * q2[d];
        d3 += kv * q3[d];
    }
    float score = 0.0f;
    if (d0 > 0.0f) { score += d0 * scale; }
    if (d1 > 0.0f) { score += d1 * scale; }
    if (d2 > 0.0f) { score += d2 * scale; }
    if (d3 > 0.0f) { score += d3 * scale; }
    return score;
}
#endif

static float qwen4exp_score4_scalar(
        const float * k,
        const float * q0,
        const float * q1,
        const float * q2,
        const float * q3,
        int64_t       idx_dim,
        float         scale) {
    float d0 = 0.0f;
    float d1 = 0.0f;
    float d2 = 0.0f;
    float d3 = 0.0f;
    for (int64_t d = 0; d < idx_dim; ++d) {
        const float kv = k[d];
        d0 += kv * q0[d];
        d1 += kv * q1[d];
        d2 += kv * q2[d];
        d3 += kv * q3[d];
    }
    float score = 0.0f;
    if (d0 > 0.0f) { score += d0 * scale; }
    if (d1 > 0.0f) { score += d1 * scale; }
    if (d2 > 0.0f) { score += d2 * scale; }
    if (d3 > 0.0f) { score += d3 * scale; }
    return score;
}

static inline float qwen4exp_score_query_heads(
        const float * k,
        const float * q_tok,
        int64_t       n_head,
        int64_t       idx_dim,
        float         scale,
        bool          use_avx2) {
    float score = 0.0f;
    int64_t h = 0;
    for (; h + 4 <= n_head; h += 4) {
        const float * q0 = q_tok + (size_t) (h + 0) * idx_dim;
        const float * q1 = q_tok + (size_t) (h + 1) * idx_dim;
        const float * q2 = q_tok + (size_t) (h + 2) * idx_dim;
        const float * q3 = q_tok + (size_t) (h + 3) * idx_dim;
#if (defined(_MSC_VER) && defined(_M_X64)) || ((defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__))
        if (use_avx2) {
            score += qwen4exp_score4_avx2_fma(k, q0, q1, q2, q3, idx_dim, scale);
            continue;
        }
#else
        (void) use_avx2;
#endif
        score += qwen4exp_score4_scalar(k, q0, q1, q2, q3, idx_dim, scale);
    }
    for (; h < n_head; ++h) {
        const float * qh = q_tok + (size_t) h * idx_dim;
        float qk = 0.0f;
        for (int64_t d = 0; d < idx_dim; ++d) {
            qk += qh[d] * k[d];
        }
        if (qk > 0.0f) {
            score += qk * scale;
        }
    }
    return score;
}

static bool qwen4exp_use_avx2_score() {
#if (defined(_MSC_VER) && defined(_M_X64)) || ((defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__))
    const char * env = std::getenv("LLAMA_QWEN4_SCALAR_SCORE");
    if (env && env[0] == '1' && env[1] == '\0') {
        return false;
    }
    static const bool hw_ok = qwen4exp_cpu_has_avx2_fma();
    return hw_ok;
#else
    return false;
#endif
}

// Single-pass KV-outer scan over RAM pooled indexer keys, scoring all queries against each dequantized key once.
static void qwen4exp_indexer_score_cpu(ggml_tensor * dst, int ith, int nth, void * /*userdata*/) {
    const ggml_tensor * q          = dst->src[0];
    const ggml_tensor * pooled     = dst->src[1];
    const ggml_tensor * pool_cells = dst->src[2];
    const ggml_tensor * pool_mask  = dst->src[3];

    const int64_t idx_dim = q->ne[0];
    const int64_t n_head  = q->ne[1];
    const int64_t n_tok   = q->ne[2];
    const int64_t n_pool  = dst->ne[0];

    GGML_ASSERT(q->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(pool_cells->type == GGML_TYPE_I32 && pool_mask->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->ne[1] == n_tok && pool_cells->ne[0] == n_pool);

    const int64_t dr  = (n_pool + nth - 1) / nth;
    const int64_t ip0 = dr * ith;
    const int64_t ip1 = std::min(ip0 + dr, n_pool);
    if (ip0 >= ip1) {
        return;
    }

    const bool use_avx2 = qwen4exp_use_avx2_score();

    const float scale = 1.0f / sqrtf((float) idx_dim);
    const ggml_to_float_t k_to_float = pooled->type == GGML_TYPE_F32 ? nullptr : ggml_get_type_traits(pooled->type)->to_float;
    GGML_ASSERT(pooled->type == GGML_TYPE_F32 || k_to_float != nullptr);

    const int32_t * pcells = (const int32_t *) pool_cells->data;
    const ggml_fp16_t mask_drop = ggml_fp32_to_fp16(-INFINITY);
    const ggml_fp16_t mask_keep = ggml_fp32_to_fp16(0.0f);

    // pack queries contiguously in L1 so inner loops avoid strided pointer math
    const size_t q_stride_tok = (size_t) n_head * (size_t) idx_dim;
    const size_t q_total      = (size_t) n_tok * q_stride_tok;
    alignas(32) float q_stack[8 * 4 * 128];
    std::vector<float> q_heap;
    float * q_pack = q_stack;
    if (q_total > sizeof(q_stack) / sizeof(float)) {
        q_heap.resize(q_total);
        q_pack = q_heap.data();
    }
    for (int64_t t = 0; t < n_tok; ++t) {
        const char * q_tok = (const char *) q->data + (size_t) t * q->nb[2];
        for (int64_t h = 0; h < n_head; ++h) {
            const float * q_row = (const float *) (q_tok + (size_t) h * q->nb[1]);
            memcpy(q_pack + (size_t) t * q_stride_tok + (size_t) h * (size_t) idx_dim, q_row, (size_t) idx_dim * sizeof(float));
        }
    }

    const ggml_fp16_t * m_rows_stack[8];
    float             * dst_rows_stack[8];
    std::vector<const ggml_fp16_t *> m_rows_heap;
    std::vector<float *>             dst_rows_heap;
    const ggml_fp16_t ** m_rows   = m_rows_stack;
    float             ** dst_rows = dst_rows_stack;
    if (n_tok > 8) {
        m_rows_heap.resize((size_t) n_tok);
        dst_rows_heap.resize((size_t) n_tok);
        m_rows   = m_rows_heap.data();
        dst_rows = dst_rows_heap.data();
    }
    for (int64_t t = 0; t < n_tok; ++t) {
        m_rows[t]   = (const ggml_fp16_t *) ((const char *) pool_mask->data + (size_t) t * pool_mask->nb[1]);
        dst_rows[t] = (float *) ((char *) dst->data + (size_t) t * dst->nb[1]);
    }

    alignas(32) float k_stack[256];
    std::vector<float> k_heap;
    float * k_buf = k_stack;
    if (idx_dim > 256) {
        k_heap.resize((size_t) idx_dim);
        k_buf = k_heap.data();
    }

    // tile destination writes in L1 to avoid strided multi-row write contention when n_tok > 1
    constexpr int64_t TILE_P = 32;
    float tile_stack[8 * TILE_P];
    std::vector<float> tile_heap;
    float * tile = tile_stack;
    if (n_tok > 8) {
        tile_heap.resize((size_t) n_tok * TILE_P);
        tile = tile_heap.data();
    }

    for (int64_t ip_base = ip0; ip_base < ip1; ip_base += TILE_P) {
        const int64_t np = std::min<int64_t>(TILE_P, ip1 - ip_base);

        for (int64_t b = 0; b < np; ++b) {
            const int64_t ip = ip_base + b;

            bool any_live = false;
            bool all_keep = true;
            for (int64_t t = 0; t < n_tok; ++t) {
                const ggml_fp16_t mh = m_rows[t][ip];
                if (mh != mask_drop) {
                    any_live = true;
                }
                if (mh != mask_keep) {
                    all_keep = false;
                }
            }

            if (!any_live) {
                for (int64_t t = 0; t < n_tok; ++t) {
                    tile[(size_t) t * TILE_P + (size_t) b] = -INFINITY;
                }
                continue;
            }

            if (ip + 4 < ip1) {
                const int32_t p_cell = pcells[ip + 4];
                if (p_cell >= 0 && p_cell < pooled->ne[1]) {
                    qwen4exp_prefetch_r((const char *) pooled->data + (size_t) p_cell * pooled->nb[1]);
                }
            }
            const int32_t cell = pcells[ip];
            const char * k_raw = (const char *) pooled->data + (size_t) cell * pooled->nb[1];
            const float * k_f32 = k_buf;
            if (k_to_float) {
                k_to_float(k_raw, k_buf, idx_dim);
            } else {
                k_f32 = (const float *) k_raw;
            }

            if (all_keep) {
                for (int64_t t = 0; t < n_tok; ++t) {
                    const float * qt = q_pack + (size_t) t * q_stride_tok;
                    tile[(size_t) t * TILE_P + (size_t) b] =
                        qwen4exp_score_query_heads(k_f32, qt, n_head, idx_dim, scale, use_avx2);
                }
            } else {
                for (int64_t t = 0; t < n_tok; ++t) {
                    const ggml_fp16_t mh = m_rows[t][ip];
                    if (mh == mask_drop) {
                        tile[(size_t) t * TILE_P + (size_t) b] = -INFINITY;
                        continue;
                    }
                    const float * qt = q_pack + (size_t) t * q_stride_tok;
                    const float s = qwen4exp_score_query_heads(k_f32, qt, n_head, idx_dim, scale, use_avx2);
                    tile[(size_t) t * TILE_P + (size_t) b] = s + (mh == mask_keep ? 0.0f : ggml_fp16_to_fp32(mh));
                }
            }
        }

        for (int64_t t = 0; t < n_tok; ++t) {
            memcpy(dst_rows[t] + ip_base, tile + (size_t) t * TILE_P, (size_t) np * sizeof(float));
        }
    }
}

struct qwen4exp_topk_item {
    float   val;
    int32_t idx;
};

static inline bool qwen4exp_topk_better(const qwen4exp_topk_item & a, const qwen4exp_topk_item & b) {
    return a.val > b.val || (a.val == b.val && a.idx < b.idx);
}

// Fast O(N) min-heap top-k over contiguous F32 scores, skipping -INFINITY entries.
// Writes live pool indices and -1 in unused slots.
static void qwen4exp_topk_cpu(ggml_tensor * dst, int ith, int nth, void * /*userdata*/) {
    const ggml_tensor * score = dst->src[0];
    GGML_ASSERT(score->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_I32);

    const int64_t n_pool     = score->ne[0];
    const int64_t n_tok      = score->ne[1];
    const int64_t n_top_pool = dst->ne[0];
    GGML_ASSERT(dst->ne[1] == n_tok);

    std::vector<qwen4exp_topk_item> heap;
    heap.resize((size_t) n_top_pool);

    auto sift_down = [&](int64_t pos, int64_t size) {
        const qwen4exp_topk_item item = heap[(size_t) pos];
        while (true) {
            int64_t left = 2 * pos + 1;
            if (left >= size) {
                break;
            }
            int64_t worst = left;
            int64_t right = left + 1;
            if (right < size && qwen4exp_topk_better(heap[(size_t) left], heap[(size_t) right])) {
                worst = right;
            }
            if (!qwen4exp_topk_better(item, heap[(size_t) worst])) {
                break;
            }
            heap[(size_t) pos] = heap[(size_t) worst];
            pos = worst;
        }
        heap[(size_t) pos] = item;
    };

    for (int64_t t = ith; t < n_tok; t += nth) {
        const float * s_row = (const float *) ((const char *) score->data + (size_t) t * score->nb[1]);
        int32_t * dst_row   = (int32_t *) ((char *) dst->data + (size_t) t * dst->nb[1]);

        int64_t count = 0;

        for (int64_t ip = 0; ip < n_pool; ++ip) {
            const float v = s_row[ip];
            if (!(v > -INFINITY)) {
                continue;
            }
            if (count < n_top_pool) {
                heap[(size_t) count++] = { v, (int32_t) ip };
                if (count == n_top_pool) {
                    for (int64_t i = count / 2 - 1; i >= 0; --i) {
                        sift_down(i, count);
                    }
                }
            } else {
                const qwen4exp_topk_item cand = { v, (int32_t) ip };
                if (qwen4exp_topk_better(cand, heap[0])) {
                    heap[0] = cand;
                    sift_down(0, count);
                }
            }
        }

        for (int64_t j = 0; j < count; ++j) {
            dst_row[j] = heap[(size_t) j].idx;
        }
        for (int64_t j = count; j < n_top_pool; ++j) {
            dst_row[j] = -1;
        }
    }
}

// Build sorted unique KV cell list [n_compact] for a query group, padded with -1.
// Deduplicates pool IDs first so multi-token verify batches expand overlapping blocks once.
static void qwen4exp_compact_idxs_cpu(ggml_tensor * dst, int ith, int /*nth*/, void * /*userdata*/) {
    if (ith != 0) {
        return;
    }

    const ggml_tensor * top_k     = dst->src[0];
    const ggml_tensor * pool_idxs = dst->src[1];
    const ggml_tensor * tail_idxs = dst->src[2];

    const int32_t has_top_score = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int32_t n_kv          = dst->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const ggml_tensor * top_score = has_top_score ? dst->src[3] : nullptr;

    const int64_t n_top_pool = top_k->ne[0];
    const int64_t ng         = top_k->ne[1];
    const int64_t kpool      = pool_idxs->ne[0];
    const int64_t n_pool     = pool_idxs->ne[1];
    const int64_t n_tail     = tail_idxs->ne[0];
    const int64_t n_compact  = dst->ne[0];

    thread_local std::vector<int32_t> pools;
    pools.clear();
    const size_t pools_cap = (size_t) std::min<int64_t>(n_pool, ng * n_top_pool);
    if (pools.capacity() < pools_cap) {
        pools.reserve(pools_cap);
    }

    if (ng > 1) {
        thread_local std::vector<uint32_t> pool_stamp;
        thread_local uint32_t pool_gen = 0;
        if (++pool_gen == 0) {
            std::fill(pool_stamp.begin(), pool_stamp.end(), 0u);
            pool_gen = 1;
        }
        if ((int64_t) pool_stamp.size() < n_pool) {
            pool_stamp.resize((size_t) n_pool, 0u);
        }

        for (int64_t t = 0; t < ng; ++t) {
            const int32_t * tk_row = (const int32_t *) ((const char *) top_k->data + (size_t) t * top_k->nb[1]);
            const float   * ts_row = top_score ? (const float *) ((const char *) top_score->data + (size_t) t * top_score->nb[1]) : nullptr;

            for (int64_t j = 0; j < n_top_pool; ++j) {
                const int32_t p = tk_row[j];
                if (p < 0 || p >= n_pool) {
                    continue;
                }
                if (ts_row && !(ts_row[j] > -INFINITY)) {
                    continue;
                }
                if (pool_stamp[(size_t) p] != pool_gen) {
                    pool_stamp[(size_t) p] = pool_gen;
                    pools.push_back(p);
                }
            }
        }
        if (!pools.empty()) {
            std::sort(pools.begin(), pools.end());
        }
    } else {
        const int32_t * tk_row = (const int32_t *) top_k->data;
        const float   * ts_row = top_score ? (const float *) top_score->data : nullptr;

        for (int64_t j = 0; j < n_top_pool; ++j) {
            const int32_t p = tk_row[j];
            if (p < 0 || p >= n_pool) {
                continue;
            }
            if (ts_row && !(ts_row[j] > -INFINITY)) {
                continue;
            }
            pools.push_back(p);
        }
    }

    thread_local std::vector<int32_t> cells;
    cells.clear();
    const size_t cells_cap = (size_t) std::min<int64_t>(n_kv, (int64_t) pools.size() * kpool + ng * n_tail);
    if (cells.capacity() < cells_cap) {
        cells.reserve(cells_cap);
    }

    for (int32_t p : pools) {
        const int32_t * pidx_row = (const int32_t *) ((const char *) pool_idxs->data + (size_t) p * pool_idxs->nb[1]);
        for (int64_t k = 0; k < kpool; ++k) {
            const int32_t c = pidx_row[k];
            if (c >= 0 && c < n_kv) {
                cells.push_back(c);
            }
        }
    }
    for (int64_t t = 0; t < ng; ++t) {
        const int32_t * tail_row = (const int32_t *) ((const char *) tail_idxs->data + (size_t) t * tail_idxs->nb[1]);
        for (int64_t k = 0; k < n_tail; ++k) {
            const int32_t c = tail_row[k];
            if (c >= 0 && c < n_kv) {
                cells.push_back(c);
            }
        }
    }

    std::sort(cells.begin(), cells.end());
    cells.erase(std::unique(cells.begin(), cells.end()), cells.end());

    const int64_t n_unique = (int64_t) cells.size();
    GGML_ASSERT(n_unique <= n_compact);

    int32_t * dst_i32 = (int32_t *) dst->data;
    if (n_unique > 0) {
        memcpy(dst_i32, cells.data(), (size_t) n_unique * sizeof(int32_t));
    }
    for (int64_t u = n_unique; u < n_compact; ++u) {
        dst_i32[u] = -1;
    }
}

// Build F16 additive mask [n_compact, ng_pad] referencing sorted unique compact_idxs.
// Rows >= top_k->ne[1] are padded with -INFINITY so GPU scan_mask reads valid sentinels.
static void qwen4exp_compact_mask_cpu(ggml_tensor * dst, int ith, int nth, void * /*userdata*/) {
    const ggml_tensor * compact_idxs = dst->src[0];
    const ggml_tensor * top_k        = dst->src[1];
    const ggml_tensor * pool_idxs    = dst->src[2];
    const ggml_tensor * tail_idxs    = dst->src[3];

    const int32_t has_top_score = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int32_t n_kv          = dst->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const ggml_tensor * top_score = has_top_score ? dst->src[4] : nullptr;

    const int64_t n_compact  = dst->ne[0];
    const int64_t ng_pad     = dst->ne[1];
    const int64_t ng         = top_k->ne[1];
    const int64_t n_top_pool = top_k->ne[0];
    const int64_t kpool      = pool_idxs->ne[0];
    const int64_t n_pool     = pool_idxs->ne[1];
    const int64_t n_tail     = tail_idxs->ne[0];
    GGML_ASSERT(ng_pad >= ng);

    const int32_t * cidxs = (const int32_t *) compact_idxs->data;

    // binary search first -1 sentinel in compact_idxs
    int64_t lo = 0;
    int64_t hi = n_compact;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (cidxs[mid] >= 0) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    const int64_t n_unique = lo;

    const ggml_fp16_t mask_keep = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t mask_drop = ggml_fp32_to_fp16(-INFINITY);

    if (ng == 1) {
        if (ith == 0) {
            ggml_fp16_t * m_row = (ggml_fp16_t *) dst->data;
            for (int64_t u = 0; u < n_unique; ++u) {
                m_row[u] = mask_keep;
            }
            for (int64_t u = n_unique; u < n_compact; ++u) {
                m_row[u] = mask_drop;
            }
        }
        for (int64_t t = 1 + ith; t < ng_pad; t += nth) {
            ggml_fp16_t * m_row = (ggml_fp16_t *) ((char *) dst->data + (size_t) t * dst->nb[1]);
            for (int64_t u = 0; u < n_compact; ++u) {
                m_row[u] = mask_drop;
            }
        }
        return;
    }

    for (int64_t t = ith; t < ng_pad; t += nth) {
        ggml_fp16_t * m_row = (ggml_fp16_t *) ((char *) dst->data + (size_t) t * dst->nb[1]);
        std::fill_n(m_row, (size_t) n_compact, mask_drop);
        if (t >= ng) {
            continue;
        }

        const int32_t * tk_row   = (const int32_t *) ((const char *) top_k->data     + (size_t) t * top_k->nb[1]);
        const int32_t * tail_row = (const int32_t *) ((const char *) tail_idxs->data + (size_t) t * tail_idxs->nb[1]);
        const float   * ts_row   = top_score ? (const float *) ((const char *) top_score->data + (size_t) t * top_score->nb[1]) : nullptr;

        for (int64_t j = 0; j < n_top_pool; ++j) {
            const int32_t p = tk_row[j];
            if (p < 0 || p >= n_pool) {
                continue;
            }
            if (ts_row && !(ts_row[j] > -INFINITY)) {
                continue;
            }
            const int32_t * pidx_row = (const int32_t *) ((const char *) pool_idxs->data + (size_t) p * pool_idxs->nb[1]);
            int64_t last_u = -1;
            for (int64_t k = 0; k < kpool; ++k) {
                const int32_t c = pidx_row[k];
                if (c >= 0 && c < n_kv) {
                    int64_t u;
                    if (last_u >= 0 && last_u + 1 < n_unique && cidxs[last_u + 1] == c) {
                        u = last_u + 1;
                    } else {
                        const int32_t * it = std::lower_bound(cidxs, cidxs + n_unique, c);
                        GGML_ASSERT(it != cidxs + n_unique && *it == c);
                        u = it - cidxs;
                    }
                    m_row[u] = mask_keep;
                    last_u = u;
                }
            }
        }
        for (int64_t k = 0; k < n_tail; ++k) {
            const int32_t c = tail_row[k];
            if (c >= 0 && c < n_kv) {
                const int32_t * it = std::lower_bound(cidxs, cidxs + n_unique, c);
                GGML_ASSERT(it != cidxs + n_unique && *it == c);
                m_row[it - cidxs] = mask_keep;
            }
        }
    }
}

// Build compact I32 indices [n_sel, ng_pad] referencing sorted unique compact_idxs, padded with -1.
// Uploaded instead of the dense F16 mask so GPU ggml_top_k_mask expands the mask in VRAM.
static void qwen4exp_compact_sel_cpu(ggml_tensor * dst, int ith, int nth, void * /*userdata*/) {
    const ggml_tensor * compact_idxs = dst->src[0];
    const ggml_tensor * top_k        = dst->src[1];
    const ggml_tensor * pool_idxs    = dst->src[2];
    const ggml_tensor * tail_idxs    = dst->src[3];

    const int32_t has_top_score = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int32_t n_kv          = dst->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const ggml_tensor * top_score = has_top_score ? dst->src[4] : nullptr;

    const int64_t n_sel      = dst->ne[0];
    const int64_t ng_pad     = dst->ne[1];
    const int64_t n_compact  = compact_idxs->ne[0];
    const int64_t ng         = top_k->ne[1];
    const int64_t n_top_pool = top_k->ne[0];
    const int64_t kpool      = pool_idxs->ne[0];
    const int64_t n_pool     = pool_idxs->ne[1];
    const int64_t n_tail     = tail_idxs->ne[0];
    GGML_ASSERT(ng_pad >= ng && n_sel >= kpool * n_top_pool + n_tail);

    const int32_t * cidxs = (const int32_t *) compact_idxs->data;

    int64_t lo = 0;
    int64_t hi = n_compact;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (cidxs[mid] >= 0) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    const int64_t n_unique = lo;

    for (int64_t t = ith; t < ng_pad; t += nth) {
        int32_t * s_row = (int32_t *) ((char *) dst->data + (size_t) t * dst->nb[1]);
        if (t >= ng) {
            std::fill_n(s_row, (size_t) n_sel, (int32_t) -1);
            continue;
        }

        const int32_t * tk_row   = (const int32_t *) ((const char *) top_k->data     + (size_t) t * top_k->nb[1]);
        const int32_t * tail_row = (const int32_t *) ((const char *) tail_idxs->data + (size_t) t * tail_idxs->nb[1]);
        const float   * ts_row   = top_score ? (const float *) ((const char *) top_score->data + (size_t) t * top_score->nb[1]) : nullptr;

        int64_t out_pos = 0;
        for (int64_t j = 0; j < n_top_pool; ++j) {
            const int32_t p = tk_row[j];
            if (p < 0 || p >= n_pool) {
                continue;
            }
            if (ts_row && !(ts_row[j] > -INFINITY)) {
                continue;
            }
            const int32_t * pidx_row = (const int32_t *) ((const char *) pool_idxs->data + (size_t) p * pool_idxs->nb[1]);
            int64_t last_u = -1;
            for (int64_t k = 0; k < kpool; ++k) {
                const int32_t c = pidx_row[k];
                if (c >= 0 && c < n_kv) {
                    int64_t u;
                    if (last_u >= 0 && last_u + 1 < n_unique && cidxs[last_u + 1] == c) {
                        u = last_u + 1;
                    } else {
                        const int32_t * it = std::lower_bound(cidxs, cidxs + n_unique, c);
                        GGML_ASSERT(it != cidxs + n_unique && *it == c);
                        u = it - cidxs;
                    }
                    s_row[out_pos++] = (int32_t) u;
                    last_u = u;
                }
            }
        }
        for (int64_t k = 0; k < n_tail; ++k) {
            const int32_t c = tail_row[k];
            if (c >= 0 && c < n_kv) {
                const int32_t * it = std::lower_bound(cidxs, cidxs + n_unique, c);
                GGML_ASSERT(it != cidxs + n_unique && *it == c);
                s_row[out_pos++] = (int32_t) (it - cidxs);
            }
        }
        for (int64_t i = out_pos; i < n_sel; ++i) {
            s_row[i] = -1;
        }
    }
}

// Gather raw typed rows (preserving quantized blocks) from RAM cache into a contiguous staging tensor.
// Supports 2D [idx_dim, n_cells] -> [idx_dim, 1, n_rows] and 4D [D, n_head_kv, n_kv, 1] -> [D, n_head_kv, n_rows, 1].
// When op_params[0] != 0, gathers only the active prefix up to GGML_PAD(n_unique, 256) and reports active_bytes for H2D copy.
static void qwen4exp_gather_raw_rows_cpu(ggml_tensor * dst, int ith, int nth, void * /*userdata*/) {
    const ggml_tensor * src  = dst->src[0];
    const ggml_tensor * idxs = dst->src[1];

    GGML_ASSERT(dst->type == src->type && idxs->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->ne[0] == src->ne[0]);

    const bool is_2d_src = (src->ne[2] == 1 && src->ne[3] == 1 && dst->ne[1] == 1);
    const int64_t n_src_rows = is_2d_src ? src->ne[1] : src->ne[2];
    const int64_t n_dst_rows = dst->ne[2];
    const size_t  src_stride = is_2d_src ? src->nb[1] : src->nb[2];
    const size_t  dst_stride = dst->nb[2];
    const size_t  row_bytes  = is_2d_src ? ggml_row_size(dst->type, dst->ne[0]) : dst->nb[2];

    GGML_ASSERT(idxs->ne[0] == n_dst_rows);
    if (!is_2d_src) {
        GGML_ASSERT(dst->ne[1] == src->ne[1] && src->nb[1] == dst->nb[1] && src->nb[2] == dst->nb[2]);
    }

    const int32_t * idx_data = (const int32_t *) idxs->data;
    const char    * src_data = (const char *) src->data;
    char          * dst_data = (char *) dst->data;

    const bool prefix_mode = !is_2d_src && (dst->op_params[GGML_INTERNAL_OP_PARAMS + 0] != 0);
    int64_t n_work = n_dst_rows;

    if (prefix_mode) {
        int64_t lo = 0;
        int64_t hi = n_dst_rows;
        while (lo < hi) {
            const int64_t mid = lo + (hi - lo) / 2;
            if (idx_data[mid] >= 0) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        const int64_t n_active = std::min<int64_t>(n_dst_rows, GGML_PAD(std::max<int64_t>(lo, 1), 256));
        n_work = n_active;

        if (ith == 0) {
            const uint64_t active_bytes = (uint64_t) n_active * (uint64_t) dst_stride;
            dst->op_params[GGML_INTERNAL_OP_PARAMS + 1] = GGML_CUSTOM_PREFIX_COPY_MAGIC;
            dst->op_params[GGML_INTERNAL_OP_PARAMS + 2] = (int32_t) (active_bytes & 0xFFFFFFFFULL);
            dst->op_params[GGML_INTERNAL_OP_PARAMS + 3] = (int32_t) (active_bytes >> 32);
        }
    } else if (ith == 0) {
        dst->op_params[GGML_INTERNAL_OP_PARAMS + 1] = 0;
    }

    const int64_t dr = (n_work + nth - 1) / nth;
    const int64_t r0 = dr * ith;
    const int64_t r1 = std::min(r0 + dr, n_work);
    if (r0 >= r1) {
        return;
    }

    const bool packed_rows = (src_stride == row_bytes && dst_stride == row_bytes);
    constexpr int64_t PREFETCH_AHEAD = 8;

    if (packed_rows) {
        int64_t r = r0;
        while (r < r1) {
            const int32_t idx = idx_data[r];
            char * dst_row = dst_data + (size_t) r * dst_stride;
            if (idx >= 0) {
                int64_t r_end = r + 1;
                while (r_end < r1 && (int64_t) idx_data[r_end] == (int64_t) idx + (r_end - r)) {
                    ++r_end;
                }
                GGML_ASSERT((int64_t) idx + (r_end - r) <= n_src_rows);
                if (r_end + PREFETCH_AHEAD < r1) {
                    const int32_t p_idx = idx_data[r_end + PREFETCH_AHEAD];
                    if (p_idx >= 0 && p_idx < n_src_rows) {
                        const char * p_src = src_data + (size_t) p_idx * src_stride;
                        for (size_t off = 0; off < row_bytes; off += 128) {
                            qwen4exp_prefetch_r(p_src + off);
                        }
                    }
                }
                memcpy(dst_row, src_data + (size_t) idx * src_stride, (size_t) (r_end - r) * row_bytes);
                r = r_end;
            } else {
                int64_t r_end = r + 1;
                while (r_end < r1 && idx_data[r_end] < 0) {
                    ++r_end;
                }
                memset(dst_row, 0, (size_t) (r_end - r) * row_bytes);
                r = r_end;
            }
        }
    } else {
        for (int64_t r = r0; r < r1; ++r) {
            if (r + PREFETCH_AHEAD < r1) {
                const int32_t p_idx = idx_data[r + PREFETCH_AHEAD];
                if (p_idx >= 0 && p_idx < n_src_rows) {
                    qwen4exp_prefetch_r(src_data + (size_t) p_idx * src_stride);
                }
            }
            const int32_t idx = idx_data[r];
            char * dst_row = dst_data + (size_t) r * dst_stride;
            if (idx >= 0) {
                GGML_ASSERT(idx < n_src_rows);
                memcpy(dst_row, src_data + (size_t) idx * src_stride, row_bytes);
            } else {
                memset(dst_row, 0, row_bytes);
            }
        }
    }
}

static ggml_backend_t qwen4exp_layer_gpu_backend(
        ggml_backend_sched_t sched,
        ggml_backend_t       backend_cpu,
        ggml_backend_dev_t   dev_layer) {
    if (!dev_layer) {
        return nullptr;
    }
    const int n_b = ggml_backend_sched_get_n_backends(sched);
    for (int b = 0; b < n_b; ++b) {
        ggml_backend_t cand = ggml_backend_sched_get_backend(sched, b);
        if (cand != backend_cpu && ggml_backend_get_device(cand) == dev_layer) {
            return cand;
        }
    }
    return nullptr;
}

static void qwen4exp_pin_if_supported(ggml_backend_sched_t sched, ggml_tensor * t, ggml_backend_t backend) {
    if (backend && t && ggml_backend_supports_op(backend, t)) {
        ggml_backend_sched_set_tensor_backend(sched, t, backend);
    }
}

ggml_tensor * llama_model_qwen4exp::graph::build_qsa_repool(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           packed,
        int                                     il,
        ggml_tensor **                          out_gpu_sc) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_new   = inp_kpool->n_new;
    const bool    pin_cpu = !cparams.offload_kqv;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    ggml_tensor * cpy_idx = mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il);
    ggml_build_forward_expand(gf, cpy_idx);

    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    ggml_tensor *  gpu_pool_k  = out_gpu_sc ? mctx_hyb->get_gpu_pool_k(il) : nullptr;
    ggml_backend_t backend_gpu = gpu_pool_k ? qwen4exp_layer_gpu_backend(sched, backend_cpu, model.dev_layer(il)) : nullptr;
    const bool     do_gpu_sc   = gpu_pool_k != nullptr && backend_gpu != nullptr && inp_kpool->new_pool_gpu_slot != nullptr;

    // chunk large re-pools (e.g. init_full at 1M context) so peak buffer stays bounded
    constexpr int64_t QSA_REPOOL_CHUNK = 32768;
    ggml_tensor * last_sc     = nullptr;
    ggml_tensor * last_gpu_sc = nullptr;

    for (int64_t p0 = 0; p0 < n_new; p0 += QSA_REPOOL_CHUNK) {
        const int64_t np = std::min<int64_t>(QSA_REPOOL_CHUNK, n_new - p0);
        const bool single = (p0 == 0 && np == n_new);

        ggml_tensor * idxs_c = single ? inp_kpool->new_pool_flat :
            ggml_view_1d(ctx0, inp_kpool->new_pool_flat, kpool * np,
                    (size_t) p0 * kpool * inp_kpool->new_pool_flat->nb[0]);
        ggml_tensor * rep_c  = single ? inp_kpool->new_pool_rep :
            ggml_view_1d(ctx0, inp_kpool->new_pool_rep, np,
                    (size_t) p0 * inp_kpool->new_pool_rep->nb[0]);
        ggml_tensor * gslot_c = !do_gpu_sc ? nullptr : (single ? inp_kpool->new_pool_gpu_slot :
            ggml_view_1d(ctx0, inp_kpool->new_pool_gpu_slot, np,
                    (size_t) p0 * inp_kpool->new_pool_gpu_slot->nb[0]));
        ggml_tensor * pos_c  = inp_kpool->new_pool_pos;
        if (!single) {
            // new_pool_pos has 4 planar M-RoPE sections [n_new, 4]
            ggml_tensor * pos_2d = ggml_view_2d(ctx0, inp_kpool->new_pool_pos,
                    np, 4,
                    (size_t) n_new * inp_kpool->new_pool_pos->nb[0],
                    (size_t) p0    * inp_kpool->new_pool_pos->nb[0]);
            ggml_tensor * pos_cont = ggml_cont(ctx0, pos_2d);
            if (pin_cpu) {
                ggml_backend_sched_set_tensor_backend(sched, pos_cont, backend_cpu);
            }
            pos_c = ggml_reshape_1d(ctx0, pos_cont, 4 * np);
        }

        ggml_tensor * rows = kpool_cache.gather_key_gate(idxs_c);
        if (pin_cpu) {
            ggml_backend_sched_set_tensor_backend(sched, rows, backend_cpu);
        }
        rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, np);

        ggml_tensor * pooled_new = nullptr;
        for (int64_t i = 0; i < kpool; ++i) {
            ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, np, rows->nb[2], i * rows->nb[1]);
            pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
            if (pin_cpu) {
                ggml_backend_sched_set_tensor_backend(sched, pooled_new, backend_cpu);
            }
        }
        pooled_new = ggml_scale(ctx0, pooled_new, 1.0f / (float) kpool);
        if (pin_cpu) {
            ggml_backend_sched_set_tensor_backend(sched, pooled_new, backend_cpu);
        }

        pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);
        if (pin_cpu) {
            ggml_backend_sched_set_tensor_backend(sched, pooled_new->src[0], backend_cpu);
            ggml_backend_sched_set_tensor_backend(sched, pooled_new, backend_cpu);
        }

        pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, np);
        pooled_new = build_rope(pooled_new, pos_c, il);
        if (pin_cpu) {
            ggml_backend_sched_set_tensor_backend(sched, pooled_new, backend_cpu);
        }
        pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, np);
        if (single) {
            cb(pooled_new, "indexer_pool_k_new", il);
        }

        ggml_tensor * sc = kpool_cache.scatter_pooled(pooled_new, rep_c);
        if (pin_cpu) {
            ggml_backend_sched_set_tensor_backend(sched, sc, backend_cpu);
        }
        ggml_build_forward_expand(gf, sc);
        last_sc = sc;

        if (gslot_c) {
            ggml_tensor * gsc = ggml_set_rows(ctx0, last_gpu_sc ? last_gpu_sc : gpu_pool_k, pooled_new, gslot_c);
            qwen4exp_pin_if_supported(sched, gsc, backend_gpu);
            ggml_build_forward_expand(gf, gsc);
            last_gpu_sc = gsc;
        }
    }

    if (out_gpu_sc) {
        *out_gpu_sc = last_gpu_sc;
    }

    return last_sc;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qsa_score_topk(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           q_idx,
        ggml_tensor *           pooled,
        int64_t                 score_cap_bytes,
        int                     il) {
    const int64_t idx_dim    = hparams.indexer_head_size;
    const int64_t n_idx_h    = hparams.indexer_n_head;
    const int64_t kpool      = inp_kpool->kpool;
    const int64_t n_pool     = inp_kpool->pool_cells->ne[0];
    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);

    ggml_backend_t backend_gpu = qwen4exp_layer_gpu_backend(sched, backend_cpu, model.dev_layer(il));

    int64_t q_chunk = std::max<int64_t>(1, (score_cap_bytes / (int64_t) sizeof(float)) / std::max<int64_t>(n_pool, 1));
    if (q_chunk >= 8) {
        q_chunk = (q_chunk / 8) * 8;
    }

    std::vector<ggml_tensor *> top_ks;
    std::vector<ggml_tensor *> top_scores;

    for (int64_t t0 = 0; t0 < n_tokens; t0 += q_chunk) {
        const int64_t nt = std::min<int64_t>(q_chunk, n_tokens - t0);
        const bool single = (t0 == 0 && nt == n_tokens);

        ggml_tensor * q_c = single ? q_idx :
            ggml_view_3d(ctx0, q_idx, idx_dim, n_idx_h, nt, q_idx->nb[1], q_idx->nb[2], (size_t) t0 * q_idx->nb[2]);
        ggml_tensor * mask_c = single ? inp_kpool->pool_mask :
            ggml_view_2d(ctx0, inp_kpool->pool_mask, n_pool, nt, inp_kpool->pool_mask->nb[1], (size_t) t0 * inp_kpool->pool_mask->nb[1]);
        ggml_tensor * weights_c = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, nt), 1.0f / sqrtf((float) idx_dim));
        qwen4exp_pin_if_supported(sched, weights_c, backend_gpu);

        ggml_tensor * score_c = ggml_lightning_indexer(ctx0, q_c, pooled, weights_c, mask_c); // [n_pool, nt]
        qwen4exp_pin_if_supported(sched, score_c, backend_gpu);
        if (single) {
            cb(score_c, "indexer_score", il);
        }

        ggml_tensor * top_k_c = ggml_top_k(ctx0, score_c, n_top_pool); // [n_top_pool, nt]
        qwen4exp_pin_if_supported(sched, top_k_c, backend_gpu);
        ggml_tensor * top_score_c = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score_c, 1, n_pool, nt), top_k_c);
        qwen4exp_pin_if_supported(sched, top_score_c, backend_gpu);
        top_score_c = ggml_reshape_2d(ctx0, top_score_c, n_top_pool, nt);

        ggml_build_forward_expand(gf, top_k_c);
        ggml_build_forward_expand(gf, top_score_c);

        top_ks.push_back(top_k_c);
        top_scores.push_back(top_score_c);
    }

    ggml_tensor * top_k     = qwen4exp_concat_tree(ctx0, std::move(top_ks), 1);
    ggml_tensor * top_score = qwen4exp_concat_tree(ctx0, std::move(top_scores), 1);
    cb(top_k, "indexer_top_k", il);

    return { top_k, top_score };
}

// QSA fallback mask [n_kv, n_tokens] of the top blocks and the tail
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           q_idx,
        ggml_tensor *           pooled,
        int                     il) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];
    const bool    pin_cpu = !cparams.offload_kqv;

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
    ggml_tensor * score = ggml_lightning_indexer(ctx0, q_idx, pooled, weights, inp_kpool->pool_mask); // [n_pool, n_tokens]
    if (pin_cpu) {
        ggml_backend_sched_set_tensor_backend(sched, weights, backend_cpu);
        ggml_backend_sched_set_tensor_backend(sched, score, backend_cpu);
    }
    cb(score, "indexer_score", il);

    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered
    if (pin_cpu) {
        ggml_backend_sched_set_tensor_backend(sched, top_k, backend_cpu);
    }
    cb(top_k, "indexer_top_k", il);

    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    if (cparams.fused_top_k_mask && !pin_cpu) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs); // [n_kv, n_tokens]
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);

        return sel;
    }

    // the top blocks, then the incomplete tail with n_kv for missing cells
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens)); // [kpool, n_top_pool*n_tokens]
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx0, sel_idx, inp_kpool->tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    ggml_build_forward_expand(gf, sel_idx);

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    const int64_t n_kv = inp_kpool->n_kv;

    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, type_mask, n_kv + n_sel, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, type_mask, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k); // [1, n_top_pool, n_tokens]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
    // a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_tokens]

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));

    sel = ggml_view_2d(ctx0, sel, n_kv, n_tokens, sel->nb[2], 0);
    sel = ggml_cont(ctx0, sel);
    if (pin_cpu) {
        ggml_backend_sched_set_tensor_backend(sched, sel, backend_cpu);
    }
    cb(sel, "indexer_sel", il);

    return sel;
}

// QSA self-attention over selected KV cells:
// 1. RAM KV (--no-kv-offload -fa on): gather compact raw-typed K/V on CPU and stream to GPU flash attention.
// 2. VRAM KV (-fa on, n_kv > n_sel_pad): gather compact F16 K/V on GPU to avoid full-cache f16_extra and mask OOM.
// 3. Fallback: dense additive mask over full KV cache.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv *               inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           q_cur,
        ggml_tensor *                           k_cur,
        ggml_tensor *                           v_cur,
        ggml_tensor *                           q_idx,
        ggml_tensor *                           k_idx_packed,
        float                                   kq_scale,
        int                                     il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t n_embd_head = hparams.n_embd_head_v();
    const int64_t idx_dim     = hparams.indexer_head_size;
    const int64_t kpool       = inp_kpool->kpool;
    const int64_t n_pool      = inp_kpool->pool_cells->ne[0];
    const int64_t n_kv        = inp_kpool->n_kv;
    const int64_t n_sel       = inp_kpool->n_sel;
    const int64_t n_top_pool  = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);

    ggml_backend_t backend_gpu = qwen4exp_layer_gpu_backend(sched, backend_cpu, model.dev_layer(il));

    // store attention KV and re-pool indexer keys together so RAM writes stay in one CPU split
    ggml_tensor * cpy_k = mctx_cur->cpy_k(ctx0, k_cur, inp->get_k_idxs(), il);
    ggml_tensor * cpy_v = mctx_cur->cpy_v(ctx0, v_cur, inp->get_v_idxs(), il);
    ggml_build_forward_expand(gf, cpy_k);
    ggml_build_forward_expand(gf, cpy_v);

    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    const bool kv_layout_ok =
        k->ne[3] == 1 && v->ne[3] == 1 &&
        k->ne[0] == n_embd_head && k->ne[1] == n_head_kv && k->ne[2] == n_kv &&
        v->ne[0] == n_embd_head && v->ne[1] == n_head_kv && v->ne[2] == n_kv &&
        k->nb[1] == ggml_row_size(k->type, n_embd_head) && k->nb[2] == (size_t) n_head_kv * k->nb[1] &&
        v->nb[1] == ggml_row_size(v->type, n_embd_head) && v->nb[2] == (size_t) n_head_kv * v->nb[1];

    const bool stream_on = qwen4exp_kv_stream_enabled();
    const bool path1     = !cparams.offload_kqv && cparams.flash_attn && kv_layout_ok && stream_on;
    const bool use_gpu_pool = path1 &&
        mctx_hyb->has_gpu_pool() &&
        mctx_hyb->get_gpu_pool_k(il) != nullptr &&
        inp_kpool->new_pool_gpu_slot != nullptr &&
        backend_gpu != nullptr &&
        n_pool >= qwen4exp_gpu_pool_min_pools(n_tokens);

    if (use_gpu_pool) {
        inp_kpool->scatter_gpu_pool = true;
    }

    ggml_tensor * last_gpu_sc = nullptr;
    ggml_tensor * last_sc = build_qsa_repool(mctx_hyb, inp_kpool, k_idx_packed, il, use_gpu_pool ? &last_gpu_sc : nullptr);
    const int64_t n_sel_pad = GGML_PAD(n_sel, 256);

    ggml_tensor * cur = nullptr;

    if (path1) {
        // Path 1: RAM-resident KV sparse streaming to GPU flash attention
        // CUDA/ROCm scan_mask and CPU FA skip -INFINITY suffix rows, so H2D copies only the active union prefix when ng > 1
        const char * gpu_name = backend_gpu ? ggml_backend_dev_name(ggml_backend_get_device(backend_gpu)) : nullptr;
        const char * prefix_env = std::getenv("LLAMA_QWEN4_PREFIX_COPY");
        const bool prefix_enabled = !(prefix_env && prefix_env[0] == '0' && prefix_env[1] == '\0');
        const bool allow_prefix_copy = prefix_enabled && (n_embd_head % 8 == 0) &&
            ((backend_gpu == nullptr) ||
             (gpu_name != nullptr && (strncmp(gpu_name, "CUDA", 4) == 0 || strncmp(gpu_name, "ROCm", 4) == 0)));
        const char * gpu_mask_env = std::getenv("LLAMA_QWEN4_GPU_MASK");
        const bool   gpu_mask_enabled = !(gpu_mask_env && gpu_mask_env[0] == '0' && gpu_mask_env[1] == '\0');
        const int64_t mask_pad = std::max<int64_t>(8, 64 / std::max<int64_t>(1, n_head / n_head_kv));

        auto build_compact_mask = [&](
                ggml_tensor * compact_idxs,
                ggml_tensor * tk,
                ggml_tensor * tail,
                ggml_tensor * ts,
                int64_t       n_compact,
                int64_t       ng,
                int64_t       ng_pad) -> ggml_tensor * {
            const bool has_ts = ts != nullptr;
            if (gpu_mask_enabled && backend_gpu != nullptr && cparams.fused_top_k_mask && ng > 1 && n_compact > 2 * n_sel) {
                ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F16, n_compact), 0.0f);
                ggml_tensor * csel_args[5] = { compact_idxs, tk, inp_kpool->pool_idxs, tail, ts };
                ggml_tensor * compact_sel = ggml_custom_4d(ctx0, GGML_TYPE_I32, n_sel, ng_pad, 1, 1,
                        csel_args, has_ts ? 5 : 4, qwen4exp_compact_sel_cpu, GGML_N_TASKS_MAX, nullptr);
                compact_sel->op_params[GGML_INTERNAL_OP_PARAMS + 0] = has_ts ? 1 : 0;
                compact_sel->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) n_kv;
                ggml_tensor * compact_mask = ggml_top_k_mask(ctx0, keep, compact_sel, nullptr, nullptr, nullptr);
                if (ggml_backend_supports_op(backend_gpu, keep) && ggml_backend_supports_op(backend_gpu, compact_mask)) {
                    ggml_backend_sched_set_tensor_backend(sched, compact_sel, backend_cpu);
                    ggml_backend_sched_set_tensor_backend(sched, keep, backend_gpu);
                    ggml_backend_sched_set_tensor_backend(sched, compact_mask, backend_gpu);
                    // keep compact_sel in the CPU split ahead of GPU keep/top_k_mask
                    ggml_build_forward_expand(gf, compact_sel);
                    return compact_mask;
                }
            }

            ggml_tensor * cmask_args[5] = { compact_idxs, tk, inp_kpool->pool_idxs, tail, ts };
            ggml_tensor * compact_mask = ggml_custom_4d(ctx0, GGML_TYPE_F16, n_compact, ng_pad, 1, 1,
                    cmask_args, has_ts ? 5 : 4, qwen4exp_compact_mask_cpu, GGML_N_TASKS_MAX, nullptr);
            compact_mask->op_params[GGML_INTERNAL_OP_PARAMS + 0] = has_ts ? 1 : 0;
            compact_mask->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) n_kv;
            ggml_backend_sched_set_tensor_backend(sched, compact_mask, backend_cpu);
            return ggml_reshape_4d(ctx0, compact_mask, n_compact, ng_pad, 1, 1);
        };

        if (n_tokens <= 8) {
            // Decode and block verify (e.g. DFlash2 n_tokens <= 8): score on VRAM pooled mirror at long ctx, or on CPU at short ctx
            ggml_tensor * top_k     = nullptr;
            ggml_tensor * top_score = nullptr;
            if (use_gpu_pool && last_gpu_sc != nullptr) {
                ggml_tensor * pooled_gpu = ggml_view_3d(ctx0, last_gpu_sc, idx_dim, 1, n_pool,
                        last_gpu_sc->nb[1], last_gpu_sc->nb[1], 0);
                cb(pooled_gpu, "indexer_k", il);
                auto [tk, ts] = build_qsa_score_topk(inp_kpool, q_idx, pooled_gpu, 68LL * 1024 * 1024, il);
                top_k     = tk;
                top_score = ts;
            } else {
                ggml_tensor * score_args[4] = { q_idx, last_sc, inp_kpool->pool_cells, inp_kpool->pool_mask };
                ggml_tensor * score = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_pool, n_tokens, 1, 1,
                        score_args, 4, qwen4exp_indexer_score_cpu, GGML_N_TASKS_MAX, nullptr);
                ggml_backend_sched_set_tensor_backend(sched, score, backend_cpu);
                cb(score, "indexer_score", il);

                ggml_tensor * topk_args[1] = { score };
                top_k = ggml_custom_4d(ctx0, GGML_TYPE_I32, n_top_pool, n_tokens, 1, 1,
                        topk_args, 1, qwen4exp_topk_cpu, GGML_N_TASKS_MAX, nullptr);
                ggml_backend_sched_set_tensor_backend(sched, top_k, backend_cpu);
                cb(top_k, "indexer_top_k", il);
            }

            const int64_t n_compact  = GGML_PAD(std::min<int64_t>(n_kv, n_tokens * n_sel), 256);
            const bool    use_prefix = allow_prefix_copy && n_tokens > 1 && n_compact >= 4096;
            const int64_t ng_pad     = use_prefix ? GGML_PAD(n_tokens, mask_pad) : n_tokens;

            const bool has_ts = top_score != nullptr;
            ggml_tensor * cidx_args[4] = { top_k, inp_kpool->pool_idxs, inp_kpool->tail_idxs, top_score };
            ggml_tensor * compact_idxs = ggml_custom_4d(ctx0, GGML_TYPE_I32, n_compact, 1, 1, 1,
                    cidx_args, has_ts ? 4 : 3, qwen4exp_compact_idxs_cpu, 1, nullptr);
            compact_idxs->op_params[GGML_INTERNAL_OP_PARAMS + 0] = has_ts ? 1 : 0;
            compact_idxs->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) n_kv;
            ggml_backend_sched_set_tensor_backend(sched, compact_idxs, backend_cpu);

            ggml_tensor * mask_4d = build_compact_mask(
                    compact_idxs, top_k, inp_kpool->tail_idxs, top_score, n_compact, n_tokens, ng_pad);

            ggml_tensor * k_args[3] = { k, compact_idxs, cpy_k };
            ggml_tensor * k_compact = ggml_custom_4d(ctx0, k->type, n_embd_head, n_head_kv, n_compact, 1,
                    k_args, 3, qwen4exp_gather_raw_rows_cpu, GGML_N_TASKS_MAX, nullptr);
            k_compact->op_params[GGML_INTERNAL_OP_PARAMS + 0] = use_prefix ? 1 : 0;
            ggml_backend_sched_set_tensor_backend(sched, k_compact, backend_cpu);

            ggml_tensor * v_args[3] = { v, compact_idxs, cpy_v };
            ggml_tensor * v_compact = ggml_custom_4d(ctx0, v->type, n_embd_head, n_head_kv, n_compact, 1,
                    v_args, 3, qwen4exp_gather_raw_rows_cpu, GGML_N_TASKS_MAX, nullptr);
            v_compact->op_params[GGML_INTERNAL_OP_PARAMS + 0] = use_prefix ? 1 : 0;
            ggml_backend_sched_set_tensor_backend(sched, v_compact, backend_cpu);

            cur = build_attn_mha(q_cur, k_compact, v_compact, mask_4d, nullptr, nullptr, nullptr, nullptr, nullptr,
                    use_prefix ? n_sel : 0, kq_scale, il);
            ggml_tensor * fa = cur;
            while (fa->view_src) {
                fa = fa->view_src;
            }
            qwen4exp_pin_if_supported(sched, fa, backend_gpu);
        } else {
            // Prefill: score directly on VRAM pooled mirror when available, otherwise gather pooled keys from RAM
            ggml_tensor * pooled = nullptr;
            if (use_gpu_pool && last_gpu_sc != nullptr) {
                pooled = ggml_view_3d(ctx0, last_gpu_sc, idx_dim, 1, n_pool,
                        last_gpu_sc->nb[1], last_gpu_sc->nb[1], 0);
            } else if (qwen4exp_idx_type_direct(last_sc->type)) {
                ggml_tensor * p_args[2] = { last_sc, inp_kpool->pool_cells };
                pooled = ggml_custom_4d(ctx0, last_sc->type, idx_dim, 1, n_pool, 1,
                        p_args, 2, qwen4exp_gather_raw_rows_cpu, GGML_N_TASKS_MAX, nullptr);
                pooled->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 0;
                ggml_backend_sched_set_tensor_backend(sched, pooled, backend_cpu);
            } else {
                pooled = ggml_get_rows(ctx0, last_sc, inp_kpool->pool_cells);
                ggml_backend_sched_set_tensor_backend(sched, pooled, backend_cpu);
                pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
            }
            cb(pooled, "indexer_k", il);

            auto [top_k, top_score] = build_qsa_score_topk(inp_kpool, q_idx, pooled, 68LL * 1024 * 1024, il);

            const int64_t cap    = qwen4exp_prefill_compact_cap();
            const int64_t g_cap  = std::max<int64_t>(1, (cap + n_sel - 1) / std::max<int64_t>(n_sel, 1));
            const int64_t g_size = n_kv <= std::max<int64_t>(32768, cap / 2)
                ? std::min<int64_t>(n_tokens, 512)
                : g_cap;

            std::vector<ggml_tensor *> outs;
            for (int64_t t0 = 0; t0 < n_tokens; t0 += g_size) {
                const int64_t ng     = std::min<int64_t>(g_size, n_tokens - t0);
                const bool    single = (t0 == 0 && ng == n_tokens);

                ggml_tensor * tk_g   = single ? top_k :
                    ggml_view_2d(ctx0, top_k, n_top_pool, ng, top_k->nb[1], (size_t) t0 * top_k->nb[1]);
                ggml_tensor * ts_g   = single ? top_score :
                    ggml_view_2d(ctx0, top_score, n_top_pool, ng, top_score->nb[1], (size_t) t0 * top_score->nb[1]);
                ggml_tensor * tail_g = single ? inp_kpool->tail_idxs :
                    ggml_view_2d(ctx0, inp_kpool->tail_idxs, inp_kpool->tail_idxs->ne[0], ng,
                            inp_kpool->tail_idxs->nb[1], (size_t) t0 * inp_kpool->tail_idxs->nb[1]);
                ggml_tensor * q_g    = single ? q_cur :
                    ggml_view_3d(ctx0, q_cur, n_embd_head, n_head, ng,
                            q_cur->nb[1], q_cur->nb[2], (size_t) t0 * q_cur->nb[2]);

                const int64_t n_compact  = GGML_PAD(std::min<int64_t>(n_kv, ng * n_sel), 256);
                const bool    use_prefix = allow_prefix_copy && ng > 1 && n_compact >= 4096;
                const int64_t ng_pad     = use_prefix ? GGML_PAD(ng, mask_pad) : ng;

                ggml_tensor * cidx_args[4] = { tk_g, inp_kpool->pool_idxs, tail_g, ts_g };
                ggml_tensor * compact_idxs = ggml_custom_4d(ctx0, GGML_TYPE_I32, n_compact, 1, 1, 1,
                        cidx_args, 4, qwen4exp_compact_idxs_cpu, 1, nullptr);
                compact_idxs->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 1;
                compact_idxs->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) n_kv;
                ggml_backend_sched_set_tensor_backend(sched, compact_idxs, backend_cpu);

                ggml_tensor * mask_4d = build_compact_mask(
                        compact_idxs, tk_g, tail_g, ts_g, n_compact, ng, ng_pad);

                ggml_tensor * k_args[3] = { k, compact_idxs, cpy_k };
                ggml_tensor * k_compact = ggml_custom_4d(ctx0, k->type, n_embd_head, n_head_kv, n_compact, 1,
                        k_args, 3, qwen4exp_gather_raw_rows_cpu, GGML_N_TASKS_MAX, nullptr);
                k_compact->op_params[GGML_INTERNAL_OP_PARAMS + 0] = use_prefix ? 1 : 0;
                ggml_backend_sched_set_tensor_backend(sched, k_compact, backend_cpu);

                ggml_tensor * v_args[3] = { v, compact_idxs, cpy_v };
                ggml_tensor * v_compact = ggml_custom_4d(ctx0, v->type, n_embd_head, n_head_kv, n_compact, 1,
                        v_args, 3, qwen4exp_gather_raw_rows_cpu, GGML_N_TASKS_MAX, nullptr);
                v_compact->op_params[GGML_INTERNAL_OP_PARAMS + 0] = use_prefix ? 1 : 0;
                ggml_backend_sched_set_tensor_backend(sched, v_compact, backend_cpu);

                ggml_tensor * out_g = build_attn_mha(q_g, k_compact, v_compact, mask_4d,
                        nullptr, nullptr, nullptr, nullptr, nullptr, use_prefix ? n_sel : 0, kq_scale, il);
                ggml_tensor * fa = out_g;
                while (fa->view_src) {
                    fa = fa->view_src;
                }
                qwen4exp_pin_if_supported(sched, fa, backend_gpu);
                if (!single) {
                    // dup the tiny chunk output so ggml-alloc frees FLASH_ATTN_EXT f16_extra before the next chunk
                    out_g = ggml_dup(ctx0, out_g);
                    qwen4exp_pin_if_supported(sched, out_g, backend_gpu);
                }
                ggml_build_forward_expand(gf, out_g);
                outs.push_back(out_g);
            }

            cur = qwen4exp_concat_tree(ctx0, std::move(outs), 1);
        }
    } else if (cparams.offload_kqv && cparams.flash_attn && kv_layout_ok && n_kv > n_sel_pad && stream_on) {
        // Path 2: VRAM-resident compact F16 gather (keeps MTP draft and long-ctx GPU KV bounded)
        ggml_tensor * pooled = ggml_get_rows(ctx0, last_sc, inp_kpool->pool_cells);
        pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
        cb(pooled, "indexer_k", il);

        auto [top_k, top_score] = build_qsa_score_topk(inp_kpool, q_idx, pooled, 32LL * 1024 * 1024, il);

        ggml_tensor * k_flat = ggml_view_2d(ctx0, k, n_embd_head * n_head_kv, n_kv, k->nb[2], 0);
        ggml_tensor * v_flat = ggml_view_2d(ctx0, v, n_embd_head * n_head_kv, n_kv, v->nb[2], 0);

        const int64_t g_size = n_tokens == 1 ? 1 : 8;
        const int64_t pad    = n_sel_pad - n_sel;

        std::vector<ggml_tensor *> outs;
        for (int64_t t0 = 0; t0 < n_tokens; t0 += g_size) {
            const int64_t ng     = std::min<int64_t>(g_size, n_tokens - t0);
            const bool    single = (t0 == 0 && ng == n_tokens);

            ggml_tensor * tk_g   = single ? top_k :
                ggml_view_2d(ctx0, top_k, n_top_pool, ng, top_k->nb[1], (size_t) t0 * top_k->nb[1]);
            ggml_tensor * ts_g   = single ? top_score :
                ggml_view_2d(ctx0, top_score, n_top_pool, ng, top_score->nb[1], (size_t) t0 * top_score->nb[1]);
            ggml_tensor * tail_g = single ? inp_kpool->tail_idxs :
                ggml_view_2d(ctx0, inp_kpool->tail_idxs, inp_kpool->tail_idxs->ne[0], ng,
                        inp_kpool->tail_idxs->nb[1], (size_t) t0 * inp_kpool->tail_idxs->nb[1]);
            ggml_tensor * q_g    = single ? q_cur :
                ggml_view_3d(ctx0, q_cur, n_embd_head, n_head, ng,
                        q_cur->nb[1], q_cur->nb[2], (size_t) t0 * q_cur->nb[2]);

            ggml_tensor * sel_pool = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
                    ggml_reshape_1d(ctx0, tk_g, n_top_pool * ng));
            sel_pool = ggml_reshape_2d(ctx0, sel_pool, kpool * n_top_pool, ng);
            ggml_tensor * sel_idx_g = ggml_concat(ctx0, sel_pool, tail_g, 0); // [n_sel, ng]

            // live = 1 for visible picked pools and non-sentinel tail cells, 0 otherwise
            ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, ts_g, 1.0f, 1.0f), 0.0f, 1.0f);
            live_pool = ggml_reshape_2d(ctx0,
                    ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, live_pool, 1, n_top_pool, ng), kpool, n_top_pool, ng, 1),
                    kpool * n_top_pool, ng);
            ggml_tensor * live_tail = ggml_cast(ctx0, tail_g, GGML_TYPE_F32);
            live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
            ggml_tensor * live_g = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, ng]

            // map dead/sentinel slots to row 0 so get_rows stays in-bounds, and pad to multiple of 256
            ggml_tensor * safe_idx_f = ggml_mul(ctx0, ggml_cast(ctx0, sel_idx_g, GGML_TYPE_F32), live_g);
            if (pad > 0) {
                safe_idx_f = ggml_pad(ctx0, safe_idx_f, (int) pad, 0, 0, 0);
                live_g     = ggml_pad(ctx0, live_g,     (int) pad, 0, 0, 0);
            }
            ggml_tensor * safe_idx_1d = ggml_reshape_1d(ctx0, ggml_cast(ctx0, safe_idx_f, GGML_TYPE_I32), n_sel_pad * ng);

            // -1e9 overflows F16 to exact -INFINITY while 1.0*1e9 - 1e9 == 0.0
            ggml_tensor * mask_g = ggml_cast(ctx0, ggml_scale_bias(ctx0, live_g, 1e9f, -1e9f), GGML_TYPE_F16);
            mask_g = ggml_reshape_4d(ctx0, mask_g, n_sel_pad, 1, 1, ng);

            ggml_tensor * k_g = ggml_cast(ctx0, ggml_get_rows(ctx0, k_flat, safe_idx_1d), GGML_TYPE_F16);
            ggml_build_forward_expand(gf, k_g);
            ggml_tensor * v_g = ggml_cast(ctx0, ggml_get_rows(ctx0, v_flat, safe_idx_1d), GGML_TYPE_F16);

            k_g = ggml_reshape_4d(ctx0, k_g, n_embd_head, n_head_kv, n_sel_pad, ng);
            v_g = ggml_reshape_4d(ctx0, v_g, n_embd_head, n_head_kv, n_sel_pad, ng);

            ggml_tensor * out_g = build_attn_mha(q_g, k_g, v_g, mask_g,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
            ggml_build_forward_expand(gf, out_g);
            outs.push_back(out_g);
        }

        cur = qwen4exp_concat_tree(ctx0, std::move(outs), 1);
    } else {
        // Path 3: fallback using dense additive mask over full KV cache
        ggml_tensor * pooled = ggml_get_rows(ctx0, last_sc, inp_kpool->pool_cells);
        if (!cparams.offload_kqv) {
            ggml_backend_sched_set_tensor_backend(sched, pooled, backend_cpu);
        }
        pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
        cb(pooled, "indexer_k", il);

        ggml_tensor * sel = build_qsa_sel(inp_kpool, q_idx, pooled, il);

        const int64_t n_stream = k->ne[3];
        GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1] / n_stream, 1, n_stream);
        cb(sel, "kq_mask_qsa", il);

        cur = build_attn_mha(q_cur, k, v, sel, nullptr, nullptr, nullptr, nullptr, nullptr, n_sel, kq_scale, il);
    }

    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur); // [ (n_embd_head * 2) * n_head, n_tokens ]
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur);
    cb(Vcur, "Vcur", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (qsa) {
        // Compute all GPU projections and Hadamard rotations before touching RAM KV
        if (inp->self_k_rot[il]) {
            Qcur = llama_mul_mat_hadamard(ctx0, Qcur, inp->self_k_rot[il]);
            Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp->self_k_rot[il]);
        }
        if (inp->self_v_rot[il]) {
            Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp->self_v_rot[il]);
        }

        const int64_t idx_dim = hparams.indexer_head_size;
        const int64_t n_idx_h = hparams.indexer_n_head;

        ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
        cb(k_raw, "indexer_k_raw", il);
        ggml_tensor * pzero  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
        ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2 * idx_dim, 1, n_tokens);

        ggml_tensor * q_idx = build_lora_mm(model.layers[il].index_q_proj, cur);
        q_idx = ggml_reshape_3d(ctx0, q_idx, idx_dim, n_idx_h, n_tokens);
        q_idx = build_norm(q_idx, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
        q_idx = build_rope(q_idx, inp_pos, il);
        cb(q_idx, "indexer_q", il);

        // Expand GPU projections together so they stay in the preceding GPU split
        ggml_build_forward_expand(gf, Qcur);
        ggml_build_forward_expand(gf, Vcur);
        ggml_build_forward_expand(gf, Kcur);
        ggml_build_forward_expand(gf, packed);
        ggml_build_forward_expand(gf, q_idx);

        cur = build_attn_qsa(inp, mctx_hyb, inp_kpool, Qcur, Kcur, Vcur, q_idx, packed, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);

    // shared experts, as in the Qwen3Next reference
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        return rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }
    }

    {
        ggml_tensor * ple = model.per_layer_tok_embd;

        const bool prefetch = model.can_prefetch.count(ple);
        if (prefetch) {
            llama_prefetch_rows(ple, idx.data(), idx.size());
        }
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0);

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb->get_attn());

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * w = model.layers[il].ple_conv1d;

    ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
    ggml_tensor * kshape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
    ggml_tensor * im = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
    ggml_tensor * x = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
    ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
    y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
    ggml_tensor * conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
