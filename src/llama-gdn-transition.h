#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

// Column-major per-head state, matching the fused GDN kernel.
template <typename scalar>
class llama_gdn_transition_impl {
public:
    llama_gdn_transition_impl(size_t dim, size_t value_heads, size_t key_heads) :
        dim(dim), value_heads(value_heads), key_heads(key_heads),
        transform(dim * dim * value_heads, 0.0f), zero_state(dim * dim * value_heads, 0.0f) {
        if (dim == 0 || key_heads == 0 || value_heads == 0 || value_heads % key_heads != 0) {
            throw std::invalid_argument("invalid GDN transition dimensions");
        }
        for (size_t h = 0; h < value_heads; ++h) {
            for (size_t i = 0; i < dim; ++i) {
                transform[(h * dim + i) * dim + i] = 1.0f;
            }
        }
    }

    void append(const float * key, const float * value, const float * log_gate, const float * beta) {
        for (size_t h = 0; h < value_heads; ++h) {
            const float * k = key + (h % key_heads) * dim;
            const float * v = value + h * dim;
            const scalar g = std::exp(log_gate[h]);
            const scalar b = beta[h];
            scalar * a = transform.data() + h * dim * dim;
            scalar * u = zero_state.data() + h * dim * dim;
            for (size_t col = 0; col < dim; ++col) {
                scalar ak = 0.0f;
                scalar uk = 0.0f;
                for (size_t row = 0; row < dim; ++row) {
                    ak += k[row] * a[col * dim + row];
                    uk += k[row] * u[col * dim + row];
                }
                const scalar da = -g * b * ak;
                const scalar du = b * (v[col] - g * uk);
                for (size_t row = 0; row < dim; ++row) {
                    a[col * dim + row] = g * a[col * dim + row] + k[row] * da;
                    u[col * dim + row] = g * u[col * dim + row] + k[row] * du;
                }
            }
        }
        ++tokens;
    }

    std::vector<float> apply(const float * initial) const {
        std::vector<scalar> output(zero_state);
        for (size_t h = 0; h < value_heads; ++h) {
            const scalar * a = transform.data() + h * dim * dim;
            const float * s = initial + h * dim * dim;
            scalar * dst = output.data() + h * dim * dim;
            for (size_t col = 0; col < dim; ++col) {
                for (size_t j = 0; j < dim; ++j) {
                    const float s_j = s[col * dim + j];
                    for (size_t row = 0; row < dim; ++row) {
                        dst[col * dim + row] += a[j * dim + row] * s_j;
                    }
                }
            }
        }
        return std::vector<float>(output.begin(), output.end());
    }

    size_t size_bytes() const { return (transform.size() + zero_state.size()) * sizeof(scalar); }
    size_t n_tokens() const { return tokens; }
    size_t head_dim() const { return dim; }
    size_t n_heads() const { return value_heads; }
    const scalar * transform_data() const { return transform.data(); }
    const scalar * zero_state_data() const { return zero_state.data(); }

    void replace(const scalar * new_transform, const scalar * new_zero_state, size_t additional_tokens) {
        std::copy(new_transform, new_transform + transform.size(), transform.begin());
        std::copy(new_zero_state, new_zero_state + zero_state.size(), zero_state.begin());
        tokens += additional_tokens;
    }

private:
    size_t dim;
    size_t value_heads;
    size_t key_heads;
    size_t tokens = 0;
    std::vector<scalar> transform;
    std::vector<scalar> zero_state;
};

using llama_gdn_transition = llama_gdn_transition_impl<float>;
using llama_gdn_transition_fp64 = llama_gdn_transition_impl<double>;
