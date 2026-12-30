// Copyright © 2023-2024 Apple Inc.

#include <cassert>
#include <cmath>

#include "mlx/backend/cpu/copy.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/backend/cpu/simd/simd.h"
#if defined(MLX_USE_HIGHWAY_KERNELS)
#include "mlx/backend/cpu/threading/common.h"
#endif // MLX_USE_HIGHWAY_KERNELS
#include "mlx/dtype_utils.h"
#include "mlx/primitives.h"
#include "mlx/types/limits.h"

namespace mlx::core {

namespace {

using namespace mlx::core::simd;

// Rows up to this length are summed as one block, so they keep their results.
constexpr int sum_block = 4096;

#if defined(MLX_USE_HIGHWAY_KERNELS)
// Process a single row of softmax
#endif // MLX_USE_HIGHWAY_KERNELS
template <typename T, typename AccT>
#if defined(MLX_USE_HIGHWAY_KERNELS)
void softmax_row(const T* in_ptr, T* out_ptr, int M, bool zero_if_all_neg_inf) {
  constexpr bool same_t = std::is_same_v<T, AccT>;
  constexpr int N = std::min(max_size<AccT>, max_size<T>);

  const T* current_in_ptr;
  T* current_out_ptr;

  // Find the maximum
  current_in_ptr = in_ptr;
  Simd<AccT, N> vmaximum(numeric_limits<AccT>::lowest());
  size_t s = M;
  while (s >= N) {
    Simd<AccT, N> vals = load<T, N>(current_in_ptr);
    vmaximum = maximum(vals, vmaximum);
    current_in_ptr += N;
    s -= N;
  }

  AccT maximum = max(vmaximum);
  while (s-- > 0) {
    maximum = std::max(maximum, static_cast<AccT>(*current_in_ptr));
    current_in_ptr++;
  }

  // Compute the normalizer and the exponentials. A row longer than sum_block
  // sums each block on its own, then adds the block sums.
  current_out_ptr = out_ptr;
  current_in_ptr = in_ptr;
  auto block_normalizer = [&](size_t n) {
    Simd<AccT, N> vnormalizer(0.0);
    while (n >= N) {
      Simd<AccT, N> vexp = load<T, N>(current_in_ptr);
      vexp = exp(vexp - maximum);
      if constexpr (same_t) {
        store(current_out_ptr, vexp);
      }
      vnormalizer = vnormalizer + vexp;
      current_in_ptr += N;
      current_out_ptr += N;
      n -= N;
    }
    AccT block_sum = sum(vnormalizer);
    while (n-- > 0) {
      AccT _exp = std::exp(*current_in_ptr - maximum);
      if constexpr (same_t) {
        *current_out_ptr = _exp;
      }
      block_sum += _exp;
      current_in_ptr++;
      current_out_ptr++;
    }
    return block_sum;
  };
  size_t block = std::min<size_t>(M, sum_block);
  AccT normalizer = block_normalizer(block);
  for (s = M - block; s > 0; s -= block) {
    block = std::min<size_t>(s, sum_block);
    normalizer += block_normalizer(block);
  }
  // The normalizer is 0 only if all the inputs are -inf
  if (normalizer != 0 || !zero_if_all_neg_inf) {
    normalizer = 1 / normalizer;
  }

  // Normalize
  current_out_ptr = out_ptr;
  current_in_ptr = in_ptr;
  s = M;
  while (s >= N) {
    if constexpr (same_t) {
      store(
          current_out_ptr,
          Simd<T, N>(load<T, N>(current_out_ptr) * normalizer));
    } else {
      Simd<AccT, N> vexp = load<T, N>(current_in_ptr);
      vexp = exp(vexp - maximum) * normalizer;
      store(current_out_ptr, Simd<T, N>(vexp));
      current_in_ptr += N;
    }
    current_out_ptr += N;
    s -= N;
  }
  while (s-- > 0) {
    if constexpr (same_t) {
      *current_out_ptr *= normalizer;
    } else {
      AccT _exp = std::exp(*current_in_ptr - maximum);
      *current_out_ptr = static_cast<T>(_exp * normalizer);
      current_in_ptr++;
    }
    current_out_ptr++;
  }
}

template <typename T, typename AccT>
#endif // MLX_USE_HIGHWAY_KERNELS
void softmax(
    const array& in,
    array& out,
    bool zero_if_all_neg_inf,
    Stream stream) {
  auto& encoder = cpu::get_command_encoder(stream);
  encoder.set_input_array(in);
  encoder.set_output_array(out);

  const T* in_ptr = in.data<T>();
  T* out_ptr = out.data<T>();

  int M = in.shape().back();
  int L = in.data_size() / M;

#if !defined(MLX_USE_HIGHWAY_KERNELS)
  encoder.dispatch([in_ptr, out_ptr, M, L, zero_if_all_neg_inf]() mutable {
    constexpr bool same_t = std::is_same_v<T, AccT>;
    constexpr int N = std::min(max_size<AccT>, max_size<T>);
#else
  // Parallelize over rows, limited by number of rows
  auto& pool = cpu::ThreadPool::instance();
  // Only parallelize if we have enough rows and elements
  // Each row needs enough work (M elements) to justify threading overhead
  int nth = std::min(pool.max_threads(), L);
  size_t total_elements = static_cast<size_t>(L) * M;
  if (total_elements < cpu::MIN_TOTAL_ELEMENTS) {
    nth = 1;
  }
#endif // MLX_USE_HIGHWAY_KERNELS

#if !defined(MLX_USE_HIGHWAY_KERNELS)
    const T* current_in_ptr;
    T* current_out_ptr;
#else
  if (nth > 1) {
    encoder.dispatch([in_ptr, out_ptr, M, L, nth, zero_if_all_neg_inf, &pool]() {
      pool.parallel_for(nth, [=](int tid, int num_threads) {
        // Divide rows among threads
        int rows_per_thread = (L + num_threads - 1) / num_threads;
        int row_start = rows_per_thread * tid;
        int row_end = std::min(row_start + rows_per_thread, L);
#endif // MLX_USE_HIGHWAY_KERNELS

#if !defined(MLX_USE_HIGHWAY_KERNELS)
    for (int i = 0; i < L; i++, in_ptr += M, out_ptr += M) {
      // Find the maximum
      current_in_ptr = in_ptr;
      Simd<AccT, N> vmaximum(numeric_limits<AccT>::lowest());
      size_t s = M;
      while (s >= N) {
        Simd<AccT, N> vals = load<T, N>(current_in_ptr);
        vmaximum = maximum(vals, vmaximum);
        current_in_ptr += N;
        s -= N;
      }
#else
        const T* row_in = in_ptr + row_start * M;
        T* row_out = out_ptr + row_start * M;
#endif // MLX_USE_HIGHWAY_KERNELS

#if !defined(MLX_USE_HIGHWAY_KERNELS)
      AccT maximum = max(vmaximum);
      while (s-- > 0) {
        maximum = std::max(maximum, static_cast<AccT>(*current_in_ptr));
        current_in_ptr++;
      }

      // Compute the normalizer and the exponentials. A row longer than
      // sum_block sums each block on its own, then adds the block sums.
      AccT normalizer;
      if (M <= sum_block) {
        Simd<AccT, N> vnormalizer(0.0);
        current_out_ptr = out_ptr;
        current_in_ptr = in_ptr;
        s = M;
        while (s >= N) {
          Simd<AccT, N> vexp = load<T, N>(current_in_ptr);
          vexp = exp(vexp - maximum);
          if constexpr (same_t) {
            store(current_out_ptr, vexp);
          }
          vnormalizer = vnormalizer + vexp;
          current_in_ptr += N;
          current_out_ptr += N;
          s -= N;
        }
        normalizer = sum(vnormalizer);
        while (s-- > 0) {
          AccT _exp = std::exp(*current_in_ptr - maximum);
          if constexpr (same_t) {
            *current_out_ptr = _exp;
          }
          normalizer += _exp;
          current_in_ptr++;
          current_out_ptr++;
        }
      } else {
        current_out_ptr = out_ptr;
        current_in_ptr = in_ptr;
        auto block_normalizer = [&](size_t n) {
          Simd<AccT, N> vnormalizer(0.0);
          while (n >= N) {
            Simd<AccT, N> vexp = load<T, N>(current_in_ptr);
            vexp = exp(vexp - maximum);
            if constexpr (same_t) {
              store(current_out_ptr, vexp);
            }
            vnormalizer = vnormalizer + vexp;
            current_in_ptr += N;
            current_out_ptr += N;
            n -= N;
          }
          AccT block_sum = sum(vnormalizer);
          while (n-- > 0) {
            AccT _exp = std::exp(*current_in_ptr - maximum);
            if constexpr (same_t) {
              *current_out_ptr = _exp;
            }
            block_sum += _exp;
            current_in_ptr++;
            current_out_ptr++;
          }
          return block_sum;
        };
        size_t block = std::min<size_t>(M, sum_block);
        normalizer = block_normalizer(block);
        for (s = M - block; s > 0; s -= block) {
          block = std::min<size_t>(s, sum_block);
          normalizer += block_normalizer(block);
        }
      }
      // The normalizer is 0 only if all the inputs are -inf
      if (normalizer != 0 || !zero_if_all_neg_inf) {
        normalizer = 1 / normalizer;
      }

      // Normalize
      current_out_ptr = out_ptr;
      current_in_ptr = in_ptr;
      s = M;
      while (s >= N) {
        if constexpr (same_t) {
          store(
              current_out_ptr,
              Simd<T, N>(load<T, N>(current_out_ptr) * normalizer));
        } else {
          Simd<AccT, N> vexp = load<T, N>(current_in_ptr);
          vexp = exp(vexp - maximum) * normalizer;
          store(current_out_ptr, Simd<T, N>(vexp));
          current_in_ptr += N;
        }
        current_out_ptr += N;
        s -= N;
      }
      while (s-- > 0) {
        if constexpr (same_t) {
          *current_out_ptr *= normalizer;
        } else {
          AccT _exp = std::exp(*current_in_ptr - maximum);
          *current_out_ptr = static_cast<T>(_exp * normalizer);
          current_in_ptr++;
        }
        current_out_ptr++;
      }
    }
  });
#else
        for (int i = row_start; i < row_end; i++) {
          softmax_row<T, AccT>(row_in, row_out, M, zero_if_all_neg_inf);
          row_in += M;
          row_out += M;
        }
      });
    });
  } else {
    encoder.dispatch([in_ptr, out_ptr, M, L, zero_if_all_neg_inf]() mutable {
      for (int i = 0; i < L; i++, in_ptr += M, out_ptr += M) {
        softmax_row<T, AccT>(in_ptr, out_ptr, M, zero_if_all_neg_inf);
      }
    });
  }
#endif // MLX_USE_HIGHWAY_KERNELS
}

} // namespace

void Softmax::eval_cpu(const std::vector<array>& inputs, array& out) {
  assert(inputs.size() == 1);

  // Make sure that the last dimension is contiguous
  auto set_output = [s = stream(), &out](const array& x) {
    if (x.flags().contiguous && x.strides()[x.ndim() - 1] == 1) {
      if (x.is_donatable()) {
        out.copy_shared_buffer(x);
      } else {
        out.set_data(
            allocator::malloc(x.data_size() * x.itemsize()),
            x.data_size(),
            x.strides(),
            x.flags());
      }
      return x;
    } else {
      array x_copy = contiguous_copy_cpu(x, s);
      out.copy_shared_buffer(x_copy);
      return x_copy;
    }
  };

  auto in = set_output(inputs[0]);

  dispatch_all_types(in.dtype(), [&](auto type_tag) {
    using T = MLX_GET_TYPE(type_tag);
    if constexpr (
        std::is_same_v<T, float16_t> || std::is_same_v<T, bfloat16_t>) {
      if (precise_) {
        softmax<T, float>(in, out, zero_if_all_neg_inf_, stream());
      } else {
        softmax<T, T>(in, out, zero_if_all_neg_inf_, stream());
      }
    } else if constexpr (
        std::is_same_v<T, float> || std::is_same_v<T, double>) {
      softmax<T, T>(in, out, zero_if_all_neg_inf_, stream());
    } else {
      throw std::runtime_error(
          "[softmax] Only defined for floating point types.");
    }
  });
}

} // namespace mlx::core
