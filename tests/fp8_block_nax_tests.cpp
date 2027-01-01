#include "doctest/doctest.h"

#include "mlx/mlx.h"

using namespace mlx::core;

namespace {

std::tuple<array, array, array>
make_fp8_block_weight(const Shape& shape, Dtype scale_dtype = float32, int seed = 0) {
  auto k = random::key(seed);
  auto w = random::normal(shape, float32, k);
  int rows = shape[shape.size() - 2];
  int cols = shape[shape.size() - 1];
  int sr = (rows + 127) / 128;
  int sc = (cols + 127) / 128;

  // Pad to [..., sr*128, sc*128] to compute block amax
  int pad_r = sr * 128 - rows;
  int pad_c = sc * 128 - cols;
  std::vector<std::pair<int, int>> pads(shape.size(), {0, 0});
  pads[shape.size() - 2] = {0, pad_r};
  pads[shape.size() - 1] = {0, pad_c};
  auto wp = pad(w, pads);

  Shape tile_shape(shape.begin(), shape.end() - 2);
  tile_shape.push_back(sr);
  tile_shape.push_back(128);
  tile_shape.push_back(sc);
  tile_shape.push_back(128);
  auto wt = reshape(wp, tile_shape);
  auto amax = max(abs(wt), std::vector<int>{-3, -1});
  auto scales = maximum(amax / array(448.0f), array(1e-12f));
  scales = astype(scales, scale_dtype);
  auto scales_f32 = astype(scales, float32);

  auto sc_exp = repeat(repeat(scales_f32, 128, -2), 128, -1);
  sc_exp = slice(sc_exp, Shape(shape.size(), 0), shape);
  auto w_fp8 = to_fp8(w / sc_exp);
  auto w_u32 = view(w_fp8, uint32);
  auto w_hat = from_fp8(w_fp8, float32) * sc_exp;
  eval(w_u32, scales, w_hat);
  return {w_u32, scales, w_hat};
}

void check_close(const array& actual, const array& expected, float tol) {
  auto diff = max(abs(astype(actual, float32) - astype(expected, float32))).item<float>();
  auto denom = std::max(1.0f, max(abs(astype(expected, float32))).item<float>());
  CAPTURE(diff);
  CAPTURE(denom);
  CAPTURE(tol);
  CHECK(diff <= tol * denom);
}

} // namespace

TEST_CASE("test block-scaled fp8 dequantize and qmm across all Metal/NAX paths") {
  if (!metal::is_available()) {
    return;
  }
  auto gpu = Device::gpu;

  // Test shapes hitting:
  // - aligned & unaligned N (130, 200, 256, 1024, 3072)
  // - K % 256 == 0 (fp_qmv_fast) & K % 256 != 0 (fp_qmv)
  // - M across qmv_fast (1), qmv_wide (2,4), qmv_nax (6,8,12), splitk_nax (16,24),
  //   staged qmm_t_nax (32,64,128), tgp qmm_t_nax (unaligned N, M=64)
  std::vector<std::pair<int, int>> shapes = {
      {128, 128},
      {130, 256},
      {200, 384},
      {256, 512},
      {1024, 1024},
      {2048, 2048},
      {1152, 1536},
  };
  std::vector<int> ms = {1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 128};
  std::vector<Dtype> dtypes = {bfloat16, float16, float32};

  for (auto [N, K] : shapes) {
    for (auto scale_dt : std::vector<Dtype>{float32, bfloat16}) {
      auto [wq, scales, w_hat] = make_fp8_block_weight({N, K}, scale_dt, N * 31 + K);

      // Verify dequantize
      auto dq = dequantize(wq, scales, std::nullopt, 128, 8, "fp8", std::nullopt, float32, gpu);
      eval(dq);
      check_close(dq, w_hat, 1e-5f);

      for (auto dt : dtypes) {
        if (scale_dt == bfloat16 && dt != bfloat16) {
          continue;
        }
        float tol = (dt == bfloat16) ? 2e-2f : ((dt == float16) ? 5e-3f : 2e-3f);
        for (int M : ms) {
          if (N >= 2048 && (dt == float16 || (M != 1 && M != 8 && M != 16 && M != 64))) {
            continue;
          }
          auto x = astype(random::normal({M, K}, float32, random::key(M * 17 + N)), dt);
          auto y = quantized_matmul(x, wq, scales, std::nullopt, true, 128, 8, "fp8", std::nullopt, gpu);
          auto ref = matmul(astype(x, float32), transpose(w_hat));
          eval(y, ref);
          CAPTURE(N);
          CAPTURE(K);
          CAPTURE(M);
          CAPTURE(dt);
          check_close(y, ref, tol);
        }
      }
    }
  }

  // Non-transposed qmm_n (M=1, 4, 64)
  for (auto [K, N] : std::vector<std::pair<int, int>>{{200, 256}, {512, 1024}}) {
    auto [wq, scales, w_hat] = make_fp8_block_weight({K, N}, float32, 777 + K);
    for (int M : std::vector<int>{1, 4, 64}) {
      auto x = astype(random::normal({M, K}, float32, random::key(M + K)), bfloat16);
      auto y = quantized_matmul(x, wq, scales, std::nullopt, false, 128, 8, "fp8", std::nullopt, gpu);
      auto ref = matmul(astype(x, float32), w_hat);
      eval(y, ref);
      check_close(y, ref, 2e-2f);
    }
  }

  // Batched 3D qmm_t_nax (aligned & unaligned N)
  for (auto [N, K] : std::vector<std::pair<int, int>>{{256, 512}, {200, 256}}) {
    auto [wq, scales, w_hat] = make_fp8_block_weight({3, N, K}, float32, 999 + N);
    for (int M : std::vector<int>{1, 4, 64}) {
      auto x = astype(random::normal({3, M, K}, float32, random::key(M + 13)), bfloat16);
      auto y = quantized_matmul(x, wq, scales, std::nullopt, true, 128, 8, "fp8", std::nullopt, gpu);
      auto ref = matmul(astype(x, float32), swapaxes(w_hat, -1, -2));
      eval(y, ref);
      check_close(y, ref, 2e-2f);
    }
  }
}

TEST_CASE("test block-scaled fp8 gather_qmm unsorted and sorted NAX paths") {
  if (!metal::is_available()) {
    return;
  }
  auto gpu = Device::gpu;
  int E = 8;

  // Transposed MoE: aligned N & unaligned N, K % 256 == 0 (gather_qmv_fast) & K % 256 != 0
  for (auto [N, K] : std::vector<std::pair<int, int>>{{256, 512}, {200, 384}, {1024, 1024}}) {
    auto [wq, scales, w_hat] = make_fp8_block_weight({E, N, K}, float32, 1234 + N);
    for (bool sorted : {false, true}) {
      for (int T : std::vector<int>{1, 16, 128}) {
        auto x = astype(random::normal({T, 1, 1, K}, float32, random::key(T + 5)), bfloat16);
        auto idx = random::randint(0, E, {T, 2}, uint32, random::key(T + 9));
        if (sorted) {
          idx = sort(reshape(idx, {T * 2}));
          x = reshape(repeat(reshape(x, {T, 1, K}), 2, 1), {T * 2, 1, K});
        }
        auto y = gather_qmm(
            x, wq, scales, std::nullopt, std::nullopt, idx, true, 128, 8, "fp8", std::nullopt, sorted, gpu);
        auto w_sel = take(w_hat, idx, 0);
        auto ref = matmul(astype(x, float32), swapaxes(w_sel, -1, -2));
        eval(y, ref);
        CAPTURE(N);
        CAPTURE(K);
        CAPTURE(T);
        CAPTURE(sorted);
        check_close(y, ref, 2e-2f);
      }
    }
  }

  // Non-transposed sorted gather_qmm_rhs_nax
  {
    int K = 256, N = 512, T = 96;
    auto [wq, scales, w_hat] = make_fp8_block_weight({E, K, N}, float32, 5555);
    auto x = astype(random::normal({T, 1, K}, float32, random::key(77)), bfloat16);
    auto idx = sort(random::randint(0, E, {T}, uint32, random::key(88)));
    auto y = gather_qmm(
        x, wq, scales, std::nullopt, std::nullopt, idx, false, 128, 8, "fp8", std::nullopt, true, gpu);
    auto ref = matmul(astype(x, float32), take(w_hat, idx, 0));
    eval(y, ref);
    check_close(y, ref, 2e-2f);
  }
}
