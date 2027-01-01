// Copyright © 2026 Apple Inc.

#include "doctest/doctest.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/mlx.h"
#include "mlx/primitives.h"

using namespace mlx::core;

TEST_CASE("test empty gather output constructs without dividing by zero") {
  for (auto device : {Device::cpu, Device::gpu}) {
    if (!is_available(device)) {
      continue;
    }
    auto stream = new_stream(device);
    auto output = gather_qmm(
        ones({16, 1, 512}, bfloat16, stream),
        zeros({4, 0, 64}, uint32, stream),
        zeros({4, 0, 8}, float16, stream),
        zeros({4, 0, 8}, float16, stream),
        std::nullopt,
        zeros({16}, uint32, stream),
        true,
        64,
        4,
        "affine",
        std::nullopt,
        true,
        stream);
    CHECK(output.shape() == Shape{16, 1, 0});
    CHECK(output.dtype() == float32);
    CHECK(output.primitive().stream() == stream);
  }
}

TEST_CASE("test mixed affine gather storage follows the selected consumer") {
  for (auto device : {Device::cpu, Device::gpu}) {
    if (!is_available(device)) {
      continue;
    }
    auto stream = new_stream(device);
    for (int bits : {4, 8}) {
      for (int experts : {2, 4}) {
        for (int rows : {1, 15, 16}) {
          for (bool sorted : {false, true}) {
            CAPTURE(device);
            CAPTURE(bits);
            CAPTURE(experts);
            CAPTURE(rows);
            CAPTURE(sorted);
            auto x = ones({rows, 1, 512}, bfloat16, stream);
            auto w = zeros({experts, 8, 512 * bits / 32}, uint32, stream);
            auto scales = zeros({experts, 8, 8}, float16, stream);
            // Packed zeros plus exact biases expose half/BF16 reinterpretation
            // independently of matmul reduction order.
            auto bias = broadcast_to(
                reshape(
                    multiply(
                        add(arange(experts, float32, stream), array(1.0f)),
                        array(0.03125f),
                        stream),
                    {experts, 1, 1},
                    stream),
                {experts, 8, 8},
                stream);
            bias = astype(bias, float16, stream);
            auto ids = floor_divide(
                multiply(arange(rows, uint32, stream), array(experts, uint32)),
                array(rows, uint32),
                stream);
            auto output = gather_qmm(
                x,
                w,
                scales,
                bias,
                std::nullopt,
                ids,
                true,
                64,
                bits,
                "affine",
                std::nullopt,
                sorted,
                stream);
            const bool matrix = sorted && rows >= 16 && rows / experts >= 4;
            const bool mixed_vector =
                (device == Device::cpu || metal::is_available()) && !matrix;
            CHECK(output.dtype() == (mixed_vector ? bfloat16 : float32));
            CHECK(output.primitive().stream() == stream);
            auto expected = broadcast_to(
                reshape(
                    multiply(
                        add(astype(ids, float32, stream), array(1.0f)),
                        array(16.0f),
                        stream),
                    {rows, 1, 1},
                    stream),
                {rows, 1, 8},
                stream);
            CHECK(array_equal(
                      astype(output, float32, stream), expected, false, stream)
                      .item<bool>());
            synchronize(stream);
          }
        }
      }
    }
  }
}

TEST_CASE("test explicit gather lhs indices preserve mixed vector dispatch") {
  if (!is_available(Device::gpu) || !metal::is_available()) {
    return;
  }
  auto stream = new_stream(Device::gpu);
  auto x = ones({16, 1, 512}, bfloat16, stream);
  auto w = zeros({2, 8, 64}, uint32, stream);
  auto scales = zeros({2, 8, 8}, float16, stream);
  auto biases = full({2, 8, 8}, 0.03125f, float16, stream);
  auto lhs = arange(16, uint32, stream);
  auto rhs = zeros({16}, uint32, stream);
  auto output = gather_qmm(
      x,
      w,
      scales,
      biases,
      lhs,
      rhs,
      true,
      64,
      4,
      "affine",
      std::nullopt,
      true,
      stream);
  CHECK(output.dtype() == bfloat16);
  CHECK(array_equal(
            output, full({16, 1, 8}, 16.0f, bfloat16, stream), false, stream)
            .item<bool>());
  synchronize(stream);
}

TEST_CASE("test affine quantized matmul casts preserve explicit stream") {
  for (auto device : {Device::cpu, Device::gpu}) {
    if (!is_available(device)) {
      continue;
    }
    auto stream = new_stream(device);
    REQUIRE_FALSE(stream == default_stream(device));
    for (int bits : {2, 3, 4, 5, 6, 8}) {
      for (int group_size : {32, 64}) {
        for (int rows : {1, 3}) {
          CAPTURE(device);
          CAPTURE(bits);
          CAPTURE(group_size);
          CAPTURE(rows);
          // Seven output rows exclude the mixed BF16/F16 QMV fast path.
          // Both activations and affine metadata must promote to F32 here.
          auto weights = reshape(
              sin(arange(7 * 512, float32, stream), stream), {7, 512}, stream);
          auto q = quantize(
              astype(weights, float16, stream),
              group_size,
              bits,
              "affine",
              std::nullopt,
              stream);
          auto x = astype(
              reshape(
                  cos(arange(rows * 512, float32, stream), stream),
                  {rows, 512},
                  stream),
              bfloat16,
              stream);
          eval(x, q[0], q[1], q[2]);
          auto y = quantized_matmul(
              x,
              q[0],
              q[1],
              q[2],
              true,
              group_size,
              bits,
              "affine",
              std::nullopt,
              stream);
          REQUIRE(y.has_primitive());
          CHECK(y.primitive().stream() == stream);
          CHECK(y.dtype() == float32);
          REQUIRE(y.inputs().size() == 4);
          for (int input : {0, 2, 3}) {
            REQUIRE(y.inputs()[input].has_primitive());
            CHECK(y.inputs()[input].dtype() == float32);
            CHECK(y.inputs()[input].primitive().stream() == stream);
          }
          // Scheduling must not change arithmetic: compare against explicitly
          // promoted inputs on the requested stream, with exact equality.
          auto reference = quantized_matmul(
              astype(x, float32, stream),
              q[0],
              astype(q[1], float32, stream),
              astype(q[2], float32, stream),
              true,
              group_size,
              bits,
              "affine",
              std::nullopt,
              stream);
          CHECK(array_equal(y, reference, false, stream).item<bool>());
          synchronize(stream);
        }
      }
    }
  }
}

namespace {

// bf16 x with f16 biases and, by default, f16 scales, in the mixed path's
// layout. The f16 values need f16's precision. Every partial sum is exact
// in float32.
struct MixedInputs {
  array x, w, scales, biases;
  // The float32 weights the codes stand for; none at 6 bits.
  std::optional<array> deq;
};

MixedInputs mixed_inputs(int bits, Stream s, Dtype scales_type = float16) {
  constexpr int N = 32, K = 512;
  auto g = reshape(arange(N * K / 64, s), {N, K / 64}, s);
  auto odd = add(multiply(remainder(g, array(4), s), array(2), s), array(1), s);
  // Scales of other types are the integers 1 and 2.
  auto scales = scales_type == float16
      ? add(divide(astype(odd, float32, s), array(256.0f), s), array(1.0f), s)
      : astype(add(remainder(g, array(2), s), array(1), s), float32, s);
  auto biases =
      add(astype(subtract(remainder(g, array(5), s), array(2), s), float32, s),
          array(1.0f / 256),
          s);
  auto x = subtract(remainder(arange(K, s), array(7), s), array(3), s);
  auto codes = reshape(
      remainder(arange(N * K, s), array(bits == 4 ? 13 : 15), s), {N, K}, s);
  auto pack = [&]() {
    // Code j of a word is at bits [bits * j, bits * (j + 1)).
    int per = 32 / bits;
    auto words = reshape(astype(codes, uint32, s), {N, K / per, per}, s);
    auto shift = astype(multiply(arange(per, s), array(bits), s), uint32, s);
    return sum(left_shift(words, shift, s), -1, false, s);
  };
  auto w = bits == 6
      ? quantize(
            reshape(sin(arange(N * K, float32, s), s), {N, K}, s),
            64,
            6,
            "affine",
            std::nullopt,
            s)[0]
      : pack();
  std::optional<array> deq;
  if (bits != 6) {
    deq =
        add(multiply(repeat(scales, 64, 1, s), astype(codes, float32, s), s),
            repeat(biases, 64, 1, s),
            s);
  }
  return {
      astype(reshape(x, {1, K}, s), bfloat16, s),
      w,
      astype(scales, scales_type, s),
      astype(biases, float16, s),
      deq};
}

} // namespace

TEST_CASE("test mixed bf16 and f16 quantized_matmul") {
  // As on Metal: bf16 at 4 and 8 bits, from the f16 values with float32
  // sums, rounded once. The inputs and references are built on the CPU.
  auto cpu = new_stream(Device::cpu);
  for (auto device : {Device::cpu, Device::gpu}) {
    if (!is_available(device)) {
      continue;
    }
    auto s = new_stream(device);
    for (int bits : {4, 8}) {
      CAPTURE(device);
      CAPTURE(bits);
      auto [x, w, scales, biases, deq] = mixed_inputs(bits, cpu);
      auto y = quantized_matmul(
          x, w, scales, biases, true, 64, bits, "affine", std::nullopt, s);
      // A BLAS matmul, not the quantized kernels.
      auto ref = matmul(astype(x, float32, cpu), transpose(*deq, cpu), cpu);
      CHECK(y.dtype() == bfloat16);
      CHECK(
          array_equal(y, astype(ref, bfloat16, cpu), false, cpu).item<bool>());
    }
  }
  // 6 bits keeps its float32 output: the op still promotes.
  auto [x, w, scales, biases, deq] = mixed_inputs(6, cpu);
  auto y = quantized_matmul(
      x, w, scales, biases, true, 64, 6, "affine", std::nullopt, cpu);
  CHECK(y.dtype() == float32);
  CHECK(y.inputs()[0].dtype() == float32);
  auto ref = quantized_matmul(
      astype(x, float32, cpu),
      w,
      astype(scales, float32, cpu),
      astype(biases, float32, cpu),
      true,
      64,
      6,
      "affine",
      std::nullopt,
      cpu);
  CHECK(array_equal(y, ref, false, cpu).item<bool>());
}

TEST_CASE("test mixed bf16 and f16 gather_qmm") {
  // One expert: the same dtype and values as quantized_matmul gives.
  auto cpu = new_stream(Device::cpu);
  auto expert = array({0}, uint32);
  auto one = [&](const array& a) { return expand_dims(a, 0, cpu); };
  for (auto device : {Device::cpu, Device::gpu}) {
    if (!is_available(device)) {
      continue;
    }
    auto s = new_stream(device);
    for (int bits : {4, 8}) {
      CAPTURE(device);
      CAPTURE(bits);
      auto [x, w, scales, biases, deq] = mixed_inputs(bits, cpu);
      auto g = gather_qmm(
          x,
          one(w),
          one(scales),
          one(biases),
          std::nullopt,
          expert,
          true,
          64,
          bits,
          "affine",
          std::nullopt,
          false,
          s);
      auto ref = matmul(astype(x, float32, cpu), transpose(*deq, cpu), cpu);
      ref = astype(reshape(ref, {1, 1, ref.shape(-1)}, cpu), bfloat16, cpu);
      CHECK(g.dtype() == bfloat16);
      CHECK(array_equal(g, ref, false, cpu).item<bool>());
    }
  }
  // 6 bits promotes, as in quantized_matmul.
  auto [x, w, scales, biases, deq] = mixed_inputs(6, cpu);
  auto g = gather_qmm(
      x,
      one(w),
      one(scales),
      one(biases),
      std::nullopt,
      expert,
      true,
      64,
      6,
      "affine",
      std::nullopt,
      false,
      cpu);
  CHECK(g.dtype() == float32);
  CHECK(g.inputs()[0].dtype() == float32);
  auto ref = gather_qmm(
      astype(x, float32, cpu),
      one(w),
      one(astype(scales, float32, cpu)),
      one(astype(biases, float32, cpu)),
      std::nullopt,
      expert,
      true,
      64,
      6,
      "affine",
      std::nullopt,
      false,
      cpu);
  CHECK(array_equal(g, ref, false, cpu).item<bool>());
}

TEST_CASE("test int16 scales with f16 biases promote") {
  // Only f16 scales take the mixed path. Other scales promote to float32.
  auto cpu = new_stream(Device::cpu);
  auto expert = array({0}, uint32);
  auto one = [&](const array& a) { return expand_dims(a, 0, cpu); };
  for (auto device : {Device::cpu, Device::gpu}) {
    if (!is_available(device)) {
      continue;
    }
    for (int bits : {4, 8}) {
      CAPTURE(device);
      CAPTURE(bits);
      auto [x, w, scales, biases, deq] = mixed_inputs(bits, cpu, int16);
      auto ref = matmul(astype(x, float32, cpu), transpose(*deq, cpu), cpu);
      // A failed op leaves its error on its stream, for the stream's next
      // eval to throw. So each op gets a new stream.
      auto y = quantized_matmul(
          x,
          w,
          scales,
          biases,
          true,
          64,
          bits,
          "affine",
          std::nullopt,
          new_stream(device));
      CHECK(y.dtype() == float32);
      CHECK(array_equal(y, ref, false, cpu).item<bool>());
      auto g = gather_qmm(
          x,
          one(w),
          one(scales),
          one(biases),
          std::nullopt,
          expert,
          true,
          64,
          bits,
          "affine",
          std::nullopt,
          false,
          new_stream(device));
      ref = reshape(ref, {1, 1, ref.shape(-1)}, cpu);
      CHECK(g.dtype() == float32);
      CHECK(array_equal(g, ref, false, cpu).item<bool>());
    }
  }
}

TEST_CASE("test quantized matmul on the cpu with no rows or no K") {
  auto s = Device::cpu;
  int N = 64;
  for (std::string mode : {"affine", "mxfp4"}) {
    bool affine = mode == "affine";
    int group_size = affine ? 64 : 32;
    for (bool transpose : {true, false}) {
      // M = 0 gives an empty output. K = 0 gives an empty sum, which is 0.
      for (int M : {0, 2}) {
        int K = M == 0 ? 64 : 0;
        CAPTURE(mode);
        CAPTURE(transpose);
        CAPTURE(M);
        CAPTURE(K);
        int rows = transpose ? N : K;
        int cols = transpose ? K : N;
        auto w = zeros({rows, cols * 4 / 32}, uint32, s);
        auto scales =
            zeros({rows, cols / group_size}, affine ? float32 : uint8, s);
        std::optional<array> biases;
        if (affine) {
          biases = zeros({rows, cols / group_size}, float32, s);
        }
        auto x = ones({M, K}, float32, s);
        if (K == 0) {
          // Leave a freed buffer of ones of the output's size as the only one
          // in the cache, so an output that is not written is not 0.
          clear_cache();
          auto dirty = full({M, N}, 1.0f, float32, s);
          CHECK_EQ(min(dirty, s).item<float>(), 1.0f);
        }
        auto y = quantized_matmul(
            x,
            w,
            scales,
            biases,
            transpose,
            group_size,
            4,
            mode,
            std::nullopt,
            s);
        CHECK(y.shape() == Shape{M, N});
        // Compare with a scalar, so that no other array takes the buffer.
        CHECK(all(equal(y, array(0.0f), s), s).item<bool>());
      }
    }
  }
}

TEST_CASE("test mixed bf16 and f16 quantized matmul with K = 0") {
  // The mixed path counts the rows of x, which must not divide by K.
  auto s = Device::cpu;
  auto x = ones({1, 0}, bfloat16, s);
  auto w = zeros({64, 0}, uint32, s);
  auto scales = zeros({64, 0}, float16, s);
  auto biases = zeros({64, 0}, float16, s);
  auto y = quantized_matmul(
      x, w, scales, biases, true, 64, 4, "affine", std::nullopt, s);
  CHECK(y.shape() == Shape{1, 64});
  CHECK_EQ(y.dtype(), float32);
  CHECK(array_equal(y, zeros({1, 64}, float32, s), s).item<bool>());
}

TEST_CASE("test qqmm on the cpu with K = 0 or N = 0") {
  auto s = Device::cpu;
  // K = 0 gives an empty sum, which is 0.
  auto y = qqmm(
      ones({1, 0}, float32, s),
      zeros({64, 0}, uint32, s),
      zeros({64, 0}, uint8, s),
      "mxfp4",
      std::nullopt,
      std::nullopt,
      std::nullopt,
      s);
  CHECK(y.shape() == Shape{1, 64});
  CHECK(array_equal(y, zeros({1, 64}, float32, s), s).item<bool>());

  // N = 0 gives an empty output.
  y = qqmm(
      ones({1, 32}, float32, s),
      zeros({0, 4}, uint32, s),
      zeros({0, 1}, uint8, s),
      "mxfp4",
      std::nullopt,
      std::nullopt,
      std::nullopt,
      s);
  CHECK(y.shape() == Shape{1, 0});
  CHECK(array_equal(y, zeros({1, 0}, float32, s), s).item<bool>());
}

TEST_CASE("test gather_qmm on the cpu with no rows or no N or no K") {
  auto s = Device::cpu;
  for (std::string mode : {"affine", "mxfp4"}) {
    bool affine = mode == "affine";
    int group_size = affine ? 64 : 32;
    // M = 0 or N = 0 gives an empty output. K = 0 gives zeros.
    for (auto mnk :
         {std::array{0, 64, 64}, std::array{1, 0, 64}, std::array{1, 64, 0}}) {
      int M = mnk[0];
      int N = mnk[1];
      int K = mnk[2];
      CAPTURE(mode);
      CAPTURE(M);
      CAPTURE(N);
      CAPTURE(K);
      auto w = zeros({2, N, K * 4 / 32}, uint32, s);
      auto scales = zeros({2, N, K / group_size}, affine ? float32 : uint8, s);
      std::optional<array> biases;
      if (affine) {
        biases = zeros({2, N, K / group_size}, float32, s);
      }
      auto y = gather_qmm(
          ones({2, M, K}, float32, s),
          w,
          scales,
          biases,
          std::nullopt,
          array({1u, 0u}),
          true,
          group_size,
          4,
          mode,
          std::nullopt,
          false,
          s);
      CHECK(y.shape() == Shape{2, M, N});
      CHECK(array_equal(y, zeros({2, M, N}, float32, s), s).item<bool>());
    }
  }
}

TEST_CASE("test quantized matmul with a 2-D x and an empty batch of w") {
  // The output has the shape of x, from one matrix of w. Here w has none.
  auto s = Device::cpu;
  for (std::string mode : {"affine", "mxfp4"}) {
    bool affine = mode == "affine";
    int group_size = affine ? 64 : 32;
    CAPTURE(mode);
    auto w = zeros({0, 64, 8}, uint32, s);
    auto scales = zeros({0, 64, 64 / group_size}, affine ? float32 : uint8, s);
    std::optional<array> biases;
    if (affine) {
      biases = zeros({0, 64, 1}, float32, s);
    }
    auto x = ones({2, 64}, float32, s);
    CHECK_THROWS_AS(
        sum(quantized_matmul(
                x,
                w,
                scales,
                biases,
                true,
                group_size,
                4,
                mode,
                std::nullopt,
                s),
            s)
            .item<float>(),
        std::invalid_argument);
  }
}

TEST_CASE("test qqmm on the cpu applies the nvfp4 global scales") {
  auto s = Device::cpu;
  // Values on the e2m1 grid. Any 16 consecutive i give all 15 indices, so
  // each group holds 6 and -6, and all the steps below are exact.
  auto grid = array(
      {0.0f,
       0.5f,
       1.0f,
       1.5f,
       2.0f,
       3.0f,
       4.0f,
       6.0f,
       -0.5f,
       -1.0f,
       -1.5f,
       -2.0f,
       -3.0f,
       -4.0f,
       -6.0f});
  auto values = [&](int size, int offset) {
    auto i =
        add(multiply(arange(size, int32, s), array(7), s), array(offset), s);
    return take(grid, remainder(i, array(15), s), s);
  };
  auto v_x = reshape(values(32, 1), {1, 32}, s);
  auto w = reshape(values(4 * 32, 4), {4, 32}, s);

  struct Case {
    std::string name;
    array x;
    std::optional<float> g_x;
    std::optional<float> g_w;
  };
  // A: g_w = 336 makes the w block scales 8. B: x = v * 2^-12 has block
  // scales that round to 0 without g_x. C: no global scales. D: float16 x;
  // g_w = 10.5 makes the w block scales 256, too large for a float16 sum.
  auto x_d = astype(slice(w, {0, 0}, {1, 32}, s), float16, s);
  for (const auto& c :
       {Case{"A", v_x, 2688.0f, 336.0f},
        Case{"B", multiply(v_x, array(0x1p-12f), s), 0.65625f, 2688.0f},
        Case{"C", v_x, std::nullopt, std::nullopt},
        Case{"D", x_d, 2688.0f, 10.5f}}) {
    CAPTURE(c.name);
    const auto& x = c.x;
    std::optional<array> g_x;
    std::optional<array> g_w;
    if (c.g_x) {
      g_x = array(*c.g_x);
      g_w = array(*c.g_w);
    }
    auto w_q = quantize(w, 16, 4, "nvfp4", g_w, s);
    auto x_q = quantize(x, 16, 4, "nvfp4", g_x, s);
    // The reference uses the op-level dequantize, not the qqmm kernels.
    auto w_hat = dequantize(
        w_q[0], w_q[1], std::nullopt, 16, 4, "nvfp4", g_w, float32, s);
    auto x_hat = dequantize(
        x_q[0], x_q[1], std::nullopt, 16, 4, "nvfp4", g_x, float32, s);
    CHECK(array_equal(w_hat, w, false, s).item<bool>());
    CHECK(array_equal(x_hat, x, false, s).item<bool>());
    auto expected = matmul(x_hat, transpose(w_hat, s), s);
    auto y = qqmm(x, w_q[0], w_q[1], "nvfp4", std::nullopt, g_x, g_w, s);
    CHECK(array_equal(y, expected, false, s).item<bool>());
  }
}
