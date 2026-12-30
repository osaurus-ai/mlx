// Copyright © 2023-2026 Apple Inc.

#include "mlx/primitives.h"
#include "mlx/distributed/primitives.h"
#include "mlx/fast_primitives.h"

#define NO_GPU_MULTI(func)                                             \
  void func::eval_gpu(                                                 \
      const std::vector<array>& inputs, std::vector<array>& outputs) { \
    throw std::runtime_error(#func " has no GPU implementation.");     \
  }

#define NO_GPU_USE_FALLBACK(func)     \
  bool func::use_fallback(Stream s) { \
    return true;                      \
  }                                   \
  NO_GPU_MULTI(func)

#define NO_GPU(func)                                                  \
  void func::eval_gpu(const std::vector<array>& inputs, array& out) { \
    throw std::runtime_error(#func " has no GPU implementation.");    \
  }

namespace mlx::core {

bool fast::ScaledDotProductAttention::use_fallback(
    const array& q,
    const array& k,
    const array& v,
    bool has_mask,
    bool has_arr_mask,
    bool do_causal,
    bool has_sinks,
    int window_size,
    bool is_training,
    bool output_logsumexp,
    bool force_fused,
    Stream s) {
#if defined(MLX_USE_HIGHWAY_KERNELS)
  // Use native CPU kernel for inference (handles causal, array mask, sinks).
  // It takes float32, float16 and bfloat16, one head dim up to 256, and keys
  // and values of the same length.
  const bool native_type =
      q.dtype() == float32 || q.dtype() == float16 || q.dtype() == bfloat16;
  if (s.device == Device::cpu && !output_logsumexp && native_type &&
      q.shape(-1) == v.shape(-1) && q.shape(-1) <= 256 &&
      k.shape(-2) == v.shape(-2)) {
    return false;
  }
#endif // MLX_USE_HIGHWAY_KERNELS
  if (force_fused) {
    throw std::invalid_argument(
        "[scaled_dot_product_attention] force_fused=True but no fused "
        "kernel is available in CPU backend.");
  }
  return true;
}

bool fast::ScaledDotProductAttentionVJP::use_fallback(
    const array& q,
    bool has_sinks,
    Stream s) {
  return true;
}

bool fast::ScaledDotProductAttention::supports_bool_mask() {
  return false;
}

bool fast::GatedDeltaUpdate::use_fallback(
    int Hk,
    int Dk,
    int Hv,
    int Dv,
    bool has_mask,
    Stream s) {
  return true;
}

bool fast::GatedDeltaUpdateVJP::use_fallback(
    int Hk,
    int Dk,
    int Hv,
    int Dv,
    Stream s) {
  return true;
}

NO_GPU(Abs)
NO_GPU(Add)
NO_GPU(AddMM)
NO_GPU(Arange)
NO_GPU(ArcCos)
NO_GPU(ArcCosh)
NO_GPU(ArcSin)
NO_GPU(ArcSinh)
NO_GPU(ArcTan)
NO_GPU(ArcTan2)
NO_GPU(ArcTanh)
NO_GPU(ArgPartition)
NO_GPU(ArgReduce)
NO_GPU(ArgSort)
NO_GPU(AsType)
NO_GPU(AsStrided)
NO_GPU(BitwiseBinary)
NO_GPU(BitwiseInvert)
NO_GPU(BlockMaskedMM)
NO_GPU(Broadcast)
NO_GPU(BroadcastAxes)
NO_GPU(Ceil)
NO_GPU_MULTI(Compiled)
NO_GPU(Concatenate)
NO_GPU(Conjugate)
NO_GPU(Contiguous)
NO_GPU(Convolution)
NO_GPU(Copy)
NO_GPU(Cos)
NO_GPU(Cosh)
NO_GPU_MULTI(CustomTransforms)
NO_GPU_MULTI(Depends)
NO_GPU(Divide)
NO_GPU_MULTI(DivMod)
NO_GPU(DynamicSlice)
NO_GPU(DynamicSliceUpdate)
NO_GPU(NumberOfElements)
NO_GPU(Remainder)
NO_GPU(Equal)
NO_GPU(Erf)
NO_GPU(ErfInv)
NO_GPU(Exp)
NO_GPU(ExpandDims)
NO_GPU(Expm1)
NO_GPU(FFT)
NO_GPU(Flatten)
NO_GPU(Floor)
NO_GPU(FloorDivide)
NO_GPU(Full)
NO_GPU(Gather)
NO_GPU(GatherAxis)
NO_GPU(GatherMM)
NO_GPU(GatherQMM)
NO_GPU(GatherQQMM)
NO_GPU(Greater)
NO_GPU(GreaterEqual)
NO_GPU(GroupedMM)
NO_GPU(Hadamard)
NO_GPU(Hypot)
NO_GPU(Imag)
NO_GPU(Less)
NO_GPU(LessEqual)
NO_GPU(Load)
NO_GPU(Log)
NO_GPU(Log1p)
NO_GPU(LogicalNot)
NO_GPU(LogicalAnd)
NO_GPU(LogicalOr)
NO_GPU(LogAddExp)
NO_GPU(LogSumExp)
NO_GPU_MULTI(LUF)
NO_GPU(Matmul)
NO_GPU(Maximum)
NO_GPU(Minimum)
NO_GPU(Multiply)
NO_GPU(Negative)
NO_GPU(NotEqual)
NO_GPU(Pad)
NO_GPU(Partition)
NO_GPU(Power)
NO_GPU_MULTI(QRF)
NO_GPU(QuantizedMatmul)
NO_GPU(QQMatmul)
NO_GPU(RandomBits)
NO_GPU(Real)
NO_GPU(Reduce)
NO_GPU(Reshape)
NO_GPU(Round)
NO_GPU(Scan)
NO_GPU(Scatter)
NO_GPU(ScatterAxis)
NO_GPU(SearchSorted)
NO_GPU(Select)
NO_GPU(SegmentedMM)
NO_GPU(Sigmoid)
NO_GPU(Sign)
NO_GPU(SignBit)
NO_GPU(Sin)
NO_GPU(Sinh)
NO_GPU(Slice)
NO_GPU(SliceUpdate)
NO_GPU(Softmax)
NO_GPU(Sort)
NO_GPU_MULTI(Split)
NO_GPU(Square)
NO_GPU(Squeeze)
NO_GPU(Sqrt)
NO_GPU(StopGradient)
NO_GPU(Subtract)
NO_GPU_MULTI(SVD)
NO_GPU(Tan)
NO_GPU(Tanh)
NO_GPU(Transpose)
NO_GPU(Unflatten)
NO_GPU(Inverse)
NO_GPU(Cholesky)
NO_GPU_MULTI(Eigh)
NO_GPU_MULTI(Eig)
NO_GPU(View)
NO_GPU(MaskedScatter)

namespace fast {
NO_GPU_USE_FALLBACK(CrossEntropy)
NO_GPU_MULTI(CrossEntropyVJP)
#if !defined(MLX_USE_HIGHWAY_KERNELS)
NO_GPU_USE_FALLBACK(LayerNorm)
#else
// LayerNorm and RMSNorm have native CPU implementations (norms.cpp)
// so don't use fallback on CPU
bool LayerNorm::use_fallback(Stream s) {
  return false; // Use native eval_cpu
}
NO_GPU_MULTI(LayerNorm)
#endif // MLX_USE_HIGHWAY_KERNELS
NO_GPU_MULTI(LayerNormVJP)
#if !defined(MLX_USE_HIGHWAY_KERNELS)
NO_GPU_USE_FALLBACK(RMSNorm)
#else
bool RMSNorm::use_fallback(Stream s) {
  return false; // Use native eval_cpu
}
NO_GPU_MULTI(RMSNorm)
#endif // MLX_USE_HIGHWAY_KERNELS
NO_GPU_MULTI(RMSNormVJP)
#if !defined(MLX_USE_HIGHWAY_KERNELS)
NO_GPU_USE_FALLBACK(RoPE)
#else
// RoPE has native CPU implementation (rope.cpp)
bool RoPE::use_fallback(Stream s) {
  return false; // Use native eval_cpu
}
NO_GPU_MULTI(RoPE)
#endif // MLX_USE_HIGHWAY_KERNELS
NO_GPU_MULTI(ScaledDotProductAttention)
NO_GPU_MULTI(ScaledDotProductAttentionVJP)
NO_GPU_MULTI(GatedDeltaUpdate)
NO_GPU_MULTI(GatedDeltaUpdateVJP)
NO_GPU_MULTI(ConvertFP8)
NO_GPU_MULTI(Quantize)
NO_GPU_MULTI(CustomKernel)
} // namespace fast

namespace distributed {
NO_GPU_MULTI(AllReduce)
NO_GPU_MULTI(AllGather)
NO_GPU_MULTI(Send)
NO_GPU_MULTI(Recv)
NO_GPU_MULTI(ReduceScatter)
} // namespace distributed

} // namespace mlx::core
