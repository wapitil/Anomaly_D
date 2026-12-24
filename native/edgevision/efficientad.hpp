#pragma once
#include "x5_session.hpp"
#include <arm_neon.h>
#include <algorithm>

namespace edge {
// FP32 输出按 SDK 字节步长读取，不把对齐填充纳入均值。
struct Feature {
    const float* data;
    int c, y, x;
    Feature(const hbDNNTensor& tensor, int channels) {
        const auto& p = tensor.properties;
        require(p.tensorType == HB_DNN_TENSOR_TYPE_F32 && p.quantiType == NONE, "expected unquantized FP32 feature");
        const auto* d = p.validShape.dimensionSize;
        require(p.validShape.numDimensions == 4 && p.alignedShape.numDimensions == 4 && d[0] == 1,
                "expected batch-one 4D feature");
        require(tensor.sysMem[0].virAddr != nullptr && p.alignedByteSize > 0,
                "missing feature allocation");
        const bool first = d[1] == channels && d[2] == 82 && d[3] == 152;
        require(first || (d[1] == 82 && d[2] == 152 && d[3] == channels), "unexpected EfficientAD output shape/order");
        int64_t stride[4]{};
        int64_t span = sizeof(float);
        for (int i = 3; i >= 1; --i) {
            int aligned = p.alignedShape.dimensionSize[i];
            require(aligned >= d[i], "invalid aligned shape");
            stride[i] = p.stride[i] > 0 ? p.stride[i] : span;
            require(stride[i] >= span && stride[i] % 4 == 0 && stride[i] <= p.alignedByteSize, "invalid byte strides");
            span = stride[i] * aligned;
        }
        require(span <= p.alignedByteSize, "feature exceeds allocation");
        c = stride[first ? 1 : 3]/4; y = stride[first ? 2 : 1]/4; x = stride[first ? 3 : 2]/4;
        data = static_cast<const float*>(static_cast<const void*>(tensor.sysMem[0].virAddr));
    }
    const float* row(int channel, int r) const { return data + channel*c + r*y; }
};
inline void distance(const Feature& a, const Feature& b, int offset, float* dst) {
    std::fill_n(dst, 82*152, 0.f);
    for (int r = 0; r < 82; ++r) {
        auto* line = dst + r*152;
        if (a.x == 1 && b.x == 1) {
            for (int k = 0; k < 384; ++k) {
                auto* u = a.row(k,r); auto* v = b.row(k+offset,r);
                for (int j = 0; j < 152; ++j) {
                    const float diff = u[j] - v[j];
                    line[j] += diff*diff;
                }
            }
        } else {
            for (int j = 0; j < 152; ++j) {
                auto* u = a.row(0,r) + j*a.x; auto* v = b.row(offset,r) + j*b.x;
                float sum = 0;
                for (int k = 0; k < 384; ++k) {
                    const float diff = u[k*a.c] - v[k*b.c];
                    sum += diff*diff;
                }
                line[j] = sum;
            }
        }
        for (int j = 0; j < 152; ++j) line[j] /= 384.f;
    }
}
// NCHW 顺序读取通道平面；NHWC 按像素并行累加 4 组通道。
inline void distance_neon(const Feature& a, const Feature& b, int offset, float* dst) {
    constexpr int H = 82, W = 152, C = 384;
    static_assert(W % 4 == 0 && C % 16 == 0);
    if (a.x == 1 && b.x == 1) {
        // 8 行输出约 4.75 KiB，分块累加减少跨平面跳转。
        std::fill_n(dst, H*W, 0.f);
        for (int start = 0; start < H; start += 8) {
            const int end = std::min(start+8,H);
            for (int k = 0; k < C; ++k) {
                for (int r = start; r < end; ++r) {
                    auto u = a.row(k,r); auto v = b.row(k+offset,r);
                    auto line = dst+r*W;
                    for (int j = 0; j < W; j += 4) {
                        auto d = vsubq_f32(vld1q_f32(u+j), vld1q_f32(v+j));
                        vst1q_f32(line+j, vaddq_f32(vld1q_f32(line+j), vmulq_f32(d,d)));
                    }
                }
            }
        }
        for (int i = 0; i < H*W; ++i) dst[i] /= C;
    } else if (a.c == 1 && b.c == 1) {
        for (int r = 0; r < H; ++r) for (int j = 0; j < W; ++j) {
            auto u = a.row(0,r)+j*a.x; auto v = b.row(offset,r)+j*b.x;
            float32x4_t sums[4]{};
            for (int k = 0; k < C; k += 16) {
                for (int q = 0; q < 4; ++q) {
                    auto d = vsubq_f32(vld1q_f32(u+k+4*q), vld1q_f32(v+k+4*q));
                    sums[q] = vaddq_f32(sums[q], vmulq_f32(d,d));
                }
            }
            dst[r*W+j] = vaddvq_f32(vaddq_f32(vaddq_f32(sums[0],sums[1]),vaddq_f32(sums[2],sums[3]))) / C;
        }
    } else {
        distance(a,b,offset,dst);
    }
}
using Kernel = decltype(&distance);
inline void efficientad(const std::vector<hbDNNTensor>& tensors, const std::vector<std::string>& names, float* dst, Kernel kernel = distance) {
    require(tensors.size() == 3 && names.size() == tensors.size(), "expected teacher, student, autoencoder");
    auto index = [&](const char* name, size_t fallback) -> size_t {
        auto it = std::find(names.begin(), names.end(), name);
        return it == names.end() ? fallback : size_t(it-names.begin());
    };
    const auto t = index("teacher",0), s = index("student",1), a = index("autoencoder",2);
    require(t != s && t != a && s != a, "ambiguous feature order");
    Feature teacher(tensors[t],384), student(tensors[s],768), ae(tensors[a],384);
    kernel(teacher, student, 0, dst);
    kernel(ae, student, 384, dst + 82*152);
}
} // namespace edge
