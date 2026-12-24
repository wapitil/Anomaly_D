#pragma once
#include <dnn/hb_dnn.h>
#include <chrono>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace edge {
using Clock = std::chrono::steady_clock;
inline double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
inline void check(int status, const char* stage) {
    if (status) throw std::runtime_error(std::string(stage) + ": " + std::to_string(status));
}
inline void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
struct Resources {
    hbPackedDNNHandle_t pack{};
    hbDNNTensor input{};
    std::vector<hbDNNTensor> outputs;
    Resources() = default;
    Resources(const Resources&) = delete;
    Resources& operator=(const Resources&) = delete;
    ~Resources() {
        for (auto& t : outputs) if (t.sysMem[0].virAddr) hbSysFreeMem(&t.sysMem[0]);
        for (auto& m : input.sysMem) if (m.virAddr) hbSysFreeMem(&m);
        if (pack) hbDNNRelease(pack);
    }
};
struct Task {
    hbDNNTaskHandle_t handle{};
    ~Task() { if (handle) hbDNNReleaseTask(handle); }
};
struct Timing { double input_ms, runtime_ms, invalidate_ms; };

// 一个会话复用一组缓存；输出视图仅在 consume 回调内有效。
class Session {
    Resources buffers;
    hbDNNHandle_t model{};
    std::mutex busy;
    bool separate{};
    int w{}, h{};
    std::vector<std::string> names;
public:
    explicit Session(const std::string& path) {
        const char* file = path.c_str();
        check(hbDNNInitializeFromFiles(&buffers.pack, &file, 1), "load");
        const char** models = nullptr;
        int32_t count = 0;
        check(hbDNNGetModelNameList(&models, &count, buffers.pack), "models");
        require(count == 1, "expected one model per BIN");
        check(hbDNNGetModelHandle(&model, buffers.pack, models[0]), "model");
        check(hbDNNGetInputCount(&count, model), "inputs");
        require(count == 1, "expected one NV12 input");
        auto& in = buffers.input;
        auto& p = in.properties;
        check(hbDNNGetInputTensorProperties(&p, model, 0), "input properties");
        separate = p.tensorType == HB_DNN_IMG_TYPE_NV12_SEPARATE;
        require(separate || p.tensorType == HB_DNN_IMG_TYPE_NV12, "expected NV12 input");
        const bool nchw = p.tensorLayout == HB_DNN_LAYOUT_NCHW;
        const auto* d = p.validShape.dimensionSize;
        require((nchw || p.tensorLayout == HB_DNN_LAYOUT_NHWC) && p.validShape.numDimensions == 4 && d[0] == 1, "unsupported input layout");
        h = d[nchw ? 2 : 1]; w = d[nchw ? 3 : 2];
        require(w > 0 && h > 0 && w <= 16384 && h <= 16384 && !(w % 16) && !(h % 2), "NV12 requires aligned width and even height");
        require(p.alignedShape.numDimensions == 4, "unsupported aligned input rank");
        const auto* a = p.alignedShape.dimensionSize;
        require(a[nchw ? 3 : 2] == w && a[nchw ? 2 : 1] == h, "padded NV12 input not supported");
        require(separate || p.alignedByteSize <= w*h*3/2, "unsupported input allocation size");
        check(hbSysAllocCachedMem(&in.sysMem[0], separate ? w*h : w*h*3/2), "input Y");
        if (separate) check(hbSysAllocCachedMem(&in.sysMem[1], w*h/2), "input UV");
        check(hbDNNGetOutputCount(&count, model), "outputs");
        require(count > 0, "no outputs");
        buffers.outputs.resize(count);
        for (int i = 0; i < count; ++i) {
            auto& out = buffers.outputs[i];
            const char* key = nullptr;
            check(hbDNNGetOutputName(&key, model, i), "output name");
            names.emplace_back(key ? key : "");
            check(hbDNNGetOutputTensorProperties(&out.properties, model, i), "output properties");
            require(out.properties.alignedByteSize > 0, "dynamic output unsupported");
            check(hbSysAllocCachedMem(&out.sysMem[0], out.properties.alignedByteSize), "output allocation");
        }
    }
    int width() const { return w; }
    int height() const { return h; }
    const auto& output_names() const { return names; }
    template<class Consumer>
    Timing run(const uint8_t* src, size_t size, Consumer consume) {
        std::unique_lock<std::mutex> guard(busy, std::try_to_lock);
        require(guard.owns_lock(), "session busy");
        require(size == size_t(w)*h*3/2, "NV12 byte count mismatch");
        auto t = Clock::now();
        auto& in = buffers.input;
        for (int i = 0; i < (separate ? 2 : 1); ++i) {
            auto& mem = in.sysMem[i];
            std::memcpy(mem.virAddr, src + i*w*h, separate ? (i ? w*h/2 : w*h) : size);
            check(hbSysFlushMem(&mem, HB_SYS_MEM_CACHE_CLEAN), "input cache");
        }
        Timing times{};
        times.input_ms = ms(t);
        t = Clock::now();
        hbDNNInferCtrlParam ctrl{};
        HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&ctrl);
        auto* out = buffers.outputs.data();
        Task task;
        check(hbDNNInfer(&task.handle, &out, &in, model, &ctrl), "infer");
        check(hbDNNWaitTaskDone(task.handle, 0), "wait");
        times.runtime_ms = ms(t);
        t = Clock::now();
        for (auto& tensor : buffers.outputs)
            check(hbSysFlushMem(&tensor.sysMem[0], HB_SYS_MEM_CACHE_INVALIDATE), "output cache");
        times.invalidate_ms = ms(t);
        consume(static_cast<const std::vector<hbDNNTensor>&>(buffers.outputs));
        return times;
    }
};
} // namespace edge
