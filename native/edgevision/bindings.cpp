#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "efficientad.hpp"

namespace py = pybind11;
using namespace edge;
using Input = py::array_t<uint8_t, py::array::c_style>;

// 持有 GIL 时校验并复制输入，释放后仅访问会话缓存和独立快照。
static std::vector<uint8_t> input_snapshot(Session& session, const Input& nv12) {
    require(nv12.ndim() == 1, "expected one-dimensional packed NV12 uint8 array");
    require(nv12.size() == py::ssize_t(session.width()) * session.height() * 3 / 2,
            "NV12 byte count mismatch");
    return {nv12.data(), nv12.data() + nv12.size()};
}

static py::tuple maps(Session& session, const Input& nv12, bool neon) {
    const auto input = input_snapshot(session, nv12);
    const auto* src = input.data();
    const auto size = input.size();
    py::array_t<float> result({2, 82, 152});
    auto* dst = result.mutable_data();
    Timing timing{};
    double post = 0;
    {
        py::gil_scoped_release release;
        timing = session.run(src, size, [&](const auto& outputs) {
            auto start = Clock::now();
            efficientad(outputs, session.output_names(), dst, neon ? distance_neon : distance);
            post = ms(start);
        });
    }
    py::dict stats;
    stats["input_ms"] = timing.input_ms;
    stats["runtime_ms"] = timing.runtime_ms;
    stats["invalidate_ms"] = timing.invalidate_ms;
    stats["distance_ms"] = post;
    return py::make_tuple(result, stats);
}

// 诊断接口复制独立快照，避免下次推理覆盖 Python 持有的结果。
static py::list raw(Session& session, const Input& nv12) {
    const auto input = input_snapshot(session, nv12);
    py::list result;
    session.run(input.data(), input.size(), [&](const auto& outputs) {
        for (size_t i = 0; i < outputs.size(); ++i) {
            const auto& t = outputs[i];
            const auto& p = t.properties;
            const auto n = p.validShape.numDimensions;
            require(n > 0 && n <= HB_DNN_TENSOR_MAX_DIMENSIONS, "invalid rank");
            py::dict item;
            item["name"] = session.output_names()[i];
            item["type"] = p.tensorType;
            item["layout"] = p.tensorLayout;
            item["shape"] = std::vector<int>(p.validShape.dimensionSize, p.validShape.dimensionSize+n);
            item["aligned"] = std::vector<int>(p.alignedShape.dimensionSize, p.alignedShape.dimensionSize+n);
            item["strides"] = std::vector<int>(p.stride, p.stride+n);
            item["bytes"] = py::bytes(reinterpret_cast<const char*>(t.sysMem[0].virAddr), p.alignedByteSize);
            result.append(item);
        }
    });
    return result;
}

// 同一批 BPU 输出交替先后顺序，配对测量仅覆盖双距离图计算。
static py::tuple paired(Session& session, const Input& nv12, bool neon_first) {
    const auto snapshot = input_snapshot(session, nv12);
    py::array_t<float> ref({2,82,152}), opt({2,82,152});
    auto* a = ref.mutable_data(); auto* b = opt.mutable_data();
    const auto* input = snapshot.data(); const auto size = snapshot.size();
    double base_ms = 0, neon_ms = 0;
    {
        py::gil_scoped_release release;
        session.run(input,size,[&](const auto& outputs) {
            for (bool fast : {neon_first, !neon_first}) {
                auto start = Clock::now();
                efficientad(outputs,session.output_names(),fast ? b : a,fast ? distance_neon : distance);
                (fast ? neon_ms : base_ms) = ms(start);
            }
        });
    }
    return py::make_tuple(ref,opt,base_ms,neon_ms);
}

PYBIND11_MODULE(edgevision, m) {
    py::class_<Session>(m, "Session")
        .def(py::init<const std::string&>())
        .def_property_readonly("width", &Session::width)
        .def_property_readonly("height", &Session::height)
        .def_property_readonly("output_names", &Session::output_names)
        .def("raw", &raw, py::arg("nv12").noconvert())
        .def("paired", &paired, py::arg("nv12").noconvert(), py::arg("neon_first"))
        .def("efficientad", &maps, py::arg("nv12").noconvert(), py::arg("neon") = false);
}
