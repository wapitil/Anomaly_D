#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "dnn/hb_dnn.h"
#include "dnn/hb_sys.h"


void check_result(int result, const std::string &message) {
    if (result != 0) {
        throw std::runtime_error(message + ", error code=" + std::to_string(result));
    }
}


size_t float_tensor_bytes(const hbDNNTensorProperties &properties) {
    if (properties.tensorType != HB_DNN_TENSOR_TYPE_F32) {
        throw std::runtime_error("tensor 不是 float32");
    }

    size_t element_count = 1;
    for (int i = 0; i < properties.validShape.numDimensions; ++i) {
        element_count *= properties.validShape.dimensionSize[i];
    }
    return element_count * sizeof(float);
}


void read_tensor_file(const std::string &path, hbSysMem &memory, size_t bytes) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("无法读取输入 tensor: " + path);
    }
    if (static_cast<size_t>(input.tellg()) != bytes) {
        throw std::runtime_error("输入 tensor 字节数不对: " + path);
    }

    input.seekg(0);
    std::memset(memory.virAddr, 0, memory.memSize);
    input.read(static_cast<char *>(memory.virAddr), bytes);
    if (!input) {
        throw std::runtime_error("输入 tensor 读取不完整: " + path);
    }
}


void write_tensor_file(
    const std::filesystem::path &path,
    const hbSysMem &memory,
    size_t bytes
) {
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("无法写入输出 tensor: " + path.string());
    }
    output.write(static_cast<const char *>(memory.virAddr), bytes);
    if (!output) {
        throw std::runtime_error("输出 tensor 写入不完整: " + path.string());
    }
}


int main(int argc, char **argv) {
    if (argc != 2) {
        std::cerr << "用法: hb_feature_extractor MODEL.bin\n";
        return 2;
    }

    const std::string model_path = argv[1];

    try {
        hbPackedDNNHandle_t packed_handle = nullptr;
        const char *model_file = model_path.c_str();
        check_result(
            hbDNNInitializeFromFiles(&packed_handle, &model_file, 1),
            "模型加载失败"
        );

        const char **model_names = nullptr;
        int32_t model_count = 0;
        check_result(
            hbDNNGetModelNameList(&model_names, &model_count, packed_handle),
            "模型名称读取失败"
        );
        if (model_count != 1) {
            throw std::runtime_error("BIN 中的模型数量不是 1");
        }

        hbDNNHandle_t model_handle = nullptr;
        check_result(
            hbDNNGetModelHandle(&model_handle, packed_handle, model_names[0]),
            "模型 handle 获取失败"
        );

        int32_t input_count = 0;
        int32_t output_count = 0;
        check_result(hbDNNGetInputCount(&input_count, model_handle), "输入数量读取失败");
        check_result(hbDNNGetOutputCount(&output_count, model_handle), "输出数量读取失败");
        if (input_count != 1 || output_count != 2) {
            throw std::runtime_error("模型必须是 1 个输入、2 个输出");
        }

        hbDNNTensor input_tensor{};
        check_result(
            hbDNNGetInputTensorProperties(&input_tensor.properties, model_handle, 0),
            "输入属性读取失败"
        );
        const size_t input_bytes = float_tensor_bytes(input_tensor.properties);
        check_result(
            hbSysAllocCachedMem(
                &input_tensor.sysMem[0],
                input_tensor.properties.alignedByteSize
            ),
            "输入内存分配失败"
        );

        std::vector<hbDNNTensor> output_tensors(output_count);
        std::vector<size_t> output_bytes(output_count);
        for (int i = 0; i < output_count; ++i) {
            check_result(
                hbDNNGetOutputTensorProperties(
                    &output_tensors[i].properties,
                    model_handle,
                    i
                ),
                "输出属性读取失败"
            );
            output_bytes[i] = float_tensor_bytes(output_tensors[i].properties);
            check_result(
                hbSysAllocCachedMem(
                    &output_tensors[i].sysMem[0],
                    output_tensors[i].properties.alignedByteSize
                ),
                "输出内存分配失败"
            );
        }

        auto process_request = [&](const std::string &line) {
            const size_t separator = line.find('\t');
            if (separator == std::string::npos) {
                throw std::runtime_error("推理请求缺少 tab: " + line);
            }

            const std::string input_path = line.substr(0, separator);
            const std::filesystem::path output_target = line.substr(separator + 1);
            read_tensor_file(input_path, input_tensor.sysMem[0], input_bytes);
            check_result(
                hbSysFlushMem(&input_tensor.sysMem[0], HB_SYS_MEM_CACHE_CLEAN),
                "输入 cache flush 失败"
            );

            hbDNNTaskHandle_t task_handle = nullptr;
            hbDNNInferCtrlParam infer_parameters;
            HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&infer_parameters);
            hbDNNTensor *output_pointer = output_tensors.data();

            check_result(
                hbDNNInfer(
                    &task_handle,
                    &output_pointer,
                    &input_tensor,
                    model_handle,
                    &infer_parameters
                ),
                "BPU infer 失败"
            );
            check_result(hbDNNWaitTaskDone(task_handle, 0), "等待 BPU 任务失败");

            for (int i = 0; i < output_count; ++i) {
                check_result(
                    hbSysFlushMem(
                        &output_tensors[i].sysMem[0],
                        HB_SYS_MEM_CACHE_INVALIDATE
                    ),
                    "输出 cache invalidate 失败"
                );
                const std::string suffix = i == 0 ? ".layer2.bin" : ".layer3.bin";
                write_tensor_file(
                    std::filesystem::path(output_target.string() + suffix),
                    output_tensors[i].sysMem[0],
                    output_bytes[i]
                );
            }

            check_result(hbDNNReleaseTask(task_handle), "BPU task 释放失败");
        };

        std::cout << "PATCHCORE_READY" << std::endl;
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line == "QUIT") {
                break;
            }
            if (line.empty()) {
                continue;
            }

            process_request(line);
            std::cout << "PATCHCORE_OK" << std::endl;
        }

        for (hbDNNTensor &tensor : output_tensors) {
            hbSysFreeMem(&tensor.sysMem[0]);
        }
        hbSysFreeMem(&input_tensor.sysMem[0]);
        hbDNNRelease(packed_handle);

        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
