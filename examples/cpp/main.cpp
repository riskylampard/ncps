#include <torch/script.h>
#include <torch/torch.h>
#include <iostream>
#include <string>
#include <vector>

int main() {
    // ===================== 1. 加载 TorchScript 模型 =====================
    std::string model_path = "./model_jit.pt";
    torch::jit::Module module;

    try {
        // 加载模型（CPU运行）
        module = torch::jit::load(model_path);
    } catch (const c10::Error& e) {
        std::cerr << "模型加载失败: " << e.what() << std::endl;
        return -1;
    }

    // ===================== 2. 构造输入张量 =====================
    // 张量格式: [batch_size, seq_len, input_feature]
    // 对应 Python: (1, 10, 2)  batch=1, 时序长度=10, 输入2维
    int batch = 1;
    int seq_len = 10;
    int feat_dim = 2;

    // 构造随机输入（替换为你的真实业务数据）
    torch::Tensor input = torch::randn({batch, seq_len, feat_dim});

    // 封装为模型输入列表
    std::vector<torch::jit::IValue> inputs;
    inputs.push_back(input);

    // ===================== 3. 前向推理 =====================
    torch::NoGradGuard no_grad; // 禁用梯度（推理必备，提速）
    torch::Tensor output = module.forward(inputs).toTensor();

    // ===================== 4. 解析输出 =====================
    std::cout << "===== 推理结果 =====" << std::endl;
    std::cout << "输入 shape: " << input.sizes() << std::endl;
    std::cout << "输出 shape: " << output.sizes() << std::endl;

    // 打印每一个时间步的输出（1维结果）
    auto output_data = output.to(torch::kCPU).data_ptr<float>();
    int out_feat = 1;
    for (int t = 0; t < seq_len; ++t) {
        float val = output_data[t * out_feat];
        std::cout << "时间步 " << t << " 输出值: " << val << std::endl;
    }

    return 0;
}