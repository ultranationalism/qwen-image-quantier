import torch
import torch.nn as nn

class DynamicUnflattenModel(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x):
        # 动态 unflatten：将第二维度拆分为 [2, -1]，-1 表示自动推导
        x_unflattened = x.unflatten(-1, (3, -1))  # 输入形状 [N, D]，输出 [N, 2, D//2]
        return x_unflattened

# 创建模型和动态输入（batch_size=1，第二维度为 6）
model = DynamicUnflattenModel()
dummy_input = torch.randn(1, 6)  # 初始输入形状 [1, 6]

# 导出 ONNX（启用动态轴）
onnx_path = "dynamic_unflatten_model.onnx"
torch.onnx.export(
    model,
    dummy_input,
    onnx_path,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch_size", 1: "dim"},  # 支持动态 batch_size 和动态第二维度
        "output": {0: "batch_size", 1: "dim1", 2: "dim2"},
    },
    opset_version=13,  # 使用较高的 opset 确保兼容性
    verbose=True
)

print(f"Model exported to {onnx_path}")