import torch
import torch.nn as nn

class ConcatSplitModule(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x1, x2):
        # 拼接两个tensor
        concatenated = torch.cat([x1, x2], dim=1)
        
        # 获取拼接后的大小
        concat_size = concatenated.size()
        print(f"Concatenated tensor size: {concat_size}")
        
        # 在通道维度上分离（假设拼接的是通道维度）
        # 获取原始通道大小
        c1 = x1.size(1)
        c2 = x2.size(1)
        
        # 分离回原始两个tensor
        x1_restored = concatenated[:, :c1, :, :]
        x2_restored = concatenated[:, c1:c1+c2, :, :]
        
        return concatenated, x1_restored, x2_restored

# 创建模型实例
model = ConcatSplitModule()
model.eval()

# 创建测试输入（动态形状）
# 使用不同批次大小和维度进行测试
batch_sizes = [1, 2, 4]
for bs in batch_sizes:
    print(f"\n--- Testing with batch size {bs} ---")
    
    # 创建随机输入tensor
    x1 = torch.randn(bs, 3, 224, 224)  # 3通道
    x2 = torch.randn(bs, 5, 224, 224)  # 5通道
    
    # 前向传播测试
    with torch.no_grad():
        concat_out, x1_out, x2_out = model(x1, x2)
        
    print(f"Original x1 size: {x1.size()}")
    print(f"Original x2 size: {x2.size()}")
    print(f"Concatenated output size: {concat_out.size()}")
    print(f"Restored x1 size: {x1_out.size()}")
    print(f"Restored x2 size: {x2_out.size()}")
    
    # 验证恢复是否正确
    print(f"x1 restoration error: {torch.abs(x1 - x1_out).max().item()}")
    print(f"x2 restoration error: {torch.abs(x2 - x2_out).max().item()}")

# 导出为ONNX格式，支持动态形状
print("\n--- Exporting to ONNX ---")

# 定义动态轴
dynamic_axes = {
    'x1': {0: 'batch_size', 2: 'height', 3: 'width'},  # 批次、高度、宽度动态
    'x2': {0: 'batch_size', 2: 'height', 3: 'width'},
    'concatenated': {0: 'batch_size', 2: 'height', 3: 'width'},
    'x1_restored': {0: 'batch_size', 2: 'height', 3: 'width'},
    'x2_restored': {0: 'batch_size', 2: 'height', 3: 'width'}
}

# 创建示例输入
dummy_input1 = torch.randn(1, 3, 224, 224)
dummy_input2 = torch.randn(1, 5, 224, 224)

# 导出模型
torch.onnx.export(
    model,
    (dummy_input1, dummy_input2),
    "concat_split_model.onnx",
    export_params=True,
    opset_version=11,
    do_constant_folding=True,
    input_names=['x1', 'x2'],
    output_names=['concatenated', 'x1_restored', 'x2_restored'],
    dynamic_axes=dynamic_axes,
    verbose=False
)

print("Model exported successfully to concat_split_model.onnx")

# 验证ONNX模型
print("\n--- Validating ONNX model ---")
import onnx
onnx_model = onnx.load("concat_split_model.onnx")
onnx.checker.check_model(onnx_model)
print("ONNX model validation passed!")

# 测试ONNX模型推理
import onnxruntime as ort
import numpy as np

# 创建ORT会话
ort_session = ort.InferenceSession("concat_split_model.onnx")

# 测试不同尺寸
test_sizes = [(2, 3, 224, 224), (3, 3, 256, 256), (1, 3, 128, 128)]
for size in test_sizes:
    print(f"\nTesting ONNX with size {size}")
    
    # 创建测试输入
    x1_np = np.random.randn(*size).astype(np.float32)
    x2_np = np.random.randn(size[0], 5, size[2], size[3]).astype(np.float32)
    
    # ONNX推理
    ort_inputs = {
        'x1': x1_np,
        'x2': x2_np
    }
    
    ort_outputs = ort_session.run(None, ort_inputs)
    
    print(f"ONNX concatenated output shape: {ort_outputs[0].shape}")
    print(f"ONNX x1_restored shape: {ort_outputs[1].shape}")
    print(f"ONNX x2_restored shape: {ort_outputs[2].shape}")