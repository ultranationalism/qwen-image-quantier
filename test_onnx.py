import torch
import torch.nn as nn

class ListInputModel(nn.Module):
    def forward(self, tensor_input, int_param):
        # 将标量转换为1维张量
        int_tensor = torch.tensor([int_param],  # 注意这里的列表包装
                                 dtype=tensor_input.dtype,
                                 device=tensor_input.device)
        scaled_output = tensor_input * int_tensor
        return scaled_output

model = ListInputModel()
model.eval()

dummy_input = torch.randn(1, 3, 224, 224)
int_param = 2

args = (dummy_input, int_param)

torch.onnx.export(model, args, "list_input_model.onnx",
                 input_names=['image_input', 'multiplier'],
                 output_names=['output'],
                 dynamic_axes={
                     'image_input': {0: 'batch_size'},
                     'output': {0: 'batch_size'}
                 })