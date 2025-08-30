import onnxruntime as ort
import numpy as np

sess = ort.InferenceSession("dynamic_unflatten_model.onnx")

# 测试动态 batch_size 和动态第二维度
test_cases = [
    (1, 6),   # -> [1, 2, 3]
    (2, 8),   # -> [2, 2, 4]
    (3, 10),  # -> [3, 2, 5]
]

for batch_size, dim in test_cases:
    input_data = np.random.randn(batch_size, dim).astype(np.float32)
    output = sess.run(None, {"input": input_data})[0]
    print(f"Input [{batch_size}, {dim}] -> Output {list(output.shape)}")