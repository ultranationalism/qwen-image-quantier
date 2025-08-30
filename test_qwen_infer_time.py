import torch
import time
from qwen_inject import monkey_patch_qwen_rope
monkey_patch_qwen_rope()

from diffusers import DiffusionPipeline
from typing import Dict, Any
from modelscope import DiffusionPipeline

def _gen_dummy_inp_and_dyn_shapes_qwen(backbone, min_bs=1, opt_bs=1):
    cls = backbone.__class__
    assert cls.__name__ == "QwenImageTransformer2DModel"
    cfg = backbone.config

    latent_seq_len = 4096
    latent_dim = cfg.in_channels  # 64
    
    # Typical text sequence lengths observed in examples
    text_seq_len_min = 25
    text_seq_len_opt = 25
    joint_attention_dim = cfg.joint_attention_dim  # 3584
    img_shapes = (2, 4096, 64)  # (frame, height, width) for a single image
    txt_seq_lens = (2, text_seq_len_min, 64)
    dtype = backbone.dtype
    
    dummy_input = {
        "hidden_states": torch.randn(min_bs, latent_seq_len, latent_dim, dtype=dtype).cuda(),
        "encoder_hidden_states": torch.randn(min_bs, text_seq_len_min, joint_attention_dim, dtype=dtype).cuda(),
        "encoder_hidden_states_mask": torch.ones(min_bs, text_seq_len_min, dtype=torch.bool).cuda(),
        "timestep": torch.tensor([1], dtype=dtype).cuda(),
        "img_shapes": torch.randn(img_shapes, dtype=dtype).cuda(), 
        "txt_seq_lens": torch.randn(txt_seq_lens, dtype=dtype).cuda(), 
        "guidance": True,
        "return_dict": False,
    }
    return dummy_input

def test_transformer_performance():
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 加载模型
    model_path = "Qwen/Qwen-Image"
    torch_dtype = torch.bfloat16  # 使用半精度以节省显存和加速
    
    print("Loading model...")
    pipeline = DiffusionPipeline.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        cache_dir="/root/autodl-tmp/huggingface/hub"
    )
    
    # 提取 transformer 模型
    transformer = pipeline.transformer
    transformer = transformer.to(device)
    transformer.eval()  # 设置为评估模式
    
    # 生成 dummy input
    print("Generating dummy inputs...")
    dummy_input = _gen_dummy_inp_and_dyn_shapes_qwen(transformer)
    
    # 预热
    print("Warming up...")
    with torch.no_grad():
        # with torch.autocast(device_type='cuda', dtype=torch.float16):
        for _ in range(3):
            _ = transformer(**dummy_input)
    
    # 同步 CUDA 操作
    torch.cuda.synchronize()
    
    # 测试推理时间
    print("Testing inference time...")
    num_runs = 10
    timings = []
    
    with torch.no_grad():
        # with torch.autocast(device_type='cuda', dtype=torch.float16):
        for i in range(num_runs):
            start_time = time.time()
            
            # 执行推理
            output = transformer(**dummy_input)
            
            # 同步 CUDA 操作
            torch.cuda.synchronize()
            
            end_time = time.time()
            timings.append((end_time - start_time) * 1000)  # 转换为毫秒
            
            print(f"Run {i+1}/{num_runs}: {timings[-1]:.2f} ms")
    
    # 计算统计信息
    avg_time = sum(timings) / len(timings)
    min_time = min(timings)
    max_time = max(timings)
    
    print(f"\nPerformance Results:")
    print(f"Average inference time: {avg_time:.2f} ms")
    print(f"Minimum inference time: {min_time:.2f} ms")
    print(f"Maximum inference time: {max_time:.2f} ms")
    print(f"Throughput: {1000/avg_time:.2f} inferences/second")
    
    # 显存使用情况
    if torch.cuda.is_available():
        memory_allocated = torch.cuda.max_memory_allocated() / 1024**2  # MB
        memory_reserved = torch.cuda.max_memory_reserved() / 1024**2  # MB
        print(f"Max memory allocated: {memory_allocated:.2f} MB")
        print(f"Max memory reserved: {memory_reserved:.2f} MB")
    
    return timings, avg_time

if __name__ == "__main__":
    # 设置 CUDA 优化
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    
    # 运行测试
    timings, avg_time = test_transformer_performance()