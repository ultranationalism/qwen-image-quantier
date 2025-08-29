from diffusers.models.transformers.transformer_qwenimage import QwenEmbedRope

import torch
import torch.nn as nn
import functools
from typing import List, Union, Tuple
from qwen_inject import apply_rotary_emb_qwen,QwenEmbedRopeReal
# def apply_rotary_emb_qwen(
#     x: torch.Tensor,
#     freqs_cis: Union[torch.Tensor, Tuple[torch.Tensor]],
#     use_real: bool = True,
#     use_real_unbind_dim: int = -1,
# ) -> torch.Tensor:
#     """
#     Apply rotary embeddings to input tensors using the given frequency tensor.
#     """
#     if use_real:
#         cos, sin = freqs_cis                    # [S, D//2]
#         cos = cos[None, :, None, :].to(x.device)   # [1, S, 1, D//2]
#         sin = sin[None, :, None, :].to(x.device)   # [1, S, 1, D//2]

#         # 把最后一维 D 拆成 (..., D//2, 2) -> 实部/虚部
#         x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)  # [B, S, H, D//2]

#         # 旋转
#         out_real = x_real * cos - x_imag * sin
#         out_imag = x_real * sin + x_imag * cos
#         out = torch.stack([out_real, out_imag], dim=-1).flatten(3)   # [B, S, H, D]

#         return out
#     else:
#         # 复数模式保持不变
#         x_rotated = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
#         freqs_cis = freqs_cis.unsqueeze(1)
#         x_out = torch.view_as_real(x_rotated * freqs_cis).flatten(3)
#         return x_out.type_as(x)


# class QwenEmbedRopeReal(nn.Module):
#     def __init__(self, theta: int, axes_dim: List[int], scale_rope=False):
#         super().__init__()
#         self.theta = theta
#         self.axes_dim = axes_dim
#         self.scale_rope = scale_rope
        
#         # 预计算索引范围
#         pos_index = torch.arange(1024)
#         neg_index = torch.arange(1024).flip(0) * -1 - 1
        
#         # 预计算所有位置的cos/sin值
#         self.pos_cos, self.pos_sin = self._precompute_freqs(pos_index)
#         self.neg_cos, self.neg_sin = self._precompute_freqs(neg_index)
        
#         # 缓存
#         self.rope_cache = {}
    
#     def _precompute_freqs(self, index):
#         """预计算所有维度的cos/sin值"""
#         cos_list, sin_list = [], []
#         for dim in self.axes_dim:
#             freqs = 1.0 / (self.theta ** (torch.arange(0, dim, 2).float() / dim))
#             angles = torch.outer(index.float(), freqs)
#             cos_list.append(torch.cos(angles))
#             sin_list.append(torch.sin(angles))
#         return cos_list, sin_list

#     def forward(self, video_fhw, txt_seq_lens, device):
#         if isinstance(video_fhw, list):
#             video_fhw = video_fhw[0]
#         frame, height, width = video_fhw
#         rope_key = f"{frame}_{height}_{width}"

#         if not torch.compiler.is_compiling():
#             if rope_key not in self.rope_cache:
#                 self.rope_cache[rope_key] = self._compute_video_freqs(frame, height, width)
#             vid_freqs = self.rope_cache[rope_key]
#         else:
#             vid_freqs = self._compute_video_freqs(frame, height, width)

#         if self.scale_rope:
#             max_vid_index = max(height // 2, width // 2)
#         else:
#             max_vid_index = max(height, width)

#         max_len = max(txt_seq_lens)
        
#         # 文本位置编码 (cos, sin)
#         txt_cos = torch.cat([c[max_vid_index:max_vid_index+max_len] for c in self.pos_cos], dim=1)
#         txt_sin = torch.cat([s[max_vid_index:max_vid_index+max_len] for s in self.pos_sin], dim=1)
#         txt_freqs = (txt_cos, txt_sin)

#         return vid_freqs, txt_freqs

#     @functools.lru_cache(maxsize=None)
#     def _compute_video_freqs(self, frame, height, width):
#         # 获取每个维度的cos/sin
#         frame_cos, frame_sin = self.pos_cos[0][:frame], self.pos_sin[0][:frame]
        
#         if self.scale_rope:
#             # 处理height维度
#             h_pos = self.pos_cos[1][:height//2]
#             h_neg = self.neg_cos[1][-(height - height//2):]
#             height_cos = torch.cat([h_neg, h_pos], dim=0)
#             height_sin = torch.cat([
#                 self.neg_sin[1][-(height - height//2):],
#                 self.pos_sin[1][:height//2]
#             ], dim=0)
            
#             # 处理width维度
#             w_pos = self.pos_cos[2][:width//2]
#             w_neg = self.neg_cos[2][-(width - width//2):]
#             width_cos = torch.cat([w_neg, w_pos], dim=0)
#             width_sin = torch.cat([
#                 self.neg_sin[2][-(width - width//2):],
#                 self.pos_sin[2][:width//2]
#             ], dim=0)
#         else:
#             height_cos, height_sin = self.pos_cos[1][:height], self.pos_sin[1][:height]
#             width_cos, width_sin = self.pos_cos[2][:width], self.pos_sin[2][:width]

#         # 扩展维度并合并
#         frame_cos = frame_cos.view(frame, 1, 1, -1).expand(frame, height, width, -1)
#         frame_sin = frame_sin.view(frame, 1, 1, -1).expand(frame, height, width, -1)
        
#         height_cos = height_cos.view(1, height, 1, -1).expand(frame, height, width, -1)
#         height_sin = height_sin.view(1, height, 1, -1).expand(frame, height, width, -1)
        
#         width_cos = width_cos.view(1, 1, width, -1).expand(frame, height, width, -1)
#         width_sin = width_sin.view(1, 1, width, -1).expand(frame, height, width, -1)

#         # 合并三个维度的位置编码
#         total_cos = torch.cat([frame_cos, height_cos, width_cos], dim=-1)
#         total_sin = torch.cat([frame_sin, height_sin, width_sin], dim=-1)
        
#         # 展平为序列
#         seq_lens = frame * height * width
#         total_cos = total_cos.reshape(seq_lens, -1).contiguous()
#         total_sin = total_sin.reshape(seq_lens, -1).contiguous()

#         return total_cos, total_sin
    

def test_rope_precision():
    """测试实数版本和复数版本的精度差异"""
    
    # 初始化两个版本的位置编码器
    theta = 10000
    axes_dim =[64,64,64]
    scale_rope = True
    
    rope_complex = QwenEmbedRope(theta, axes_dim, scale_rope)
    rope_real = QwenEmbedRopeReal(theta, axes_dim, scale_rope)
    
    # 测试相同的输入
    video_shape =  [(16, 32, 32)]  # 16帧 32x32
    txt_lengths = [256, 256]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 生成随机输入数据
    batch_size, seq_len, heads, dim = 2, 256, 8, 192
    x = torch.randn(batch_size, seq_len, heads, dim, device=device)
    
    # 获取位置编码
    with torch.no_grad():
        vid_complex, txt_complex = rope_complex(video_shape, txt_lengths, device)
        vid_real, txt_real = rope_real(video_shape, txt_lengths, device)
    
    # ===== 测试1: 位置编码本身的精度 =====
    print("=" * 60)
    print("测试1: 位置编码本身的精度对比")
    print("=" * 60)
    
    # 将复数版本转换为实数表示进行比较
    if isinstance(vid_complex, torch.Tensor):  # 复数版本
        vid_complex_cos = vid_complex.real
        vid_complex_sin = vid_complex.imag
        txt_complex_cos = txt_complex.real
        txt_complex_sin = txt_complex.imag
    else:  # 已经是 (cos, sin) 元组
        vid_complex_cos, vid_complex_sin = vid_complex
        txt_complex_cos, txt_complex_sin = txt_complex
    
    # 实数版本
    vid_real_cos, vid_real_sin = vid_real
    txt_real_cos, txt_real_sin = txt_real
    
    # 计算精度差异
    def compute_diff(real_tensor, complex_tensor, name):
        real_tensor=real_tensor.to(complex_tensor.device)
        diff = torch.abs(real_tensor - complex_tensor)
        max_diff = torch.max(diff).item()
        mean_diff = torch.mean(diff).item()
        print(f"{name} - Max diff: {max_diff:.10f}, Mean diff: {mean_diff:.10f}")
        return max_diff, mean_diff
    
    vid_cos_max, vid_cos_mean = compute_diff(vid_real_cos, vid_complex_cos, "Video Cos")
    vid_sin_max, vid_sin_mean = compute_diff(vid_real_sin, vid_complex_sin, "Video Sin")
    txt_cos_max, txt_cos_mean = compute_diff(txt_real_cos, txt_complex_cos, "Text Cos")
    txt_sin_max, txt_sin_mean = compute_diff(txt_real_sin, txt_complex_sin, "Text Sin")
    
    # ===== 测试2: apply_rotary_emb_qwen 的输出一致性 =====
    print("\n" + "=" * 60)
    print("测试2: apply_rotary_emb_qwen 输出一致性")
    print("=" * 60)
    
    # 使用文本位置编码进行测试（序列长度匹配）
    with torch.no_grad():
        # 复数模式 - 确保位置编码在正确设备上
        txt_complex_device = txt_complex.to(x.device) if hasattr(txt_complex, 'to') else txt_complex
        out_complex = apply_rotary_emb_qwen(
            x, txt_complex_device, use_real=False, use_real_unbind_dim=-1
        )
        
        # 实数模式 - 确保位置编码在正确设备上
        txt_real_device = (txt_real[0].to(x.device), txt_real[1].to(x.device))
        out_real = apply_rotary_emb_qwen(
            x, txt_real_device, use_real=True, use_real_unbind_dim=-1
        )

        
        # 实数模式（使用复数版本转换的位置编码）
        txt_complex_as_real = (txt_complex_cos, txt_complex_sin)
        out_real_from_complex = apply_rotary_emb_qwen(
            x, txt_complex_as_real, use_real=True, use_real_unbind_dim=-1
        )
    
    # 比较输出结果
    def compare_outputs(out1, out2, name1, name2):
        diff = torch.abs(out1 - out2)
        max_diff = torch.max(diff).item()
        mean_diff = torch.mean(diff).item()
        print(f"{name1} vs {name2}:")
        print(f"  Max diff: {max_diff:.10f}, Mean diff: {mean_diff:.10f}")
        return max_diff, mean_diff
    
    # 比较各种组合
    max1, mean1 = compare_outputs(out_real, out_complex, "实数模式(实)", "复数模式")
    max2, mean2 = compare_outputs(out_real_from_complex, out_complex, "实数模式(复)", "复数模式")
    max3, mean3 = compare_outputs(out_real, out_real_from_complex, "实数模式(实)", "实数模式(复)")
    
    # ===== 测试3: 视频位置编码的应用测试 =====
    print("\n" + "=" * 60)
    print("测试3: 视频位置编码应用测试")
    print("=" * 60)
    
    # 创建匹配视频序列长度的输入
    video_seq_len = 16 * 32 * 32  # frame * height * width
    x_video = torch.randn(batch_size, video_seq_len, heads, dim, device=device)
    
    with torch.no_grad():
        # 复数模式
        vid_complex_device = vid_complex.to(x_video.device)
        out_video_complex = apply_rotary_emb_qwen(
            x_video, vid_complex_device, use_real=False, use_real_unbind_dim=-1
        )
        
        # 实数模式
        vid_real_device = (vid_real[0].to(x_video.device), vid_real[1].to(x_video.device))
        out_video_real = apply_rotary_emb_qwen(
            x_video, vid_real_device, use_real=True, use_real_unbind_dim=-1
        )
    
    max4, mean4 = compare_outputs(out_video_real, out_video_complex, "视频实数模式", "视频复数模式")
    
    # ===== 总体统计 =====
    print("\n" + "=" * 60)
    print("总体统计:")
    print("=" * 60)
    
    tolerance = 1e-6
    position_encoding_passed = all([x < tolerance for x in [vid_cos_max, vid_sin_max, txt_cos_max, txt_sin_max]])
    application_passed = all([x < tolerance for x in [max1, max2, max3, max4]])
    
    print(f"位置编码精度测试: {'✅通过' if position_encoding_passed else '❌失败'}")
    print(f"应用函数一致性测试: {'✅通过' if application_passed else '❌失败'}")
    
    if position_encoding_passed and application_passed:
        print("🎉 所有测试通过！实数版本与复数版本完全一致")
    else:
        print("⚠️  存在差异，需要检查实现")
    
    return {
        'position_encoding': {
            'video_cos_max': vid_cos_max,
            'video_sin_max': vid_sin_max,
            'text_cos_max': txt_cos_max,
            'text_sin_max': txt_sin_max,
            'passed': position_encoding_passed
        },
        'application': {
            'real_vs_complex_max': max1,
            'real_from_complex_vs_complex_max': max2,
            'real_vs_real_from_complex_max': max3,
            'video_real_vs_complex_max': max4,
            'passed': application_passed
        }
    }

if __name__ == "__main__":
    # 运行测试
    result = test_rope_precision()
    
    # 额外的验证：检查旋转矩阵的性质
    print("\n" + "=" * 50)
    print("旋转矩阵性质验证:")
    
    # 随机选择一个位置进行验证
    test_idx = 100
    rope_real = QwenEmbedRopeReal(10000, [128, 128, 128], True)
    cos_val, sin_val = rope_real._compute_video_freqs(16, 32, 32)
    cos_val = cos_val[test_idx, 0].item()
    sin_val = sin_val[test_idx, 0].item()
    
    # 检查 cos² + sin² ≈ 1
    ortho_check = cos_val**2 + sin_val**2
    print(f"cos² + sin² = {ortho_check:.10f} (应该接近1.0)")
    
    if abs(ortho_check - 1.0) < 1e-6:
        print("✅ 旋转矩阵正交性验证通过")
    else:
        print("❌ 旋转矩阵正交性验证失败")

    