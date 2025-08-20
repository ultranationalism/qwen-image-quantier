from diffusers.models.transformers.transformer_qwenimage import QwenEmbedRope

import torch
import torch.nn as nn
import functools
from typing import List, Union, Tuple

class QwenEmbedRopeReal(nn.Module):
    def __init__(self, theta: int, axes_dim: List[int], scale_rope=False):
        super().__init__()
        self.theta = theta
        self.axes_dim = axes_dim
        self.scale_rope = scale_rope
        
        # 预计算索引范围
        pos_index = torch.arange(1024)
        neg_index = torch.arange(1024).flip(0) * -1 - 1
        
        # 预计算所有位置的cos/sin值
        self.pos_cos, self.pos_sin = self._precompute_freqs(pos_index)
        self.neg_cos, self.neg_sin = self._precompute_freqs(neg_index)
        
        # 缓存
        self.rope_cache = {}
    
    def _precompute_freqs(self, index):
        """预计算所有维度的cos/sin值"""
        cos_list, sin_list = [], []
        for dim in self.axes_dim:
            freqs = 1.0 / (self.theta ** (torch.arange(0, dim, 2).float() / dim))
            angles = torch.outer(index.float(), freqs)
            cos_list.append(torch.cos(angles))
            sin_list.append(torch.sin(angles))
        return cos_list, sin_list

    def forward(self, video_fhw, txt_seq_lens, device):
        if isinstance(video_fhw, list):
            video_fhw = video_fhw[0]
        frame, height, width = video_fhw
        rope_key = f"{frame}_{height}_{width}"

        if not torch.compiler.is_compiling():
            if rope_key not in self.rope_cache:
                self.rope_cache[rope_key] = self._compute_video_freqs(frame, height, width)
            vid_freqs = self.rope_cache[rope_key]
        else:
            vid_freqs = self._compute_video_freqs(frame, height, width)

        if self.scale_rope:
            max_vid_index = max(height // 2, width // 2)
        else:
            max_vid_index = max(height, width)

        max_len = max(txt_seq_lens)
        
        # 文本位置编码 (cos, sin)
        txt_cos = torch.cat([c[max_vid_index:max_vid_index+max_len] for c in self.pos_cos], dim=1)
        txt_sin = torch.cat([s[max_vid_index:max_vid_index+max_len] for s in self.pos_sin], dim=1)
        txt_freqs = (txt_cos, txt_sin)

        return vid_freqs, txt_freqs

    @functools.lru_cache(maxsize=None)
    def _compute_video_freqs(self, frame, height, width):
        # 获取每个维度的cos/sin
        frame_cos, frame_sin = self.pos_cos[0][:frame], self.pos_sin[0][:frame]
        
        if self.scale_rope:
            # 处理height维度
            h_pos = self.pos_cos[1][:height//2]
            h_neg = self.neg_cos[1][-(height - height//2):]
            height_cos = torch.cat([h_neg, h_pos], dim=0)
            height_sin = torch.cat([
                self.neg_sin[1][-(height - height//2):],
                self.pos_sin[1][:height//2]
            ], dim=0)
            
            # 处理width维度
            w_pos = self.pos_cos[2][:width//2]
            w_neg = self.neg_cos[2][-(width - width//2):]
            width_cos = torch.cat([w_neg, w_pos], dim=0)
            width_sin = torch.cat([
                self.neg_sin[2][-(width - width//2):],
                self.pos_sin[2][:width//2]
            ], dim=0)
        else:
            height_cos, height_sin = self.pos_cos[1][:height], self.pos_sin[1][:height]
            width_cos, width_sin = self.pos_cos[2][:width], self.pos_sin[2][:width]

        # 扩展维度并合并
        frame_cos = frame_cos.view(frame, 1, 1, -1).expand(frame, height, width, -1)
        frame_sin = frame_sin.view(frame, 1, 1, -1).expand(frame, height, width, -1)
        
        height_cos = height_cos.view(1, height, 1, -1).expand(frame, height, width, -1)
        height_sin = height_sin.view(1, height, 1, -1).expand(frame, height, width, -1)
        
        width_cos = width_cos.view(1, 1, width, -1).expand(frame, height, width, -1)
        width_sin = width_sin.view(1, 1, width, -1).expand(frame, height, width, -1)

        # 合并三个维度的位置编码
        total_cos = torch.cat([frame_cos, height_cos, width_cos], dim=-1)
        total_sin = torch.cat([frame_sin, height_sin, width_sin], dim=-1)
        
        # 展平为序列
        seq_lens = frame * height * width
        total_cos = total_cos.reshape(seq_lens, -1).contiguous()
        total_sin = total_sin.reshape(seq_lens, -1).contiguous()

        return total_cos, total_sin
    

def test_rope_precision():
    """测试实数版本和复数版本的精度差异"""
    
    # 初始化两个版本的位置编码器
    theta = 10000
    axes_dim = [128, 128, 128]
    scale_rope = True
    
    rope_complex = QwenEmbedRope(theta, axes_dim, scale_rope)
    rope_real = QwenEmbedRopeReal(theta, axes_dim, scale_rope)
    
    # 测试相同的输入 - 修正这里！
    video_shape = [[16, 32, 32]]  # 16帧 32x32，保持为列表
    txt_lengths = [256, 256]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 获取位置编码
    with torch.no_grad():
        vid_complex, txt_complex = rope_complex(video_shape, txt_lengths, device)
        vid_real, txt_real = rope_real(video_shape, txt_lengths, device)
    
    print(f"vid_complex type: {type(vid_complex)}")
    print(f"txt_complex type: {type(txt_complex)}")
    print(f"vid_real type: {type(vid_real)}")
    print(f"txt_real type: {type(txt_real)}")
    
    # 将复数版本转换为实数表示进行比较
    if isinstance(vid_complex, torch.Tensor):  # 复数版本
        print("复数版本检测到")
        vid_complex_cos = vid_complex.real
        vid_complex_sin = vid_complex.imag
        txt_complex_cos = txt_complex.real
        txt_complex_sin = txt_complex.imag
    else:  # 已经是 (cos, sin) 元组
        print("实数版本检测到")
        vid_complex_cos, vid_complex_sin = vid_complex
        txt_complex_cos, txt_complex_sin = txt_complex
    
    # 实数版本
    vid_real_cos, vid_real_sin = vid_real
    txt_real_cos, txt_real_sin = txt_real
    
    print(f"vid_complex shape: {vid_complex_cos.shape if isinstance(vid_complex, torch.Tensor) else vid_complex[0].shape}")
    print(f"vid_real shape: {vid_real_cos.shape}")
    print(f"txt_complex shape: {txt_complex_cos.shape if isinstance(txt_complex, torch.Tensor) else txt_complex[0].shape}")
    print(f"txt_real shape: {txt_real_cos.shape}")
    
    # 计算精度差异
    def compute_diff(real_tensor, complex_tensor, name):
        diff = torch.abs(real_tensor - complex_tensor)
        max_diff = torch.max(diff).item()
        mean_diff = torch.mean(diff).item()
        print(f"{name} - Max diff: {max_diff:.8f}, Mean diff: {mean_diff:.8f}")
        return max_diff, mean_diff
    
    print("=" * 50)
    print("精度对比测试结果:")
    print("=" * 50)
    
    # 视频位置编码精度对比
    vid_cos_max, vid_cos_mean = compute_diff(vid_real_cos, vid_complex_cos, "Video Cos")
    vid_sin_max, vid_sin_mean = compute_diff(vid_real_sin, vid_complex_sin, "Video Sin")
    
    # 文本位置编码精度对比
    txt_cos_max, txt_cos_mean = compute_diff(txt_real_cos, txt_complex_cos, "Text Cos")
    txt_sin_max, txt_sin_mean = compute_diff(txt_real_sin, txt_complex_sin, "Text Sin")
    
    # 总体统计
    print("=" * 50)
    print("总体统计:")
    print(f"最大差异: {max(vid_cos_max, vid_sin_max, txt_cos_max, txt_sin_max):.8f}")
    print(f"平均差异: {(vid_cos_mean + vid_sin_mean + txt_cos_mean + txt_sin_mean) / 4:.8f}")
    
    # 检查是否在可接受范围内
    tolerance = 1e-6
    if (vid_cos_max < tolerance and vid_sin_max < tolerance and 
        txt_cos_max < tolerance and txt_sin_max < tolerance):
        print("✅ 精度测试通过！实数版本与复数版本基本一致")
    else:
        print("⚠️  精度差异较大，需要检查实现")
    
    return {
        'video_cos_max': vid_cos_max,
        'video_sin_max': vid_sin_max,
        'text_cos_max': txt_cos_max,
        'text_sin_max': txt_sin_max,
        'all_passed': all([x < tolerance for x in [vid_cos_max, vid_sin_max, txt_cos_max, txt_sin_max]])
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
