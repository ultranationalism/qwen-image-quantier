import importlib
import sys
from types import ModuleType

import torch
import torch.nn as nn
import functools
from typing import List, Union, Tuple

def apply_rotary_emb_qwen(
    x: torch.Tensor,
    freqs_cis: Union[torch.Tensor, Tuple[torch.Tensor]],
    use_real: bool = True,
    use_real_unbind_dim: int = -1,
) -> torch.Tensor:
    """
    Apply rotary embeddings to input tensors using the given frequency tensor.
    """
    cos, sin = freqs_cis                    # [S, D//2]
    cos = cos[None, :, None, :].to(x.device)   # [1, S, 1, D//2]
    sin = sin[None, :, None, :].to(x.device)   # [1, S, 1, D//2]

    # 把最后一维 D 拆成 (..., D//2, 2) -> 实部/虚部
    x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)  # [B, S, H, D//2]

    # 旋转
    out_real = x_real * cos - x_imag * sin
    out_imag = x_real * sin + x_imag * cos
    out = torch.stack([out_real, out_imag], dim=-1).flatten(3)   # [B, S, H, D]

    return out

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

def monkey_patch_qwen_rope():
    # 2. 拿到官方模块
    import diffusers.models.transformers.transformer_qwenimage as official_mod

    # 如果已经被 import 过，需要重新加载一下，让补丁生效
    importlib.reload(official_mod)

    # 3. 替换符号
    setattr(official_mod, "QwenEmbedRope",       QwenEmbedRopeReal)
    setattr(official_mod, "apply_rotary_emb_qwen", apply_rotary_emb_qwen)

    # 4. 写回 sys.modules，使后续 import 都拿到已 Patch 的版本
    sys.modules["diffusers.models.transformers.transformer_qwenimage"] = official_mod
       

if __name__ == "__main__":
    # 演示：patch -> 测试
    monkey_patch_qwen_rope()

    from diffusers.models.transformers.transformer_qwenimage import (
        QwenEmbedRope, apply_rotary_emb_qwen,QwenImageTransformer2DModel
    )
    print("QwenEmbedRope =", QwenEmbedRope)
    print("apply_rotary_emb_qwen =", apply_rotary_emb_qwen)
    model = QwenImageTransformer2DModel(1,1,1,1,1,1,1)
    print(type(model.pos_embed))
