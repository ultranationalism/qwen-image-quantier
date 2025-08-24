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
        pos_index = torch.arange(4096)
        neg_index = torch.arange(4096).flip(0) * -1 - 1
        
        # 预计算所有位置的cos/sin值
        pos_cos, pos_sin = self._precompute_freqs(pos_index)
        neg_cos, neg_sin = self._precompute_freqs(neg_index)
        self.register_buffer("pos_cos", torch.cat(pos_cos, dim=1).float(), persistent=False)
        self.register_buffer("pos_sin", torch.cat(pos_sin, dim=1).float(), persistent=False)
        self.register_buffer("neg_cos", torch.cat(neg_cos, dim=1).float(), persistent=False)
        self.register_buffer("neg_sin", torch.cat(neg_sin, dim=1).float(), persistent=False)
        
        # 缓存
        self.rope_cache = {}
    
    def _precompute_freqs(self, index):
        """返回 list[Tensor]，每个元素形状 [max_pos, dim//2]"""
        cos_list, sin_list = [], []
        for dim in self.axes_dim:
            freqs = 1.0 / (self.theta ** (
                torch.arange(0, dim, 2, dtype=torch.float32) / dim))
            angles = torch.outer(index.float(), freqs)   # [max_pos, dim//2]
            cos_list.append(torch.cos(angles))
            sin_list.append(torch.sin(angles))
        return cos_list, sin_list

    def forward(self, video_fhw, txt_seq_lens, device):
        if self.pos_cos.device != device:
            self.pos_cos = self.pos_cos.to(device)
            self.pos_sin = self.pos_sin.to(device)
            self.neg_cos = self.neg_cos.to(device)
            self.neg_sin = self.neg_sin.to(device)

        if isinstance(video_fhw, list):
            video_fhw = video_fhw[0]
        if not isinstance(video_fhw, list):
            video_fhw = [video_fhw]
        
        frame, height, width = video_fhw[0]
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
        txt_cos = self.pos_cos[max_vid_index: max_vid_index + max_len]
        txt_sin = self.pos_sin[max_vid_index: max_vid_index + max_len]
        txt_freqs = (txt_cos.to(torch.bfloat16), txt_sin.to(torch.bfloat16))

        return vid_freqs, txt_freqs

    @functools.lru_cache(maxsize=None)
    def _compute_video_freqs(self, frame: int, height: int, width: int):
        seq_len = frame * height * width

        # 1. 先把 [4096, sum(dim//2)] 切成 3 份
        cos_list = self.pos_cos.split([d // 2 for d in self.axes_dim], dim=1)
        sin_list = self.pos_sin.split([d // 2 for d in self.axes_dim], dim=1)
        neg_cos_list = self.neg_cos.split([d // 2 for d in self.axes_dim], dim=1)
        neg_sin_list = self.neg_sin.split([d // 2 for d in self.axes_dim], dim=1)

        # 2. frame 维度
        frame_cos = cos_list[0][:frame].view(frame, 1, 1, -1).expand(frame, height, width, -1)
        frame_sin = sin_list[0][:frame].view(frame, 1, 1, -1).expand(frame, height, width, -1)

        # 3. height 维度
        if self.scale_rope:
            h_cos = torch.cat([neg_cos_list[1][-(height - height // 2):],
                            cos_list[1][:height // 2]], dim=0)
            h_sin = torch.cat([neg_sin_list[1][-(height - height // 2):],
                            sin_list[1][:height // 2]], dim=0)
        else:
            h_cos = cos_list[1][:height]
            h_sin = sin_list[1][:height]
        h_cos = h_cos.view(1, height, 1, -1).expand(frame, height, width, -1)
        h_sin = h_sin.view(1, height, 1, -1).expand(frame, height, width, -1)

        # 4. width 维度
        if self.scale_rope:
            w_cos = torch.cat([neg_cos_list[2][-(width - width // 2):],
                            cos_list[2][:width // 2]], dim=0)
            w_sin = torch.cat([neg_sin_list[2][-(width - width // 2):],
                            sin_list[2][:width // 2]], dim=0)
        else:
            w_cos = cos_list[2][:width]
            w_sin = sin_list[2][:width]
        w_cos = w_cos.view(1, 1, width, -1).expand(frame, height, width, -1)
        w_sin = w_sin.view(1, 1, width, -1).expand(frame, height, width, -1)

        # 5. 拼接并展平
        total_cos = torch.cat([frame_cos, h_cos, w_cos], dim=-1).reshape(seq_len, -1).to(torch.bfloat16)
        total_sin = torch.cat([frame_sin, h_sin, w_sin], dim=-1).reshape(seq_len, -1).to(torch.bfloat16)

        return total_cos.contiguous(), total_sin.contiguous()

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
