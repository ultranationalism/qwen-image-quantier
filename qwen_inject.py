import importlib
import sys
from types import ModuleType

import torch
import torch.nn as nn
import functools
from diffusers.models.transformers.transformer_qwenimage import logger,Attention,dispatch_attention_fn
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.utils import USE_PEFT_BACKEND, scale_lora_layers, unscale_lora_layers
from typing import List, Union, Tuple, Optional, Dict, Any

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
    
def __call__patch(
        self,
        attn: Attention,
        hidden_states: torch.FloatTensor,  # Image stream
        encoder_hidden_states: torch.FloatTensor = None,  # Text stream
        encoder_hidden_states_mask: torch.FloatTensor = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
    ) -> torch.FloatTensor:
    if encoder_hidden_states is None:
        raise ValueError("QwenDoubleStreamAttnProcessor2_0 requires encoder_hidden_states (text stream)")

    seq_txt = encoder_hidden_states.size(1)

    # Compute QKV for image stream (sample projections)
    img_query = attn.to_q(hidden_states)
    img_key = attn.to_k(hidden_states)
    img_value = attn.to_v(hidden_states)

    # Compute QKV for text stream (context projections)
    txt_query = attn.add_q_proj(encoder_hidden_states)
    txt_key = attn.add_k_proj(encoder_hidden_states)
    txt_value = attn.add_v_proj(encoder_hidden_states)

    # Reshape for multi-head attention
    img_query = img_query.unflatten(-1, (attn.heads, -1))
    img_key = img_key.unflatten(-1, (attn.heads, -1))
    img_value = img_value.unflatten(-1, (attn.heads, -1))

    txt_query = txt_query.unflatten(-1, (attn.heads, -1))
    txt_key = txt_key.unflatten(-1, (attn.heads, -1))
    txt_value = txt_value.unflatten(-1, (attn.heads, -1))

    # Apply QK normalization
    if attn.norm_q is not None:
        img_query = attn.norm_q(img_query)
    if attn.norm_k is not None:
        img_key = attn.norm_k(img_key)
    if attn.norm_added_q is not None:
        txt_query = attn.norm_added_q(txt_query)
    if attn.norm_added_k is not None:
        txt_key = attn.norm_added_k(txt_key)

    # Apply RoPE
    if image_rotary_emb is not None:
        img_freqs, txt_freqs = image_rotary_emb
        img_query = apply_rotary_emb_qwen(img_query, img_freqs, use_real=False)
        img_key = apply_rotary_emb_qwen(img_key, img_freqs, use_real=False)
        txt_query = apply_rotary_emb_qwen(txt_query, txt_freqs, use_real=False)
        txt_key = apply_rotary_emb_qwen(txt_key, txt_freqs, use_real=False)

    # Concatenate for joint attention
    # Order: [text, image]
    joint_query = torch.cat([txt_query, img_query], dim=1)
    joint_key = torch.cat([txt_key, img_key], dim=1)
    joint_value = torch.cat([txt_value, img_value], dim=1)

    # Compute joint attention
    joint_hidden_states = dispatch_attention_fn(
        joint_query,
        joint_key,
        joint_value,
        attn_mask=attention_mask,
        dropout_p=0.0,
        is_causal=False,
        backend=self._attention_backend,
    )

    # Reshape back
    joint_hidden_states = joint_hidden_states.flatten(2, 3)
    joint_hidden_states = joint_hidden_states.to(joint_query.dtype)

    # Split attention outputs back
    txt_attn_output = joint_hidden_states[:, :seq_txt, :]  # Text part
    img_attn_output = joint_hidden_states[:, seq_txt:, :]  # Image part

    # Apply output projections
    img_attn_output = attn.to_out[0](img_attn_output)
    if len(attn.to_out) > 1:
        img_attn_output = attn.to_out[1](img_attn_output)  # dropout

    txt_attn_output = attn.to_add_out(txt_attn_output)

    return img_attn_output, txt_attn_output
   
def forward_patched(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        encoder_hidden_states_mask: torch.Tensor = None,
        timestep: torch.LongTensor = None,
        img_shapes: Optional[List[Tuple[int, int, int]]] = None,
        txt_seq_lens: Optional[List[int]] = None,
        guidance: bool = True,  # TODO: this should probably be removed
        attention_kwargs: Optional[Dict[str, Any]] = None,
        return_dict: bool = True,
    ) -> Union[torch.Tensor, Transformer2DModelOutput]:
        """
        The [`QwenTransformer2DModel`] forward method.

        Args:
            hidden_states (`torch.Tensor` of shape `(batch_size, image_sequence_length, in_channels)`):
                Input `hidden_states`.
            encoder_hidden_states (`torch.Tensor` of shape `(batch_size, text_sequence_length, joint_attention_dim)`):
                Conditional embeddings (embeddings computed from the input conditions such as prompts) to use.
            encoder_hidden_states_mask (`torch.Tensor` of shape `(batch_size, text_sequence_length)`):
                Mask of the input conditions.
            timestep ( `torch.LongTensor`):
                Used to indicate denoising step.
            attention_kwargs (`dict`, *optional*):
                A kwargs dictionary that if specified is passed along to the `AttentionProcessor` as defined under
                `self.processor` in
                [diffusers.models.attention_processor](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py).
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~models.transformer_2d.Transformer2DModelOutput`] instead of a plain
                tuple.

        Returns:
            If `return_dict` is True, an [`~models.transformer_2d.Transformer2DModelOutput`] is returned, otherwise a
            `tuple` where the first element is the sample tensor.
        """
        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0

        if USE_PEFT_BACKEND:
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)
        else:
            if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
                logger.warning(
                    "Passing `scale` via `joint_attention_kwargs` when not using the PEFT backend is ineffective."
                )

        hidden_states = self.img_in(hidden_states)
        timestep = timestep.to(hidden_states.dtype)
        encoder_hidden_states = self.txt_norm(encoder_hidden_states)
        encoder_hidden_states = self.txt_in(encoder_hidden_states)

        # if guidance is not None:
        #     guidance = guidance.to(hidden_states.dtype) * 1000

        temb = (
            self.time_text_embed(timestep, hidden_states)
            # if guidance is None
            # else self.time_text_embed(timestep, guidance, hidden_states)
        )
        if guidance :
            image_rotary_emb = (
                (img_shapes[0], img_shapes[1]),          
                (txt_seq_lens[0], txt_seq_lens[1])       
            )
        else:
            image_rotary_emb = self.pos_embed(img_shapes, txt_seq_lens, device=hidden_states.device)

        for index_block, block in enumerate(self.transformer_blocks):
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                encoder_hidden_states, hidden_states = self._gradient_checkpointing_func(
                    block,
                    hidden_states,
                    encoder_hidden_states,
                    encoder_hidden_states_mask,
                    temb,
                    image_rotary_emb,
                )

            else:
                encoder_hidden_states, hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_hidden_states_mask=encoder_hidden_states_mask,
                    temb=temb,
                    image_rotary_emb=image_rotary_emb,
                    joint_attention_kwargs=attention_kwargs,
                )

        # Use only the image part (hidden_states) from the dual-stream blocks
        hidden_states = self.norm_out(hidden_states, temb)
        output = self.proj_out(hidden_states)

        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)

def monkey_patch_qwen_rope():
    # 2. 拿到官方模块
    import diffusers.models.transformers.transformer_qwenimage as official_mod

    # 如果已经被 import 过，需要重新加载一下，让补丁生效
    importlib.reload(official_mod)

    # 3. 替换符号
    setattr(official_mod, "QwenEmbedRope",       QwenEmbedRopeReal)
    setattr(official_mod, "apply_rotary_emb_qwen", apply_rotary_emb_qwen)
    setattr(official_mod.QwenImageTransformer2DModel, "forward", forward_patched)
    setattr(official_mod.QwenDoubleStreamAttnProcessor2_0,"__call__", __call__patch)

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
    print(type(model.forward))          # <class 'function'> -> 就是我们提供的 forward_patched
    print(model.forward.__name__)       # forward_patched
