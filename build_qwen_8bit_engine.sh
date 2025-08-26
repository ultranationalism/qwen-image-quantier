#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

export HF_ENDPOINT=https://hf-mirror.com
export HF_HONE=/root/autodl-tmp
export MODELSCOPE_CACHE=/root/autodl-tmp
export TRITON_CACHE_DIR=/root/autodl-tmp/.triton
# 设置 Triton 缓存目录
export TRITON_CACHE_DIR=/root/autodl-tmp/.triton

# 设置 PyTorch 缓存目录
export TORCH_HOME=/root/autodl-tmp/.torch

# 设置 Hugging Face 缓存目录
export HF_HOME=/root/autodl-tmp/.huggingface

# 设置一般的缓存目录
export XDG_CACHE_HOME=/root/autodl-tmp/.cache

# 设置 Python 临时文件目录
export TMPDIR=/root/autodl-tmp/tmp

# 设置 ONNX 临时目录（如果需要）
export ONNX_TEMP_DIR=/root/autodl-tmp/onnx_temp

set -e
set -x

# Default format
format="int8"

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    key="$1"
    case $key in
        --format)
            format="$2"
            shift
            shift
            ;;
        *)  # Unknown option
            echo "Unknown option: $key"
            exit 1
            ;;
    esac
done

# Check if the format is valid
if [[ "$format" != "int8" && "$format" != "fp8" ]]; then
    echo "Invalid format. Please choose either 'int8' or 'fp8'."
    exit 1
fi

# Move to the diffusers directory
echo "current folder at $PWD"

# Configurations for quantization
model="qwen-image"
quant_level=3


cleaned_m="${model//\//-}"
curt_exp="/root/autodl-tmp/${cleaned_m}_${quant_level}_${format}"
echo "=====>Processing $curt_exp"
if [ "$format" == "fp8" ]; then
    python quantize.py --model "$model" --format "$format" --batch-size 2 --calib-size 128 --quant-level 3.0 --n-steps 20 --quantized-torch-ckpt-save-path "$curt_exp".pt --collect-method default --onnx-dir "$curt_exp".onnx
else
    python quantize.py --model "$model" --format "$format" --batch-size 2 --calib-size 32 --collect-method "min-max" --percentile 1.0 --alpha 0.5 --quant-level "$quant_level" --n-steps 25 --quantized-torch-ckpt-save-path "$curt_exp".pt --onnx-dir "$curt_exp".onnx --quant-algo "smoothquant" --model-dtype BFloat16 --trt-high-precision-dtype BFloat16 --restore-from "$curt_exp".pt
fi

echo "=====>Exported to ONNX model."
