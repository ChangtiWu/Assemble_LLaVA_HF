#!/usr/bin/env python3
"""
LLaVA-1.5-7b模型组装脚本
将Vicuna、CLIP和预训练投影层组装成完整的LLaVA模型
与HF兼容的safetensor格式，可被llamafactory正常加载训练
"""

import os
import json
import shutil
import torch
from pathlib import Path
from safetensors.torch import save_file
from transformers import AutoModel, CLIPVisionModel
from tqdm import tqdm


class LLaVAModelAssembler:
    def __init__(
        self,
        vicuna_path: str,
        clip_path: str,
        projector_path: str,
        reference_path: str,
        output_path: str
    ):
        """
        初始化LLaVA模型组装器

        Args:
            vicuna_path: Vicuna-7b-v1.5 模型路径
            clip_path: CLIP-ViT-Large-Patch14 模型路径
            projector_path: LLaVA预训练投影层路径
            reference_path: 参考LLaVA-1.5-7b-hf模型路径（用于复制配置文件）
            output_path: 输出组装后模型的路径
        """
        self.vicuna_path = vicuna_path
        self.clip_path = clip_path
        self.projector_path = projector_path
        self.reference_path = reference_path
        self.output_path = output_path

        # 创建输出目录
        Path(output_path).mkdir(parents=True, exist_ok=True)

    def load_vicuna_weights(self):
        """加载Vicuna模型权重"""
        print("正在加载Vicuna-7b-v1.5权重...")
        vicuna_weights = {}

        # 读取pytorch_model.bin.index.json获取权重文件列表
        index_file = os.path.join(self.vicuna_path, "pytorch_model.bin.index.json")
        with open(index_file, 'r') as f:
            index_data = json.load(f)

        # 获取所有权重文件
        weight_files = sorted(set(index_data['weight_map'].values()))

        for weight_file in tqdm(weight_files, desc="加载Vicuna权重文件"):
            weight_path = os.path.join(self.vicuna_path, weight_file)
            weights = torch.load(weight_path, map_location='cpu')
            vicuna_weights.update(weights)

        return vicuna_weights

    def load_clip_weights(self):
        """加载CLIP视觉模型权重"""
        print("正在加载CLIP-ViT-Large-Patch14权重...")

        # 直接加载CLIP的safetensors文件
        from safetensors.torch import load_file
        clip_safetensors_path = os.path.join(self.clip_path, "model.safetensors")

        if os.path.exists(clip_safetensors_path):
            clip_weights = load_file(clip_safetensors_path)
        else:
            # 如果没有safetensors，尝试加载pytorch_model.bin
            clip_weights = torch.load(
                os.path.join(self.clip_path, "pytorch_model.bin"),
                map_location='cpu'
            )

        # 只保留vision_model部分，过滤掉text_model和其他部分
        vision_weights = {}
        for key, value in clip_weights.items():
            if key.startswith('vision_model.'):
                vision_weights[key] = value

        return vision_weights

    def load_projector_weights(self):
        """加载多模态投影层权重"""
        print("正在加载多模态投影层权重...")
        projector_path = os.path.join(self.projector_path, "mm_projector.bin")
        projector_weights = torch.load(projector_path, map_location='cpu')
        return projector_weights

    def rename_vicuna_keys(self, vicuna_weights):
        """重命名Vicuna权重的key以匹配LLaVA结构，并扩展词汇表"""
        renamed_weights = {}

        # LLaVA的词汇表大小（包括额外的特殊tokens）
        target_vocab_size = 32064
        original_vocab_size = 32000

        for key, value in vicuna_weights.items():
            # 将所有Vicuna的key添加language_model前缀
            if not key.startswith('language_model.'):
                new_key = f'language_model.{key}'
            else:
                new_key = key

            # 处理需要扩展词汇表的层
            if 'embed_tokens.weight' in key or 'lm_head.weight' in key:
                # 检查是否需要扩展
                if value.shape[0] == original_vocab_size:
                    print(f"  扩展 {key} 从 {original_vocab_size} 到 {target_vocab_size}")

                    # 创建扩展后的权重张量
                    expanded_weight = torch.zeros(
                        target_vocab_size,
                        value.shape[1],
                        dtype=value.dtype
                    )

                    # 复制原始权重
                    expanded_weight[:original_vocab_size] = value

                    # 用原始embedding的平均值初始化新tokens
                    # 这是常见的做法，避免随机初始化导致训练不稳定
                    mean_embedding = value.mean(dim=0, keepdim=True)
                    expanded_weight[original_vocab_size:] = mean_embedding.repeat(
                        target_vocab_size - original_vocab_size, 1
                    )

                    renamed_weights[new_key] = expanded_weight
                else:
                    renamed_weights[new_key] = value
            else:
                renamed_weights[new_key] = value

        return renamed_weights

    def rename_clip_keys(self, clip_weights):
        """重命名CLIP权重的key以匹配LLaVA结构"""
        renamed_weights = {}

        for key, value in clip_weights.items():
            # CLIP的vision_model需要添加vision_tower前缀
            if key.startswith('vision_model.'):
                new_key = f'vision_tower.{key}'
            else:
                new_key = f'vision_tower.vision_model.{key}'

            renamed_weights[new_key] = value

        return renamed_weights

    def rename_projector_keys(self, projector_weights):
        """重命名投影层权重的key以匹配LLaVA结构"""
        renamed_weights = {}
        key_mapping = {
            'model.mm_projector.0.weight': 'multi_modal_projector.linear_1.weight',
            'model.mm_projector.0.bias': 'multi_modal_projector.linear_1.bias',
            'model.mm_projector.2.weight': 'multi_modal_projector.linear_2.weight',
            'model.mm_projector.2.bias': 'multi_modal_projector.linear_2.bias',
        }

        for old_key, new_key in key_mapping.items():
            if old_key in projector_weights:
                renamed_weights[new_key] = projector_weights[old_key]

        return renamed_weights

    def merge_weights(self, vicuna_weights, clip_weights, projector_weights):
        """合并所有权重"""
        print("正在合并所有权重...")
        merged_weights = {}

        # 合并三个部分的权重
        merged_weights.update(vicuna_weights)
        merged_weights.update(clip_weights)
        merged_weights.update(projector_weights)

        return merged_weights

    def split_and_save_weights(self, merged_weights, max_shard_size_gb=5):
        """
        将权重分割成多个safetensors文件并保存

        Args:
            merged_weights: 合并后的所有权重
            max_shard_size_gb: 每个shard的最大大小（GB）
        """
        print("正在保存权重到safetensors格式...")

        max_shard_size = max_shard_size_gb * 1024 * 1024 * 1024  # 转换为字节

        # 计算每个权重的大小
        weight_sizes = {}
        for key, tensor in merged_weights.items():
            # 计算tensor的字节大小
            weight_sizes[key] = tensor.numel() * tensor.element_size()

        # 按照参考模型的顺序排序权重
        sorted_keys = sorted(merged_weights.keys())

        # 分割权重到多个shard
        shards = []
        current_shard = {}
        current_size = 0

        for key in tqdm(sorted_keys, desc="分割权重"):
            tensor = merged_weights[key]
            tensor_size = weight_sizes[key]

            # 如果添加当前tensor会超过最大大小，创建新shard
            if current_size + tensor_size > max_shard_size and current_shard:
                shards.append(current_shard)
                current_shard = {}
                current_size = 0

            current_shard[key] = tensor
            current_size += tensor_size

        # 添加最后一个shard
        if current_shard:
            shards.append(current_shard)

        # 保存每个shard
        num_shards = len(shards)
        weight_map = {}

        for idx, shard in enumerate(shards, 1):
            shard_filename = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
            shard_path = os.path.join(self.output_path, shard_filename)

            print(f"保存 {shard_filename} ({len(shard)} 个权重)...")
            save_file(shard, shard_path)

            # 更新weight_map
            for key in shard.keys():
                weight_map[key] = shard_filename

        # 创建并保存index文件
        total_size = sum(weight_sizes.values())
        index_data = {
            "metadata": {
                "total_size": total_size
            },
            "weight_map": weight_map
        }

        index_path = os.path.join(self.output_path, "model.safetensors.index.json")
        with open(index_path, 'w') as f:
            json.dump(index_data, f, indent=2)

        print(f"权重已保存到 {num_shards} 个shard文件")
        print(f"总大小: {total_size / (1024**3):.2f} GB")

    def copy_config_files(self):
        """从参考模型复制配置文件"""
        print("正在复制配置文件...")

        # 需要复制的文件列表
        config_files = [
            "config.json",
            "generation_config.json",
            "preprocessor_config.json",
            "processor_config.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "tokenizer.model",
            "added_tokens.json",
            "chat_template.json",
            "chat_template.jinja",
        ]

        for filename in config_files:
            src_path = os.path.join(self.reference_path, filename)
            dst_path = os.path.join(self.output_path, filename)

            if os.path.exists(src_path):
                shutil.copy2(src_path, dst_path)
                print(f"  已复制: {filename}")
            else:
                print(f"  跳过（不存在）: {filename}")

    def assemble(self):
        """执行完整的模型组装流程"""
        print("=" * 60)
        print("开始组装LLaVA-1.5-7b模型")
        print("=" * 60)
        print(f"Vicuna路径: {self.vicuna_path}")
        print(f"CLIP路径: {self.clip_path}")
        print(f"投影层路径: {self.projector_path}")
        print(f"参考模型路径: {self.reference_path}")
        print(f"输出路径: {self.output_path}")
        print("=" * 60)

        # 1. 加载所有权重
        vicuna_weights = self.load_vicuna_weights()
        clip_weights = self.load_clip_weights()
        projector_weights = self.load_projector_weights()

        # 2. 重命名权重key
        print("\n正在重命名权重keys...")
        vicuna_weights = self.rename_vicuna_keys(vicuna_weights)
        clip_weights = self.rename_clip_keys(clip_weights)
        projector_weights = self.rename_projector_keys(projector_weights)

        print(f"  Vicuna权重数量: {len(vicuna_weights)}")
        print(f"  CLIP权重数量: {len(clip_weights)}")
        print(f"  投影层权重数量: {len(projector_weights)}")

        # 3. 合并权重
        merged_weights = self.merge_weights(vicuna_weights, clip_weights, projector_weights)
        print(f"\n合并后总权重数量: {len(merged_weights)}")

        # 4. 保存权重
        self.split_and_save_weights(merged_weights)

        # 5. 复制配置文件
        self.copy_config_files()

        print("\n" + "=" * 60)
        print("模型组装完成！")
        print(f"组装后的模型已保存到: {self.output_path}")
        print("=" * 60)
        print("\n可以使用以下方式加载模型：")
        print("```python")
        print("from transformers import LlavaForConditionalGeneration")
        print(f"model = LlavaForConditionalGeneration.from_pretrained('{self.output_path}')")
        print("```")


def main():
    # 配置路径
    VICUNA_PATH = "/data0/share/models/vicuna-7b-v1.5"
    CLIP_PATH = "/data0/share/models/clip-vit-large-patch14-336"  # 使用336分辨率版本
    PROJECTOR_PATH = "/data0/share/models/llava-v1.5-mlp2x-336px-pretrain-vicuna-7b-v1.5"
    REFERENCE_PATH = "/data0/share/models/llava-1.5-7b-hf"
    OUTPUT_PATH = "/data0/share/models/llava-1.5-7b-pretrain"

    # 创建组装器并执行组装
    assembler = LLaVAModelAssembler(
        vicuna_path=VICUNA_PATH,
        clip_path=CLIP_PATH,
        projector_path=PROJECTOR_PATH,
        reference_path=REFERENCE_PATH,
        output_path=OUTPUT_PATH
    )

    assembler.assemble()


if __name__ == "__main__":
    main()
