#!/usr/bin/env python
"""
Minimal Qwen VL fine-tuning script (HF-only, with LoRA).

- Default model: Qwen/Qwen2.5-VL-3B-Instruct
  (You can override with e.g. Qwen/Qwen3-VL-4B-Instruct via --model_name)

- Dataset format (JSON array: train.json & val.json):
    [
      {
        "image": "images/000001.jpg",  # relative path from image_root
        "conversations": [
          {"from": "human", "value": "<image>\nDescribe the scene."},
          {"from": "gpt", "value": "A car is driving through an intersection."}
        ]
      }
    ]

- Images are resolved with --image_root:
    full_path = image_root / image

- Loss masking:
    We compute loss ONLY on the assistant answer tokens by:
      1) Building full chat text via apply_chat_template()
      2) Tokenizing assistant answer alone
      3) Assuming the assistant tokens appear as a suffix
      4) Masking everything else to IGNORE_INDEX

Usage example:

    python train_qwen.py \
        --train_file ../../sample-data/qwen_export/train.jsonl \
        --eval_file  ../../sample-data/qwen_export/val.jsonl \
        --image_root ../../sample-data/qwen_export/images \
        --output_dir outputs/qwen2_5_vl_3b_lora \
        --num_train_epochs 1
"""

import os

os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import Dataset

from datasets import load_dataset

import transformers
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    Qwen2_5_VLForConditionalGeneration,
)
from peft import LoraConfig, get_peft_model

from qwen_vl_utils import process_vision_info

IGNORE_INDEX = -100


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description="Qwen VL LoRA fine-tuning (HF-only).")

    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen3-VL-4B-Instruct",
        help="Base Qwen VL model. For Qwen3, use e.g. Qwen/Qwen3-VL-4B-Instruct.",
    )
    parser.add_argument(
        "--train_file",
        type=str,
        required=True,
        help="Path to train.jsonl (or .json).",
    )
    parser.add_argument(
        "--eval_file",
        type=str,
        default=None,
        help="Path to val.jsonl (or .json). Optional.",
    )
    parser.add_argument(
        "--image_root",
        type=str,
        required=True,
        help="Root directory for image paths in JSONL.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/qwen_vl_lora",
        help="Directory to save LoRA adapter and processor.",
    )

    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--num_train_epochs",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-4,
    )
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--save_steps",
        type=int,
        default=500,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--compute_dtype",
        type=str,
        default="fp16",
        choices=["fp16", "bf16"],
        help="Compute dtype for quantization. Use fp16 for T4/V100, bf16 for A100/H100+",
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="flash_attention_2",
        choices=["flash_attention_2", "eager"],
        help="Attention implementation. Use 'eager' if flash-attn is not installed.",
    )

    args = parser.parse_args()

    # Handle S3 paths (for SageMaker compatibility)
    # load_dataset() supports S3 URIs directly, but images need to be downloaded
    def handle_s3_path(path_str: str, is_dir: bool = False) -> str:
        """Handle S3 paths: download if needed, otherwise return resolved local path."""
        if path_str.startswith("s3://"):
            import boto3
            import tempfile
            from urllib.parse import urlparse

            parsed = urlparse(path_str)
            bucket = parsed.netloc
            key = parsed.path.lstrip("/")

            if is_dir:
                # For image directories, download all files to temp directory
                s3 = boto3.client("s3")
                local_dir = tempfile.mkdtemp(prefix="qwen_images_")

                paginator = s3.get_paginator("list_objects_v2")
                for page in paginator.paginate(Bucket=bucket, Prefix=key):
                    if "Contents" in page:
                        for obj in page["Contents"]:
                            # Preserve directory structure
                            relative_key = obj["Key"][len(key) :].lstrip("/")
                            if relative_key:  # Skip empty keys
                                local_path = Path(local_dir) / relative_key
                                local_path.parent.mkdir(parents=True, exist_ok=True)
                                s3.download_file(bucket, obj["Key"], str(local_path))

                print(f"Downloaded {key} from S3 to {local_dir}")
                return local_dir
            else:
                # For JSON files, load_dataset handles S3 directly, so return as-is
                # But if we need local copy, download it
                return path_str  # Let load_dataset handle S3
        else:
            # Local path - resolve normally
            return str(Path(path_str).resolve())

    # Normalize paths
    # JSON files: load_dataset handles S3 directly, so keep S3 URIs
    # Image root: download from S3 if needed (images must be local for PIL)
    if args.train_file.startswith("s3://"):
        # Keep S3 URI - load_dataset handles it
        pass
    else:
        args.train_file = str(Path(args.train_file).resolve())

    if args.eval_file:
        if not args.eval_file.startswith("s3://"):
            args.eval_file = str(Path(args.eval_file).resolve())

    # Image root needs to be local (for PIL image loading)
    args.image_root = handle_s3_path(args.image_root, is_dir=True)
    args.output_dir = str(Path(args.output_dir).resolve())

    return args


# ---------------------------------------------------------------------------
# Dataset wrapper: (image, instruction, answer) -> Qwen messages[]
# ---------------------------------------------------------------------------


class QwenVLDataset(Dataset):
    """
    Dataset for Qwen VL fine-tuning.

    Expects Qwen conversation format:
    {
        "image": "images/001.jpg",  # relative path
        "conversations": [
            {"from": "human", "value": "<image>\nDescribe the scene."},
            {"from": "gpt", "value": "The image shows..."}
        ]
    }

    Converts to Qwen messages format for processing.
    """

    def __init__(self, hf_dataset, image_root: str):
        self.dataset = hf_dataset
        self.image_root = Path(image_root)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx) -> Dict[str, Any]:
        ex = self.dataset[idx]

        # Qwen conversation format: {"image": "path", "conversations": [...]}
        image_rel = ex.get("image")
        if not image_rel:
            raise ValueError(f"Missing 'image' field in sample {idx}")

        conversations = ex.get("conversations", [])
        if not conversations:
            raise ValueError(f"Missing 'conversations' field in sample {idx}")

        # Resolve image path (handle both relative and absolute)
        image_path = Path(image_rel)
        if not image_path.is_absolute():
            image_path = (self.image_root / image_rel).resolve()
        else:
            image_path = image_path.resolve()

        # Convert conversations to Qwen messages format
        messages = []
        assistant_answer = None

        for conv in conversations:
            role = conv.get("from", "").lower()
            value = conv.get("value", "")

            if role == "human":
                # Parse human message: "<image>\n{text}"
                # Extract text after <image> tag
                if "<image>" in value:
                    # Split on <image> tag and get everything after it
                    parts = value.split("<image>", 1)
                    text_content = parts[1].strip() if len(parts) > 1 else ""
                    # Remove leading newline if present
                    if text_content.startswith("\n"):
                        text_content = text_content[1:].strip()
                else:
                    text_content = value.strip()

                # Build user message with image and text
                user_content = [
                    {
                        "type": "image",
                        "image": f"file://{image_path}",
                    }
                ]

                # Add text content if present
                if text_content:
                    user_content.append(
                        {
                            "type": "text",
                            "text": text_content,
                        }
                    )

                messages.append(
                    {
                        "role": "user",
                        "content": user_content,
                    }
                )

            elif role == "gpt" or role == "assistant":
                # Assistant message
                messages.append(
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "text",
                                "text": value,
                            }
                        ],
                    }
                )
                assistant_answer = value  # Keep for label masking

        if not messages:
            raise ValueError(f"No valid messages found in sample {idx}")

        if assistant_answer is None:
            raise ValueError(f"No assistant message found in sample {idx}")

        return {
            "messages": messages,
            "answer": assistant_answer,  # keep raw answer for label masking
        }


# ---------------------------------------------------------------------------
# Data collator: chat template, vision processing, label masking
# ---------------------------------------------------------------------------


@dataclass
class QwenVLDataCollator:
    """
    Collator for Qwen VL:

      - Applies chat template on messages[]
      - Extracts image/video inputs via process_vision_info()
      - Tokenizes with AutoProcessor
      - Builds labels such that loss is only computed on assistant answer tokens.

    Note: Uses processor for vision processing and chat template,
    but tokenizer should match the one used in Trainer (processing_class).
    """

    processor: AutoProcessor
    tokenizer: transformers.PreTrainedTokenizer = (
        None  # Optional: use separate tokenizer if provided
    )

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        messages_batch = [f["messages"] for f in features]
        answers = [f["answer"] for f in features]

        # 1) Build full chat texts
        texts = [
            self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            for messages in messages_batch
        ]

        # 2) Vision info
        image_inputs_batch = []
        video_inputs_batch = []
        has_any_videos = False

        for messages in messages_batch:
            image_inputs, video_inputs = process_vision_info(messages)
            image_inputs_batch.append(image_inputs)
            video_inputs_batch.append(video_inputs)

            # Check if this sample has videos (not None and not empty list)
            if video_inputs is not None:
                if isinstance(video_inputs, (list, tuple)):
                    if len(video_inputs) > 0:
                        has_any_videos = True
                else:
                    # Single video object (not a list)
                    has_any_videos = True

        # 3) Tokenize full input
        processor_kwargs = {
            "text": texts,
            "images": image_inputs_batch,
            "padding": True,
            "truncation": True,
            "return_tensors": "pt",
        }
        # Only include videos parameter if there are actual videos in the batch
        # For image-only datasets (all empty/None), omit videos entirely to avoid processor errors
        if has_any_videos:
            processor_kwargs["videos"] = video_inputs_batch
        # Respect tokenizer's model_max_length if available
        if self.tokenizer and hasattr(self.tokenizer, "model_max_length"):
            processor_kwargs["max_length"] = self.tokenizer.model_max_length
        model_inputs = self.processor(**processor_kwargs)

        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs["attention_mask"]

        # 4) Label masking (improved: find last occurrence instead of exact suffix match):
        #    For each example:
        #      - tokenize the assistant answer alone
        #      - find the last occurrence of answer IDs in the full sequence
        #      - supervise only that span (tolerates trailing eos/special tokens)
        #      - fallback: supervise final non-padding segment if no match found
        labels = torch.full_like(input_ids, IGNORE_INDEX)

        # Use separate tokenizer if provided, otherwise use processor.tokenizer
        tokenizer_to_use = (
            self.tokenizer if self.tokenizer is not None else self.processor.tokenizer
        )

        for i, answer in enumerate(answers):
            # Tokenize assistant answer alone (no special tokens)
            ans_ids = tokenizer_to_use(
                answer,
                add_special_tokens=False,
            )["input_ids"]

            full_ids = input_ids[i].tolist()
            ans_len = len(ans_ids)

            if ans_len == 0:
                continue

            # Find the last occurrence of ans_ids in full_ids (more robust than exact suffix match)
            start = -1
            for s in range(len(full_ids) - ans_len, -1, -1):
                if full_ids[s : s + ans_len] == ans_ids:
                    start = s
                    break

            if start != -1:
                # Found match: supervise only that span
                labels[i, start : start + ans_len] = torch.tensor(
                    ans_ids, dtype=torch.long
                )
            else:
                # Fallback: supervise only the final non-padding segment
                # (avoids training model to clone user prompt)
                valid = attention_mask[i] == 1
                if valid.any():
                    valid_indices = torch.where(valid)[0]
                    if len(valid_indices) > 0:
                        # Supervise last 25% of valid tokens as conservative fallback
                        first = valid_indices[0].item()
                        last = valid_indices[-1].item()
                        fallback_start = max(first, last - (last - first) // 4)
                        labels[i, fallback_start : last + 1] = input_ids[
                            i, fallback_start : last + 1
                        ]

        model_inputs["labels"] = labels
        return model_inputs


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # 1) 4-bit quantization config (QLoRA-style)
    # Use fp16 for T4/V100, bf16 for A100/H100+
    compute_dtype = torch.float16 if args.compute_dtype == "fp16" else torch.bfloat16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

    # 2) Processor + model (with model type detection)
    # Official code loads processor separately from model
    processor = AutoProcessor.from_pretrained(args.model_name)

    # Detect model type and load appropriate class (matching official code)
    model_name_lower = args.model_name.lower()
    if (
        "qwen3" in model_name_lower
        and "a" in Path(args.model_name.rstrip("/")).name.lower()
    ):
        from transformers import Qwen3VLMoeForConditionalGeneration

        model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
            args.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            attn_implementation=args.attn_implementation,
            dtype=compute_dtype,
        )
    elif "qwen3" in model_name_lower:
        from transformers import Qwen3VLForConditionalGeneration

        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            attn_implementation=args.attn_implementation,
            dtype=compute_dtype,
        )
    elif "qwen2.5" in model_name_lower:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            attn_implementation=args.attn_implementation,
            dtype=compute_dtype,
        )
    else:
        from transformers import Qwen2VLForConditionalGeneration

        model = Qwen2VLForConditionalGeneration.from_pretrained(
            args.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            attn_implementation=args.attn_implementation,
            dtype=compute_dtype,
        )

    # Official code sets use_cache = False before training
    model.config.use_cache = False

    # 3) LoRA configuration (matching official Qwen implementation)
    # Official code uses only attention layers: ["q_proj", "k_proj", "v_proj", "o_proj"]
    lora_config = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Verify LoRA parameters are trainable (should be automatic with get_peft_model)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable_params:,}")

    # Enable gradient checkpointing AFTER LoRA is applied (saves VRAM)
    # Note: We also enable it via TrainingArguments, but enabling here ensures it's set up correctly
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    # Enable input requires_grad for gradient checkpointing with LoRA
    # This is required for gradient checkpointing to work with PEFT models
    # (matches official Qwen code pattern)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    else:
        # Fallback: register forward hook to enable input requires_grad
        def make_inputs_require_grad(module, input, output):
            output.requires_grad_(True)

        model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    # Official code loads tokenizer separately (not from processor)
    # This is important because Trainer uses processing_class=tokenizer
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model_name,
        model_max_length=4096,  # Default, can be made configurable
        padding_side="right",
        use_fast=False,  # Official uses use_fast=False
    )

    # Set pad_token if not present (aligns with Qwen scripts)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 4) Load datasets
    # load_dataset("json") handles both JSON array files and JSONL files automatically
    train_raw = load_dataset("json", data_files=args.train_file, split="train")
    train_ds = QwenVLDataset(train_raw, args.image_root)

    eval_ds = None
    if args.eval_file:
        eval_raw = load_dataset("json", data_files=args.eval_file, split="train")
        eval_ds = QwenVLDataset(eval_raw, args.image_root)

    # 5) TrainingArguments – use only broadly-supported args
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_strategy="steps" if args.eval_file else "no",
        eval_steps=args.save_steps if args.eval_file else None,
        bf16=(
            args.compute_dtype == "bf16"
        ),  # Use bf16 only if compute_dtype is bf16 (for A100/H100+)
        fp16=(args.compute_dtype == "fp16"),  # Use fp16 for T4/V100
        remove_unused_columns=False,
        report_to=["none"],
        seed=args.seed,
    )

    # Pass tokenizer to collator to ensure consistency with Trainer's processing_class
    data_collator = QwenVLDataCollator(processor=processor, tokenizer=tokenizer)

    # 6) HF Trainer (matching official: use processing_class with separate tokenizer)
    # Official code: Trainer(model=model, processing_class=tokenizer, args=training_args, **data_module)
    # Note: Official uses a separate tokenizer, not processor.tokenizer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds if args.eval_file else None,
        data_collator=data_collator,
        processing_class=tokenizer,  # Official uses separate tokenizer, not processor.tokenizer
    )

    trainer.train()

    # 7) Save LoRA adapter + processor
    # Official code sets use_cache = True before saving
    model.config.use_cache = True

    # Official code uses safe_save_model_for_hf_trainer for better compatibility
    # For simplicity, we use standard save, but you can add the safe_save if needed
    trainer.model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
