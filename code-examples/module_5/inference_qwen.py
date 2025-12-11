"""
Module 5: Model Deployment - Inference Script for Qwen VL Models

Supports:
- Qwen3-VL-4B-Instruct (default)
- Qwen3-VL-MoE variants
- Qwen2.5-VL models
- Qwen2-VL models (legacy)
"""

import torch
from transformers import AutoProcessor, AutoConfig
from pathlib import Path
from PIL import Image
import io
import json


def _detect_model_type(model_dir):
    """
    Detect Qwen model type from saved model directory.
    
    Args:
        model_dir: Directory containing model artifacts
        
    Returns:
        Model class to use
    """
    # Try to load config to detect model type
    try:
        config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
        model_type = config.model_type.lower()
        
        # Check if it's a Qwen3 model (including MoE variants)
        if "qwen3" in model_type:
            # Check for MoE variant (has 'a' in model name typically, or architecture)
            config_dict = config.to_dict()
            if "architectures" in config_dict:
                arch = config_dict["architectures"][0].lower()
                if "moe" in arch or "qwen3vlmoe" in arch:
                    from transformers import Qwen3VLMoeForConditionalGeneration
                    return Qwen3VLMoeForConditionalGeneration, "Qwen3-VL-MoE"
            from transformers import Qwen3VLForConditionalGeneration
            return Qwen3VLForConditionalGeneration, "Qwen3-VL"
        
        # Check for Qwen2.5
        elif "qwen2.5" in model_type or "qwen2_5" in model_type:
            from transformers import Qwen2_5_VLForConditionalGeneration
            return Qwen2_5_VLForConditionalGeneration, "Qwen2.5-VL"
        
        # Fallback to Qwen2
        else:
            from transformers import Qwen2VLForConditionalGeneration
            return Qwen2VLForConditionalGeneration, "Qwen2-VL"
            
    except Exception as e:
        # If config loading fails, try to infer from directory name or default to Qwen3
        print(f"Warning: Could not detect model type from config: {e}")
        print("Defaulting to Qwen3-VL. If this fails, check your model directory.")
        from transformers import Qwen3VLForConditionalGeneration
        return Qwen3VLForConditionalGeneration, "Qwen3-VL"


def model_fn(model_dir):
    """
    Load Qwen VL model and processor.
    Auto-detects model type (Qwen3, Qwen2.5, Qwen2) from saved artifacts.

    Args:
        model_dir: Directory containing model artifacts (LoRA adapter + processor)

    Returns:
        Tuple of (model, processor) - matches VIT inference.py pattern
    """
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    
    # Detect model type
    model_class, model_type = _detect_model_type(model_dir)
    
    # Determine dtype (use bfloat16 for better compatibility with Qwen3)
    compute_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    
    # Load base model and apply LoRA adapter if present
    # Note: Using dtype instead of torch_dtype (deprecated)
    model = model_class.from_pretrained(
        model_dir,
        device_map="auto",
        dtype=compute_dtype,
        trust_remote_code=True,
    )
    
    model.eval()
    
    # Store model_type in model for later use (similar to how VIT stores processor)
    model._model_type = model_type
    
    return model, processor


def input_fn(request_body, request_content_type):
    """
    Deserialize input data.
    Supports both image-only and image+prompt formats.

    Args:
        request_body: Raw request body
        request_content_type: Content type of request

    Returns:
        PIL Image or dict with 'image' and optional 'prompt'
    """
    if request_content_type == "application/x-image":
        # Image only, use default prompt
        return Image.open(io.BytesIO(request_body))
    elif request_content_type == "application/json":
        data = json.loads(request_body)
        
        # Handle image as hex string
        if "image" in data:
            image_bytes = bytes.fromhex(data["image"])
            image = Image.open(io.BytesIO(image_bytes))
        else:
            raise ValueError("JSON payload must contain 'image' field")
        
        # Return dict with image and optional prompt
        result = {"image": image}
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        
        return result
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")


def predict_fn(input_object, model):
    """
    Run inference on input image with text prompt.
    Matches VIT inference.py signature pattern (no optional parameters).

    Args:
        input_object: PIL Image or dict with 'image' and optional 'prompt'
        model: Tuple of (model, processor) - matches VIT pattern

    Returns:
        Generated text response (string)
    """
    model, processor = model
    
    # Default prompt
    default_prompt = "Describe this image."
    
    # Handle dict input (for prompts) or just image
    if isinstance(input_object, dict):
        image = input_object.get("image", input_object)
        prompt = input_object.get("prompt", default_prompt)
    else:
        image = input_object
        prompt = default_prompt

    # Prepare messages in Qwen format
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt}
            ]
        }
    ]

    # Process inputs
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = [], []
    
    # Extract images from messages
    from qwen_vl_utils import process_vision_info
    image_inputs, video_inputs = process_vision_info(messages)
    
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs if video_inputs else None,
        padding=True,
        return_tensors="pt"
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Generate
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=512)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]
        
    response = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]

    return response


def output_fn(prediction, response_content_type):
    """
    Serialize predictions.
    Matches VIT inference.py pattern.

    Args:
        prediction: Generated text response (string)
        response_content_type: Desired response content type

    Returns:
        Serialized predictions
    """
    if response_content_type == "application/json":
        response_payload = {
            "response": prediction
        }
        return json.dumps(response_payload)
    elif response_content_type == "text/plain":
        return prediction
    else:
        raise ValueError(f"Unsupported response content type: {response_content_type}")
