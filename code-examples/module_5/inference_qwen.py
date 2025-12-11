"""
Module 5: Model Deployment - Inference Script for Qwen VL Models
"""

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from PIL import Image
import io
import json


def model_fn(model_dir):
    """
    Load Qwen VL model and processor.

    Args:
        model_dir: Directory containing model artifacts (LoRA adapter + processor)

    Returns:
        Tuple of (model, processor)
    """
    processor = AutoProcessor.from_pretrained(model_dir)
    
    # Load base model and apply LoRA adapter if present
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_dir,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    
    model.eval()

    return model, processor


def input_fn(request_body, request_content_type):
    """
    Deserialize input data.

    Args:
        request_body: Raw request body
        request_content_type: Content type of request

    Returns:
        PIL Image
    """
    if request_content_type == "application/x-image":
        return Image.open(io.BytesIO(request_body))
    elif request_content_type == "application/json":
        data = json.loads(request_body)
        image_bytes = bytes.fromhex(data["image"])
        return Image.open(io.BytesIO(image_bytes))
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")


def predict_fn(input_object, model, prompt="Describe this image."):
    """
    Run inference on input image with text prompt.

    Args:
        input_object: PIL Image or dict with 'image' and optional 'prompt'
        model: Tuple of (model, processor)

    Returns:
        Generated text response
    """
    model, processor = model
    
    # Handle dict input (for prompts) or just image
    if isinstance(input_object, dict):
        image = input_object.get("image", input_object)
        prompt = input_object.get("prompt", prompt)
    else:
        image = input_object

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

    Args:
        prediction: Generated text response (string)
        response_content_type: Desired response content type

    Returns:
        Serialized predictions
    """
    if response_content_type == "application/json":
        response_payload = {
            "response": prediction,
            "model": "Qwen2.5-VL"
        }
        return json.dumps(response_payload)
    elif response_content_type == "text/plain":
        return prediction
    else:
        raise ValueError(f"Unsupported response content type: {response_content_type}")
