"""
Module 5: Model Deployment - Inference Script
"""

import torch
from transformers import AutoModelForImageClassification, AutoFeatureExtractor
from PIL import Image
import io
import json

def model_fn(model_dir):
    """
    Load model and feature extractor.
    
    Args:
        model_dir: Directory containing model artifacts
    
    Returns:
        Tuple of (model, feature_extractor)
    """
    model = AutoModelForImageClassification.from_pretrained(model_dir)
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_dir)
    
    model.eval()
    
    return model, feature_extractor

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

def predict_fn(input_object, model):
    """
    Run inference on input.
    
    Args:
        input_object: PIL Image
        model: Tuple of (model, feature_extractor)
    
    Returns:
        Model predictions
    """
    model, feature_extractor = model
    
    # Preprocess
    inputs = feature_extractor(input_object, return_tensors="pt")
    
    # Inference
    with torch.no_grad():
        outputs = model(**inputs)
    
    return outputs.logits

def output_fn(prediction, response_content_type):
    """
    Serialize predictions.
    
    Args:
        prediction: Model output
        response_content_type: Desired response content type
    
    Returns:
        Serialized predictions
    """
    if response_content_type == "application/json":
        # Apply softmax and convert to probabilities
        probs = torch.nn.functional.softmax(prediction, dim=1)
        
        return json.dumps({
            "predictions": probs.tolist(),
            "predicted_class": int(torch.argmax(probs, dim=1))
        })
    else:
        raise ValueError(f"Unsupported response content type: {response_content_type}")
