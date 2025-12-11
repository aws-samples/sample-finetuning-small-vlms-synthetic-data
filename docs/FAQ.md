# Frequently Asked Questions (FAQ)

## General Questions

### Q: What are Small Vision Language Models (VLMs)?
**A:** Small VLMs are compact multimodal AI models that can understand both images and text. They're optimized for efficiency while maintaining strong performance, making them ideal for deployment in resource-constrained environments or cost-sensitive applications.

### Q: Why use synthetic data?
**A:** Synthetic data offers several advantages:
- **Cost-effective**: No need for expensive manual labeling
- **Scalable**: Generate unlimited training examples
- **Controlled**: Create specific scenarios and edge cases
- **Privacy-preserving**: No real-world sensitive data
- **Diverse**: Easily create varied training conditions

### Q: How much will this workshop cost?
**A:** Estimated costs range from $25-75 depending on:
- Instance types selected
- Training duration
- Amount of synthetic data generated
- Region pricing
Always follow cleanup instructions to minimize costs.

## Technical Questions

### Q: Which AWS regions support this workshop?
**A:** The workshop works in most AWS regions that support:
- Amazon SageMaker
- EC2 GPU instances (g4dn family)
- S3 storage

Recommended regions: us-east-1, us-west-2, eu-west-1

### Q: What GPU instances are required?
**A:** 
- **Training**: ml.g4dn.xlarge or ml.p3.2xlarge
- **Synthetic Data Generation**: g4dn.xlarge or better
- **Development**: ml.t3.medium (CPU-only for notebooks)

### Q: Can I use my own dataset instead of synthetic data?
**A:** Yes! The workshop is designed to work with:
- Real-world datasets
- Synthetic datasets
- Hybrid approaches (recommended)

See Module 2 for dataset preparation guidance.

### Q: Which VLM architectures are supported?
**A:** The workshop supports Qwen Vision Language Models including:
- Qwen2.5-VL-3B-Instruct
- Qwen3-VL-4B-Instruct
- Qwen2-VL-7B-Instruct
- CLIP-based models
- LLaVA
- Amazon Nova models
- Custom architectures

### Q: How long does training take?
**A:** Training time varies based on:
- Dataset size: 1,000-10,000+ images
- Model size: Small models (10-100M params)
- Instance type: 30 minutes to 2 hours typically

## Troubleshooting

### Q: I'm getting IAM permission errors. What should I do?
**A:** Ensure your IAM role has these permissions:
- `sagemaker:*`
- `s3:*`
- `ecr:*`
- `cloudwatch:*`

See Module 1 for detailed IAM setup.

### Q: FiftyOne visualization isn't loading. Help?
**A:** Common solutions:
1. Check port 5151 is accessible
2. Restart the FiftyOne session
3. Clear browser cache
4. Use `fo.launch_app(dataset, remote=True)` for remote access

### Q: Training job failed with OOM error. What now?
**A:** Try these solutions:
1. Reduce batch size
2. Use a larger instance type
3. Enable gradient checkpointing
4. Use mixed precision training (FP16)

### Q: How do I reduce costs?
**A:** Cost-saving tips:
- Use spot instances for training
- Stop SageMaker Studio when not in use
- Delete endpoints after testing
- Use smaller instance types for development
- Clean up S3 data regularly

## Data and Models

### Q: Where is my data stored?
**A:** Data is stored in:
- S3 buckets (you control the bucket)
- Local SageMaker Studio storage (temporary)
- FiftyOne database (local or cloud)

### Q: Can I use pre-trained models?
**A:** Yes! The workshop uses transfer learning with pre-trained models from:
- Hugging Face Hub
- SageMaker JumpStart
- Custom model registries

### Q: How do I export my trained model?
**A:** Models are automatically saved to:
- S3 (model artifacts)
- SageMaker Model Registry
- Local storage (for testing)

See Module 5 for deployment options.

### Q: What format should my dataset be in?
**A:** Supported formats:
- COCO format (recommended)
- ImageNet format
- Custom formats (with data loader)
- FiftyOne datasets

## Deployment

### Q: How do I deploy my model to production?
**A:** Module 5 covers:
- SageMaker real-time endpoints
- Batch transform jobs
- Edge deployment options
- Multi-model endpoints

### Q: Can I deploy to edge devices?
**A:** Yes! Options include:
- AWS IoT Greengrass
- SageMaker Edge Manager
- SageMaker Neo for optimization
- ONNX export for cross-platform deployment

### Q: How do I monitor my deployed model?
**A:** Module 6 covers:
- SageMaker Model Monitor
- CloudWatch metrics and alarms
- Data drift detection
- Performance monitoring

## Community and Support

### Q: Where can I get help?
**A:** Resources:
- GitHub Issues (this repository)
- AWS ML Community Forums
- AWS Support (if you have a support plan)
- Stack Overflow (tag: amazon-sagemaker)

### Q: Can I contribute to this workshop?
**A:** Absolutely! See [CONTRIBUTING.md](../CONTRIBUTING.md) for guidelines.

### Q: Are there similar workshops or resources?
**A:** Check out:
- [AWS SageMaker Examples](https://github.com/aws/amazon-sagemaker-examples)
- [AWS ML Blog](https://aws.amazon.com/blogs/machine-learning/)
- [Hugging Face Course](https://huggingface.co/course)

### Q: How do I stay updated?
**A:** 
- Star this repository on GitHub
- Watch for releases and updates
- Follow AWS ML announcements
- Join the AWS ML community

## Still Have Questions?

If your question isn't answered here:
1. Check the [troubleshooting guide](TROUBLESHOOTING.md)
2. Review the [glossary](GLOSSARY.md) for term definitions
3. Check module-specific troubleshooting sections
4. Open an issue on [GitHub Issues](https://github.com/derickgt/finetuning-small-vlms-synthetic-data/issues)

We're here to help! 🚀
