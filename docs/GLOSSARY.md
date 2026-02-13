# Glossary

A comprehensive guide to terms and concepts used in this workshop.

---

## A

**Amazon Bedrock**  
AWS service that provides access to foundation models through a unified API. Used in this workshop to access Amazon Nova Pro for auto-labeling.

**Amazon Nova Pro**  
A multimodal foundation model from AWS that can analyze images and generate text descriptions. Used for automatic image labeling.

**Amazon SageMaker**  
AWS's machine learning platform that provides managed infrastructure for training and deploying ML models.

**Auto-labeling**  
The process of automatically generating labels for images using foundation models, reducing the need for manual annotation.

**AWS CLI**  
Command-line interface for interacting with AWS services. Used throughout the workshop for setup and configuration.

---

## B

**Batch Size**  
The number of training samples processed together in one iteration. Larger batches use more memory but can train faster.

**Bedrock Runtime**  
The AWS service component that handles inference requests to foundation models.

---

## C

**Checkpoint**  
A saved snapshot of a model during training. Allows resuming training if interrupted and keeps the best-performing model.

**COCO Format**  
Common Objects in Context - a popular dataset format for computer vision that includes images and annotations in JSON format.

**CloudWatch**  
AWS monitoring service that collects logs and metrics from AWS resources.

---

## D

**Data Drift**  
When the statistical properties of input data change over time, potentially degrading model performance.

**Dataset Curation**  
The process of selecting, organizing, and preparing data for machine learning training.

---

## E

**Early Stopping**  
A training technique that stops training when validation performance stops improving, preventing overfitting.

**Endpoint**  
A deployed model that can receive inference requests. In SageMaker, endpoints provide real-time predictions.

**Epoch**  
One complete pass through the entire training dataset.

---

## F

**Feature Extractor**  
A component that preprocesses images into a format suitable for model input (e.g., resizing, normalization).

**FiftyOne**  
An open-source tool from Voxel51 for dataset visualization, curation, and quality control.

**Fine-tuning**  
The process of taking a pre-trained model and training it further on a specific task or dataset.

**Foundation Model**  
A large pre-trained model that can be adapted to various downstream tasks. Examples: GPT, Claude, Nova Pro.

---

## G

**GPU (Graphics Processing Unit)**  
Specialized hardware for parallel computation, essential for efficient deep learning training.

**Ground Truth**  
The correct, verified labels for training data. Used to train and evaluate model performance.

---

## H

**Hugging Face**  
A platform and library for sharing and using pre-trained models, particularly for NLP and vision tasks.

**Hyperparameter**  
A configuration setting for training (e.g., learning rate, batch size) that isn't learned from data.

---

## I

**IAM (Identity and Access Management)**  
AWS service for managing permissions and access to AWS resources.

**Inference**  
The process of using a trained model to make predictions on new data.

**Instance Type**  
The specification of compute resources (CPU, GPU, memory) for AWS services like SageMaker or EC2.

---

## L

**Learning Rate**  
A hyperparameter that controls how much the model weights are updated during training. Too high causes instability, too low causes slow training.

**Lifecycle Policy**  
S3 configuration that automatically transitions or deletes objects based on age, helping manage storage costs.

**Loss Function**  
A metric that measures how wrong the model's predictions are. Training aims to minimize this value.

---

## M

**Manifest File**  
A JSON or JSONL file that lists training data locations and labels, used by SageMaker for training.

**Mixed Precision Training**  
Using both 16-bit and 32-bit floating-point numbers during training to reduce memory usage and increase speed.

**Model Monitor**  
SageMaker feature that tracks model performance and data quality in production.

**Multimodal Model**  
A model that can process multiple types of input (e.g., text and images) like Vision Language Models.

---

## N

**Nova Pro**  
Amazon's multimodal foundation model capable of understanding both images and text.

---

## O

**Cosmos-Drive-Dreams**  
NVIDIA's autonomous vehicle dataset and synthetic data generation toolkit, used in this workshop for downloading real-world AV data and generating synthetic training data.

**Optimizer**  
An algorithm that updates model weights during training. Common examples: Adam, SGD, AdamW.

---

## P

**Physical AI**  
AI systems that interact with the physical world, often using computer vision and robotics.

**PyTorch**  
An open-source deep learning framework used in this workshop for model training.

**PyTorch Lightning**  
A high-level wrapper for PyTorch that reduces boilerplate code and adds useful features.

---

## R

**Cosmos-Transfer1**  
NVIDIA's world-to-world transfer model for generating realistic synthetic video from multimodal conditional inputs (HDMap, LiDAR, etc.). Used in Cosmos-Drive-Dreams for synthetic data generation.

---

## S

**S3 (Simple Storage Service)**  
AWS object storage service used to store training data, models, and artifacts.

**SageMaker Studio**  
An integrated development environment for machine learning on AWS.

**Small VLM**  
Vision Language Models with fewer parameters (typically <1B), optimized for efficiency while maintaining good performance.

**Spot Instances**  
AWS compute capacity offered at reduced prices (up to 90% off) with the trade-off that they can be interrupted.

**Synthetic Data**  
Artificially generated data (e.g., from 3D simulations) used to augment or replace real-world data.

---

## T

**Tokens**  
Units of text or image data processed by foundation models. Costs are typically calculated per token.

**Training Job**  
A SageMaker task that trains a model on specified data with given hyperparameters.

**Transfer Learning**  
Using a model pre-trained on one task as a starting point for a different but related task.

---

## V

**Validation Set**  
A subset of data used to evaluate model performance during training, separate from training and test sets.

**Vision Language Model (VLM)**  
A type of AI model that can understand and reason about both images and text.

**Qwen VL (Qwen Vision Language Model)**  
A family of vision-language models from Alibaba Cloud that can understand images and generate text responses. Supports multimodal conversations with images and text, fine-tuned with LoRA for efficient adaptation.

**VQA (Visual Question Answering)**  
A task where models answer questions about images, combining computer vision and natural language processing.

---

## W

**Warmup Steps**  
Initial training steps where the learning rate gradually increases, helping stabilize early training.

**Workshop**  
A hands-on learning experience where participants build something while learning concepts.

---

## Acronyms

- **AI** - Artificial Intelligence
- **API** - Application Programming Interface
- **ARN** - Amazon Resource Name
- **AWS** - Amazon Web Services
- **CLI** - Command Line Interface
- **COCO** - Common Objects in Context
- **CPU** - Central Processing Unit
- **CSV** - Comma-Separated Values
- **ECR** - Elastic Container Registry
- **GPU** - Graphics Processing Unit
- **IAM** - Identity and Access Management
- **JSON** - JavaScript Object Notation
- **ML** - Machine Learning
- **NLP** - Natural Language Processing
- **S3** - Simple Storage Service
- **SDK** - Software Development Kit
- **USD** - Universal Scene Description (3D file format)
- **VLM** - Vision Language Model
- **VPC** - Virtual Private Cloud
- **VQA** - Visual Question Answering

---

## Common Concepts

### Training vs Inference
- **Training:** Teaching a model by showing it examples
- **Inference:** Using a trained model to make predictions

### Overfitting vs Underfitting
- **Overfitting:** Model memorizes training data but performs poorly on new data
- **Underfitting:** Model is too simple to capture patterns in the data

### Supervised vs Unsupervised Learning
- **Supervised:** Learning from labeled data (what we do in this workshop)
- **Unsupervised:** Finding patterns in unlabeled data

### Batch vs Real-time Inference
- **Batch:** Processing many predictions at once (cheaper, slower)
- **Real-time:** Processing predictions immediately (more expensive, faster)

---

## Related Resources

- [AWS Glossary](https://docs.aws.amazon.com/general/latest/gr/glos-chap.html)
- [Machine Learning Glossary](https://developers.google.com/machine-learning/glossary)

---

**Note:** This glossary covers terms specific to this workshop. For general ML or AWS terms, refer to the official documentation linked above.
