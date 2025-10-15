"""
Module 6: Create and manage SageMaker Pipeline for continuous model retraining.

This script creates a complete MLOps pipeline that:
1. Processes captured inference data
2. Retrains the model
3. Evaluates the new model
4. Conditionally registers the model if it meets quality thresholds
"""

import argparse
import boto3
from sagemaker import Session, get_execution_role
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TrainingStep
from sagemaker.workflow.parameters import ParameterString
from sagemaker.processing import ScriptProcessor, ProcessingInput, ProcessingOutput
from sagemaker.pytorch import PyTorch
from sagemaker.inputs import TrainingInput
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.functions import JsonGet
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.workflow.step_collections import RegisterModel


def create_retraining_pipeline(
    role: str,
    bucket_name: str,
    region: str = None,
    captured_data_prefix: str = "model-monitor/data-capture",
    training_data_prefix: str = "retraining/data",
    accuracy_threshold: float = 0.85,
):
    """
    Create a complete retraining pipeline.

    Args:
        role: IAM role ARN with necessary permissions
        bucket_name: S3 bucket for data and artifacts
        region: AWS region (defaults to session region)
        captured_data_prefix: S3 prefix for captured data
        training_data_prefix: S3 prefix for processed training data
        accuracy_threshold: Minimum accuracy for model registration

    Returns:
        Pipeline object
    """
    if region is None:
        region = boto3.Session().region_name

    # Pipeline parameters
    input_data_uri = ParameterString(
        name="InputDataUri", default_value=f"s3://{bucket_name}/{captured_data_prefix}"
    )

    model_approval_status = ParameterString(
        name="ModelApprovalStatus", default_value="PendingManualApproval"
    )

    # Step 1: Data Processing
    script_processor = ScriptProcessor(
        role=role,
        image_uri=f"763104351884.dkr.ecr.{region}.amazonaws.com/pytorch-training:2.0.0-cpu-py310",
        instance_type="ml.m5.xlarge",
        instance_count=1,
        base_job_name="vlm-data-processing",
        command=["python3"],
    )

    processing_step = ProcessingStep(
        name="ProcessCapturedData",
        processor=script_processor,
        code="process_captured_data.py",
        inputs=[
            ProcessingInput(
                source=input_data_uri, destination="/opt/ml/processing/input"
            )
        ],
        outputs=[
            ProcessingOutput(
                output_name="training_data",
                source="/opt/ml/processing/output/train",
                destination=f"s3://{bucket_name}/{training_data_prefix}/train",
            ),
            ProcessingOutput(
                output_name="validation_data",
                source="/opt/ml/processing/output/val",
                destination=f"s3://{bucket_name}/{training_data_prefix}/val",
            ),
        ],
    )

    # Step 2: Model Training
    estimator = PyTorch(
        entry_point="train.py",
        source_dir="../module_4",
        role=role,
        framework_version="2.0.0",
        py_version="py310",
        instance_type="ml.g4dn.xlarge",
        instance_count=1,
        hyperparameters={
            "epochs": 5,
            "batch_size": 16,
            "learning_rate": 2e-5,
            "model_name": "google/vit-base-patch16-224",
        },
        base_job_name="vlm-retraining",
    )

    training_step = TrainingStep(
        name="RetrainModel",
        estimator=estimator,
        inputs={
            "training": TrainingInput(
                s3_data=processing_step.properties.ProcessingOutputConfig.Outputs[
                    "training_data"
                ].S3Output.S3Uri,
                content_type="application/x-image",
            ),
            "validation": TrainingInput(
                s3_data=processing_step.properties.ProcessingOutputConfig.Outputs[
                    "validation_data"
                ].S3Output.S3Uri,
                content_type="application/x-image",
            ),
        },
    )

    # Step 3: Model Evaluation
    evaluation_processor = ScriptProcessor(
        role=role,
        image_uri=f"763104351884.dkr.ecr.{region}.amazonaws.com/pytorch-inference:2.0.0-cpu-py310",
        instance_type="ml.m5.xlarge",
        instance_count=1,
        base_job_name="vlm-model-evaluation",
        command=["python3"],
    )

    evaluation_report = PropertyFile(
        name="EvaluationReport", output_name="evaluation", path="evaluation.json"
    )

    evaluation_step = ProcessingStep(
        name="EvaluateModel",
        processor=evaluation_processor,
        code="evaluate_model.py",
        inputs=[
            ProcessingInput(
                source=training_step.properties.ModelArtifacts.S3ModelArtifacts,
                destination="/opt/ml/processing/model",
            ),
            ProcessingInput(
                source=processing_step.properties.ProcessingOutputConfig.Outputs[
                    "validation_data"
                ].S3Output.S3Uri,
                destination="/opt/ml/processing/test",
            ),
        ],
        outputs=[
            ProcessingOutput(
                output_name="evaluation",
                source="/opt/ml/processing/evaluation",
                destination=f"s3://{bucket_name}/retraining/evaluation",
            )
        ],
        property_files=[evaluation_report],
    )

    # Step 4: Model Registration (conditional)
    model_metrics = ModelMetrics(
        model_statistics=MetricsSource(
            s3_uri=f"s3://{bucket_name}/retraining/evaluation/evaluation.json",
            content_type="application/json",
        )
    )

    register_step = RegisterModel(
        name="RegisterModel",
        estimator=estimator,
        model_data=training_step.properties.ModelArtifacts.S3ModelArtifacts,
        content_types=["application/x-image"],
        response_types=["application/json"],
        inference_instances=["ml.g4dn.xlarge"],
        transform_instances=["ml.g4dn.xlarge"],
        model_package_group_name="VLMModelPackageGroup",
        approval_status=model_approval_status,
        model_metrics=model_metrics,
    )

    # Condition: Only register if accuracy >= threshold
    accuracy_condition = ConditionGreaterThanOrEqualTo(
        left=JsonGet(
            step_name=evaluation_step.name,
            property_file=evaluation_report,
            json_path="metrics.accuracy",
        ),
        right=accuracy_threshold,
    )

    condition_step = ConditionStep(
        name="CheckAccuracy",
        conditions=[accuracy_condition],
        if_steps=[register_step],
        else_steps=[],
    )

    # Create pipeline
    pipeline = Pipeline(
        name="VLMRetrainingPipeline",
        parameters=[input_data_uri, model_approval_status],
        steps=[processing_step, training_step, evaluation_step, condition_step],
    )

    return pipeline


def main():
    parser = argparse.ArgumentParser(
        description="Create SageMaker Pipeline for model retraining"
    )
    parser.add_argument(
        "--role-arn", required=True, help="IAM role ARN with necessary permissions"
    )
    parser.add_argument(
        "--bucket", required=True, help="S3 bucket for data and artifacts"
    )
    parser.add_argument(
        "--region", default=None, help="AWS region (default: session region)"
    )
    parser.add_argument(
        "--accuracy-threshold",
        type=float,
        default=0.85,
        help="Minimum accuracy for registration (default: 0.85)",
    )
    parser.add_argument(
        "--create", action="store_true", help="Create/update the pipeline"
    )
    parser.add_argument("--start", action="store_true", help="Start pipeline execution")

    args = parser.parse_args()

    print("=" * 70)
    print("RETRAINING PIPELINE SETUP")
    print("=" * 70)
    print(f"Role: {args.role_arn}")
    print(f"Bucket: {args.bucket}")
    print(f"Region: {args.region or 'default'}")
    print(f"Accuracy threshold: {args.accuracy_threshold}")
    print()

    try:
        # Create pipeline
        pipeline = create_retraining_pipeline(
            role=args.role_arn,
            bucket_name=args.bucket,
            region=args.region,
            accuracy_threshold=args.accuracy_threshold,
        )

        print(f"✅ Pipeline created: {pipeline.name}")
        print(f"   Steps: {len(pipeline.steps)}")
        print(f"   Parameters: {len(pipeline.parameters)}")

        if args.create:
            # Register/update pipeline
            print("\n📤 Uploading pipeline to SageMaker...")
            pipeline.upsert(role_arn=args.role_arn)
            print("✅ Pipeline registered successfully")

        if args.start:
            # Start execution
            print("\n🚀 Starting pipeline execution...")
            execution = pipeline.start()
            print(f"✅ Execution started: {execution.arn}")
            print("\nMonitor execution:")
            print(
                f"   https://console.aws.amazon.com/sagemaker/home?region={args.region or 'us-east-1'}#/pipelines"
            )

        if not args.create and not args.start:
            print("\nPipeline created (not uploaded).")
            print("Use --create to register pipeline in SageMaker")
            print("Use --start to start execution")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise


if __name__ == "__main__":
    main()
