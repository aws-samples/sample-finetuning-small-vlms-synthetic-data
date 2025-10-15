#!/usr/bin/env python3
"""
Cost Calculator for VLM Production Pipeline

Helps decision-makers estimate Total Cost of Ownership (TCO) for different scales.
"""

import argparse
from typing import Dict, Tuple
from dataclasses import dataclass


@dataclass
class CostBreakdown:
    """Cost breakdown for VLM pipeline"""
    labeling: float
    training: float
    deployment: float
    storage: float
    monitoring: float
    total_first_month: float
    total_ongoing_monthly: float


class VLMCostCalculator:
    """Calculate costs for VLM production pipeline"""
    
    # Pricing (as of 2025, us-east-1)
    NOVA_PRO_COST_PER_TOKEN = 0.000003  # $0.003 per 1K tokens
    TOKENS_PER_IMAGE = 250  # Average tokens for image analysis
    
    INSTANCE_COSTS = {
        'ml.g4dn.xlarge': 0.75,      # Training/inference
        'ml.g4dn.2xlarge': 1.50,
        'ml.p4d.24xlarge': 32.77,    # HyperPod
        'ml.m5.xlarge': 0.23,        # Processing/monitoring
        'ml.t3.medium': 0.05         # Studio
    }
    
    S3_STANDARD_COST_PER_GB = 0.023  # per GB per month
    CLOUDWATCH_COST_PER_METRIC = 0.30  # per metric per month
    
    def __init__(self):
        self.results = {}
    
    def calculate_labeling_cost(self, num_images: int) -> float:
        """Calculate auto-labeling cost with Nova Pro"""
        total_tokens = num_images * self.TOKENS_PER_IMAGE
        cost = total_tokens * self.NOVA_PRO_COST_PER_TOKEN
        return cost
    
    def calculate_training_cost(
        self, 
        num_images: int, 
        frequency: str = 'monthly',
        use_hyperpod: bool = False
    ) -> float:
        """Calculate training cost"""
        # Estimate training time based on dataset size
        if use_hyperpod:
            # HyperPod: 4x ml.p4d.24xlarge (32 GPUs)
            hours_per_run = (num_images / 100000) * 0.5  # 30 min per 100K images
            cost_per_hour = self.INSTANCE_COSTS['ml.p4d.24xlarge'] * 4
        else:
            # Single GPU
            hours_per_run = (num_images / 1000) * 0.25  # 15 min per 1K images
            cost_per_hour = self.INSTANCE_COSTS['ml.g4dn.xlarge']
        
        cost_per_run = hours_per_run * cost_per_hour
        
        # Apply spot instance discount (70%)
        cost_per_run *= 0.30
        
        # Calculate monthly cost based on frequency
        freq_multiplier = {
            'daily': 30,
            'weekly': 4,
            'monthly': 1,
            'quarterly': 0.33
        }
        
        monthly_cost = cost_per_run * freq_multiplier.get(frequency, 1)
        return monthly_cost
    
    def calculate_deployment_cost(
        self, 
        num_instances: int = 2,
        instance_type: str = 'ml.g4dn.xlarge',
        hours_per_day: int = 24
    ) -> float:
        """Calculate deployment cost"""
        cost_per_hour = self.INSTANCE_COSTS[instance_type]
        hours_per_month = hours_per_day * 30
        monthly_cost = num_instances * cost_per_hour * hours_per_month
        return monthly_cost
    
    def calculate_storage_cost(self, num_images: int) -> float:
        """Calculate S3 storage cost"""
        # Assume 500KB per image + annotations
        gb_per_image = 0.0005
        total_gb = num_images * gb_per_image
        
        # Add model artifacts (assume 1GB per model, keep 3 versions)
        total_gb += 3
        
        monthly_cost = total_gb * self.S3_STANDARD_COST_PER_GB
        return monthly_cost
    
    def calculate_monitoring_cost(self) -> float:
        """Calculate monitoring cost"""
        # CloudWatch metrics (10 custom metrics)
        metrics_cost = 10 * self.CLOUDWATCH_COST_PER_METRIC
        
        # Model Monitor (runs hourly on ml.m5.xlarge)
        monitor_hours = 24 * 30  # Hourly for a month
        monitor_cost = monitor_hours * self.INSTANCE_COSTS['ml.m5.xlarge']
        
        # Logs (estimate $20/month)
        logs_cost = 20
        
        return metrics_cost + monitor_cost + logs_cost
    
    def calculate_total_cost(
        self,
        num_images: int,
        training_frequency: str = 'monthly',
        deployment_instances: int = 2,
        deployment_hours: int = 24,
        use_hyperpod: bool = False
    ) -> CostBreakdown:
        """Calculate total cost breakdown"""
        
        labeling = self.calculate_labeling_cost(num_images)
        training = self.calculate_training_cost(num_images, training_frequency, use_hyperpod)
        deployment = self.calculate_deployment_cost(deployment_instances, hours_per_day=deployment_hours)
        storage = self.calculate_storage_cost(num_images)
        monitoring = self.calculate_monitoring_cost()
        
        total_first_month = labeling + training + deployment + storage + monitoring
        total_ongoing = training + deployment + storage + monitoring
        
        return CostBreakdown(
            labeling=labeling,
            training=training,
            deployment=deployment,
            storage=storage,
            monitoring=monitoring,
            total_first_month=total_first_month,
            total_ongoing_monthly=total_ongoing
        )
    
    def print_cost_breakdown(self, costs: CostBreakdown, num_images: int, scenario: str = ""):
        """Pretty print cost breakdown"""
        print(f"\n{'='*70}")
        if scenario:
            print(f"💰 COST BREAKDOWN: {scenario}")
        else:
            print(f"💰 COST BREAKDOWN: {num_images:,} Images")
        print(f"{'='*70}")
        
        print(f"\n📊 One-Time Costs:")
        print(f"   Auto-labeling (Nova Pro):        ${costs.labeling:>10,.2f}")
        
        print(f"\n📊 Monthly Recurring Costs:")
        print(f"   Training (retraining):            ${costs.training:>10,.2f}")
        print(f"   Deployment (endpoints):           ${costs.deployment:>10,.2f}")
        print(f"   Storage (S3):                     ${costs.storage:>10,.2f}")
        print(f"   Monitoring (CloudWatch):          ${costs.monitoring:>10,.2f}")
        
        print(f"\n" + "-"*70)
        print(f"   First Month Total:                ${costs.total_first_month:>10,.2f}")
        print(f"   Ongoing Monthly:                  ${costs.total_ongoing_monthly:>10,.2f}")
        print(f"{'='*70}\n")
    
    def compare_scenarios(self):
        """Compare different scale scenarios"""
        scenarios = [
            ("PoC (100 images)", 100, 'monthly', 1, 8, False),
            ("Pilot (1K images)", 1000, 'weekly', 2, 24, False),
            ("Production (10K images)", 10000, 'weekly', 2, 24, False),
            ("Scale (100K images)", 100000, 'weekly', 4, 24, False),
            ("Enterprise (100K + HyperPod)", 100000, 'daily', 4, 24, True),
        ]
        
        print("\n" + "="*70)
        print("📊 SCENARIO COMPARISON")
        print("="*70)
        
        results = []
        for name, images, freq, instances, hours, hyperpod in scenarios:
            costs = self.calculate_total_cost(images, freq, instances, hours, hyperpod)
            results.append((name, costs))
        
        # Print comparison table
        print(f"\n{'Scenario':<30} {'First Month':<15} {'Monthly Ongoing':<15}")
        print("-"*70)
        for name, costs in results:
            print(f"{name:<30} ${costs.total_first_month:>12,.2f}  ${costs.total_ongoing_monthly:>12,.2f}")
        
        print("\n" + "="*70)
    
    def calculate_roi(self, num_images: int, manual_labeling_cost_per_image: float = 0.50):
        """Calculate ROI vs manual labeling"""
        costs = self.calculate_total_cost(num_images)
        
        # Manual labeling cost
        manual_cost = num_images * manual_labeling_cost_per_image
        
        # Savings
        savings = manual_cost - costs.labeling
        roi_percent = (savings / costs.total_first_month) * 100 if costs.total_first_month > 0 else 0
        
        print(f"\n{'='*70}")
        print(f"💡 ROI ANALYSIS: {num_images:,} Images")
        print(f"{'='*70}")
        print(f"\n📊 Labeling Cost Comparison:")
        print(f"   Manual labeling:                  ${manual_cost:>10,.2f}")
        print(f"   Auto-labeling (Nova Pro):         ${costs.labeling:>10,.2f}")
        print(f"   Savings:                          ${savings:>10,.2f}")
        
        print(f"\n📊 Total Cost Analysis:")
        print(f"   First month (with setup):         ${costs.total_first_month:>10,.2f}")
        print(f"   Payback period:                   {costs.total_first_month/savings:.1f} months")
        print(f"   ROI (labeling savings):           {roi_percent:>10,.1f}%")
        print(f"\n{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(
        description='Calculate costs for VLM production pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Calculate cost for 10K images
  python cost_calculator.py --images 10000
  
  # Calculate with weekly retraining
  python cost_calculator.py --images 50000 --frequency weekly
  
  # Calculate with HyperPod for large scale
  python cost_calculator.py --images 100000 --hyperpod
  
  # Compare all scenarios
  python cost_calculator.py --compare
  
  # Calculate ROI
  python cost_calculator.py --images 10000 --roi
        """
    )
    
    parser.add_argument(
        '--images',
        type=int,
        help='Number of images to process'
    )
    
    parser.add_argument(
        '--frequency',
        choices=['daily', 'weekly', 'monthly', 'quarterly'],
        default='monthly',
        help='Training frequency (default: monthly)'
    )
    
    parser.add_argument(
        '--instances',
        type=int,
        default=2,
        help='Number of deployment instances (default: 2)'
    )
    
    parser.add_argument(
        '--hours',
        type=int,
        default=24,
        help='Deployment hours per day (default: 24)'
    )
    
    parser.add_argument(
        '--hyperpod',
        action='store_true',
        help='Use HyperPod for training (100+ GPUs)'
    )
    
    parser.add_argument(
        '--compare',
        action='store_true',
        help='Compare different scenarios'
    )
    
    parser.add_argument(
        '--roi',
        action='store_true',
        help='Calculate ROI vs manual labeling'
    )
    
    args = parser.parse_args()
    
    calculator = VLMCostCalculator()
    
    if args.compare:
        calculator.compare_scenarios()
    elif args.roi and args.images:
        calculator.calculate_roi(args.images)
    elif args.images:
        costs = calculator.calculate_total_cost(
            num_images=args.images,
            training_frequency=args.frequency,
            deployment_instances=args.instances,
            deployment_hours=args.hours,
            use_hyperpod=args.hyperpod
        )
        
        scenario = f"{args.images:,} Images"
        if args.hyperpod:
            scenario += " (HyperPod)"
        
        calculator.print_cost_breakdown(costs, args.images, scenario)
        
        # Show recommendations
        print("💡 Recommendations:")
        if args.images < 1000:
            print("   - Use single GPU training (ml.g4dn.xlarge)")
            print("   - Consider serverless inference for low traffic")
        elif args.images < 50000:
            print("   - Use single GPU with spot instances")
            print("   - Enable auto-scaling for deployment")
        else:
            print("   - Consider HyperPod for faster training")
            print("   - Use multi-instance deployment with auto-scaling")
            print("   - Implement blue/green deployment")
        
        print()
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
