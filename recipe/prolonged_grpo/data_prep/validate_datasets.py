#!/usr/bin/env python3
"""
Validation script for ProRL datasets.
Checks format, structure, and basic statistics of prepared datasets.
"""

import argparse
import os
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Any
import numpy as np


def validate_dataset_format(df: pd.DataFrame, dataset_name: str) -> Dict[str, Any]:
    """Validate that a dataset follows the expected ProRL format"""
    validation_results = {
        "dataset_name": dataset_name,
        "num_examples": len(df),
        "errors": [],
        "warnings": [],
        "stats": {}
    }
    
    # Required columns
    required_columns = ["data_source", "prompt", "ability", "reward_model", "extra_info"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        validation_results["errors"].append(f"Missing required columns: {missing_columns}")
        return validation_results
    
    # Check data types and structure
    for idx, row in df.iterrows():
        if idx >= 10:  # Only check first 10 rows for performance
            break
            
        # Check prompt format
        try:
            prompt = row["prompt"]
            if not isinstance(prompt, list) or not prompt:
                validation_results["errors"].append(f"Row {idx}: prompt must be non-empty list")
            elif not all(isinstance(msg, dict) and "role" in msg and "content" in msg for msg in prompt):
                validation_results["errors"].append(f"Row {idx}: prompt messages must have 'role' and 'content'")
        except Exception as e:
            validation_results["errors"].append(f"Row {idx}: prompt error - {e}")
        
        # Check reward_model format
        try:
            reward_model = row["reward_model"]
            if not isinstance(reward_model, dict):
                validation_results["errors"].append(f"Row {idx}: reward_model must be dict")
            elif "style" not in reward_model:
                validation_results["errors"].append(f"Row {idx}: reward_model missing 'style'")
        except Exception as e:
            validation_results["errors"].append(f"Row {idx}: reward_model error - {e}")
        
        # Check extra_info format
        try:
            extra_info = row["extra_info"]
            if not isinstance(extra_info, dict):
                validation_results["errors"].append(f"Row {idx}: extra_info must be dict")
            elif "split" not in extra_info or "index" not in extra_info:
                validation_results["errors"].append(f"Row {idx}: extra_info missing 'split' or 'index'")
        except Exception as e:
            validation_results["errors"].append(f"Row {idx}: extra_info error - {e}")
    
    # Generate statistics
    if not validation_results["errors"]:
        validation_results["stats"] = {
            "data_sources": df["data_source"].value_counts().to_dict(),
            "abilities": df["ability"].value_counts().to_dict(),
            "splits": df["extra_info"].apply(lambda x: x.get("split", "unknown")).value_counts().to_dict(),
            "avg_prompt_length": df["prompt"].apply(lambda x: len(str(x)) if x else 0).mean(),
            "reward_styles": df["reward_model"].apply(lambda x: x.get("style", "unknown") if isinstance(x, dict) else "unknown").value_counts().to_dict()
        }
    
    return validation_results


def validate_prorl_datasets(data_dir: str) -> Dict[str, Any]:
    """Validate all ProRL datasets in the directory"""
    data_path = Path(data_dir)
    
    # Expected dataset files based on ProRL paper
    expected_datasets = {
        "math/deepscaler-40k.parquet": {"target_size": 40000, "ability": "math"},
        "math/aime-2024.parquet": {"target_size": None, "ability": "math"},
        "code/eurus-24k.parquet": {"target_size": 24000, "ability": "code"},
        "code/codeforces.parquet": {"target_size": None, "ability": "code"},
        "stem/scp-25k.parquet": {"target_size": 25000, "ability": "stem"},
        "stem/gpqa-diamond.parquet": {"target_size": None, "ability": "stem"},
        "logic/reasoning-gym-37k.parquet": {"target_size": 37000, "ability": "logic"},
        "logic/graph-color.parquet": {"target_size": None, "ability": "logic"},
        "instruct/llama-nemotron-10k.parquet": {"target_size": 10000, "ability": "instruction_following"},
        "instruct/ifeval.parquet": {"target_size": None, "ability": "instruction_following"}
    }
    
    all_results = {
        "overall_stats": {},
        "dataset_results": {},
        "summary": {"total_examples": 0, "total_errors": 0, "total_warnings": 0}
    }
    
    found_datasets = []
    missing_datasets = []
    total_training_examples = 0
    
    for dataset_path, expected in expected_datasets.items():
        full_path = data_path / dataset_path
        
        if full_path.exists():
            print(f"✅ Validating {dataset_path}...")
            
            try:
                df = pd.read_parquet(full_path)
                validation_result = validate_dataset_format(df, dataset_path)
                
                # Check target size for training datasets
                if expected["target_size"] and len(df) != expected["target_size"]:
                    validation_result["warnings"].append(
                        f"Expected {expected['target_size']} examples, found {len(df)}"
                    )
                
                # Track training examples (exclude validation sets)
                if "train" in dataset_path or any(train_keyword in dataset_path for train_keyword in ["deepscaler", "eurus", "scp", "reasoning-gym", "llama-nemotron"]):
                    total_training_examples += len(df)
                
                all_results["dataset_results"][dataset_path] = validation_result
                all_results["summary"]["total_examples"] += len(df)
                all_results["summary"]["total_errors"] += len(validation_result["errors"])
                all_results["summary"]["total_warnings"] += len(validation_result["warnings"])
                
                found_datasets.append(dataset_path)
                
            except Exception as e:
                error_result = {
                    "dataset_name": dataset_path,
                    "errors": [f"Failed to load dataset: {e}"],
                    "warnings": [],
                    "num_examples": 0,
                    "stats": {}
                }
                all_results["dataset_results"][dataset_path] = error_result
                all_results["summary"]["total_errors"] += 1
        else:
            missing_datasets.append(dataset_path)
    
    # Overall statistics
    all_results["overall_stats"] = {
        "found_datasets": len(found_datasets),
        "missing_datasets": len(missing_datasets),
        "total_training_examples": total_training_examples,
        "target_training_examples": 136000,  # From ProRL paper
        "coverage_percentage": (total_training_examples / 136000) * 100 if total_training_examples > 0 else 0,
        "missing_dataset_list": missing_datasets
    }
    
    return all_results


def print_validation_summary(results: Dict[str, Any]):
    """Print a human-readable validation summary"""
    print("\n" + "=" * 60)
    print("📊 ProRL Dataset Validation Summary")
    print("=" * 60)
    
    overall = results["overall_stats"]
    summary = results["summary"]
    
    # Overall status
    print(f"📁 Found Datasets: {overall['found_datasets']}/10")
    print(f"📈 Training Examples: {overall['total_training_examples']:,}/{overall['target_training_examples']:,} ({overall['coverage_percentage']:.1f}%)")
    print(f"⚠️  Total Errors: {summary['total_errors']}")
    print(f"🟡 Total Warnings: {summary['total_warnings']}")
    
    # Missing datasets
    if overall["missing_datasets"]:
        print(f"\n❌ Missing Datasets ({len(overall['missing_dataset_list'])}):")
        for missing in overall["missing_dataset_list"]:
            print(f"  - {missing}")
    
    # Dataset-specific results
    print(f"\n📋 Dataset Details:")
    for dataset_name, result in results["dataset_results"].items():
        status = "✅" if not result["errors"] else "❌"
        warnings_text = f" ({len(result['warnings'])} warnings)" if result["warnings"] else ""
        print(f"  {status} {dataset_name}: {result['num_examples']:,} examples{warnings_text}")
        
        # Print errors
        for error in result["errors"]:
            print(f"    ❌ {error}")
        
        # Print warnings
        for warning in result["warnings"]:
            print(f"    🟡 {warning}")
    
    # Domain breakdown
    print(f"\n🎯 Domain Breakdown:")
    domain_stats = {}
    for dataset_name, result in results["dataset_results"].items():
        domain = dataset_name.split("/")[0]
        if domain not in domain_stats:
            domain_stats[domain] = {"examples": 0, "datasets": 0}
        domain_stats[domain]["examples"] += result["num_examples"]
        domain_stats[domain]["datasets"] += 1
    
    for domain, stats in domain_stats.items():
        print(f"  {domain.upper():>10}: {stats['examples']:>6,} examples ({stats['datasets']} datasets)")
    
    # Final verdict
    print(f"\n" + "=" * 60)
    if summary["total_errors"] == 0:
        if overall["coverage_percentage"] >= 90:
            print("🎉 VALIDATION PASSED: Datasets ready for ProRL training!")
        else:
            print("⚠️  VALIDATION WARNING: Datasets available but coverage below 90%")
    else:
        print("❌ VALIDATION FAILED: Critical errors found in datasets")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Validate ProRL datasets")
    parser.add_argument("--data_dir", default="~/data/prorl", help="Data directory to validate")
    parser.add_argument("--output", help="Save validation results to JSON file")
    parser.add_argument("--verbose", action="store_true", help="Show detailed statistics")
    
    args = parser.parse_args()
    
    data_dir = os.path.expanduser(args.data_dir)
    
    if not os.path.exists(data_dir):
        print(f"❌ Data directory not found: {data_dir}")
        print("Run the dataset preparation script first:")
        print("  bash verl/recipe/prolonged_grpo/prepare_datasets.sh")
        return 1
    
    print(f"🔍 Validating ProRL datasets in: {data_dir}")
    
    # Run validation
    results = validate_prorl_datasets(data_dir)
    
    # Print summary
    print_validation_summary(results)
    
    # Save detailed results if requested
    if args.output:
        output_path = os.path.expanduser(args.output)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n📝 Detailed results saved to: {output_path}")
    
    # Print detailed stats if requested
    if args.verbose:
        print(f"\n📊 Detailed Statistics:")
        for dataset_name, result in results["dataset_results"].items():
            if result["stats"]:
                print(f"\n{dataset_name}:")
                for stat_name, stat_value in result["stats"].items():
                    print(f"  {stat_name}: {stat_value}")
    
    # Return appropriate exit code
    return 0 if results["summary"]["total_errors"] == 0 else 1


if __name__ == "__main__":
    exit(main()) 