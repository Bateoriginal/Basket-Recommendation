#!/usr/bin/env python3
"""
Main entry point for the Unified Basket Prediction Pipeline.

This script provides a single interface for training, testing, and inference
across all model variants (MITGNN, GRNN, TGN) using YAML configuration.

Usage:
    python3 run.py --config configs/experiment.yaml
    python3 run.py --config configs/experiment.yaml --mode test
    python3 run.py --config configs/experiment.yaml --mode inference --user-id 42
"""

import argparse
import sys
import logging
from pathlib import Path
from typing import Optional

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from utils import (
    load_config, 
    setup_logging, 
    get_logger,
    ensure_reproducibility,
    get_device,
    log_system_info
)
from data import MITGNNDataModule, GRNNDataModule, TGNDataModule
from trainer import UnifiedTrainer
from evaluator import UnifiedEvaluator
from inference import METHODS, NextPurchasePredictor


logger = get_logger(__name__)


def parse_arguments() -> argparse.Namespace:
    """
    Parse command line arguments.
    
    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description="Unified Basket Prediction Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file"
    )
    
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "test", "inference"],
        default="train",
        help="Pipeline mode: train, test, or inference"
    )
    
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory from config"
    )
    
    parser.add_argument(
        "--device", 
        type=str,
        default=None,
        help="Override device from config (cpu, cuda, auto)"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    parser.add_argument(
        "--dry-run",
        action="store_true", 
        help="Perform a dry run without actual training"
    )
    
    # Options for --mode inference
    parser.add_argument("--user-id", type=int, default=None,
                        help="Inference: customer index; leave out for a new customer")
    parser.add_argument("--top-k", type=int, default=10,
                        help="Inference: number of items to recommend")
    parser.add_argument("--cart", type=int, nargs="*", default=[],
                        help="Inference: item IDs already in the cart, left out of the results")
    parser.add_argument("--new-items-only", action="store_true",
                        help="Inference: leave out items the customer bought before")
    parser.add_argument("--method", choices=METHODS, default="model",
                        help="Inference: how to rank items")
    parser.add_argument("--compare-baselines", action="store_true",
                        help="Inference: compare the model with simple baselines on held-out baskets")
    parser.add_argument("--max-users", type=int, default=None,
                        help="Inference: customers to sample for --compare-baselines (default: all)")
    
    return parser.parse_args()


def create_data_module(config):
    """
    Create appropriate data module based on model variant.
    
    Args:
        config: Configuration object
        
    Returns:
        Data module instance
    """
    variant = config.model.variant.lower()
    
    if variant == "mitgnn":
        return MITGNNDataModule(config)
    elif variant == "grnn":
        return GRNNDataModule(config)
    elif variant == "tgn":
        return TGNDataModule(config)
    elif variant == "graphsage":
        # GraphSAGE uses the same adjacency+dataset pipeline as MITGNN
        return MITGNNDataModule(config)
    else:
        raise ValueError(f"Unknown model variant: {variant}")


def setup_experiment(config, args) -> tuple:
    """
    Set up experiment environment and components.
    
    Args:
        config: Configuration object
        args: Command line arguments
        
    Returns:
        Tuple of (data_module, trainer, evaluator, device)
    """
    # Override config with command line arguments
    if args.output_dir:
        config.paths = config.paths or {}
        config.paths["output_dir"] = args.output_dir
    
    if args.device:
        config.system.device = args.device
    
    if args.verbose:
        config.system.log_level = "DEBUG"
    
    # Set up reproducibility
    ensure_reproducibility(
        seed=config.system.seed,
        deterministic=config.system.deterministic
    )
    
    # Get device (with multi-GPU configuration)
    # device = get_device(config.system.device, config.system.multi_gpu)
    device = get_device(getattr(config.system, "device", "auto"))

    # Log system information
    log_system_info()
    
    # Create data module
    logger.info(f"Creating {config.model.variant.upper()} data module")
    data_module = create_data_module(config)
    data_module.setup()
    data_module.log_statistics()
    
    # Create trainer
    trainer = UnifiedTrainer(config, device)
    
    # Create evaluator
    evaluator = UnifiedEvaluator(config, data_module)
    
    return data_module, trainer, evaluator, device


def run_training(config, data_module, trainer, evaluator, device, args):
    """
    Run training pipeline.
    
    Args:
        config: Configuration object
        data_module: Data module instance
        trainer: Trainer instance
        evaluator: Evaluator instance
        device: Computing device
        args: Command line arguments
    """
    logger.info("=" * 50)
    logger.info("STARTING TRAINING PIPELINE")
    logger.info("=" * 50)
    
    if args.dry_run:
        logger.info("DRY RUN MODE - No actual training will be performed")
        return
    
    # Set up trainer
    trainer.setup(data_module, evaluator)
    
    # Resume from checkpoint if specified
    if args.resume:
        logger.info(f"Resuming training from: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # Start training
    trainer.train()
    
    logger.info("Training completed successfully")


def run_testing(config, data_module, trainer, evaluator, device, args):
    """
    Run testing pipeline.
    
    Args:
        config: Configuration object
        data_module: Data module instance
        trainer: Trainer instance
        evaluator: Evaluator instance
        device: Computing device
        args: Command line arguments
    """
    logger.info("=" * 50)
    logger.info("STARTING TESTING PIPELINE")
    logger.info("=" * 50)
    
    if args.dry_run:
        logger.info("DRY RUN MODE - No actual testing will be performed")
        return
    
    # Load model checkpoint
    checkpoint_path = args.resume
    if not checkpoint_path:
        # Look for latest checkpoint in output directory
        output_dir = Path(config.get_output_directory())
        checkpoint_dir = output_dir / "checkpoints"
        if checkpoint_dir.exists():
            checkpoints = list(checkpoint_dir.glob("*.pth"))
            if checkpoints:
                checkpoint_path = max(checkpoints, key=lambda x: x.stat().st_mtime)
                logger.info(f"Using latest checkpoint: {checkpoint_path}")
    
    if not checkpoint_path:
        raise ValueError("No checkpoint specified and no checkpoints found")
    
    # Set up trainer and load model
    trainer.setup(data_module, evaluator)
    trainer.load_checkpoint(checkpoint_path)
    
    # Run evaluation
    test_metrics = trainer.evaluate(mode="test")
    
    # Log results
    logger.info("=" * 50)
    logger.info("TESTING RESULTS")
    logger.info("=" * 50)
    
    for metric_name, metric_value in test_metrics.items():
        if isinstance(metric_value, dict):
            for k, v in metric_value.items():
                logger.info(f"{metric_name}@{k}: {v:.4f}")
        else:
            logger.info(f"{metric_name}: {metric_value:.4f}")


def run_inference(config, data_module, trainer, evaluator, device, args):
    """
    Run inference pipeline.
    
    Args:
        config: Configuration object
        data_module: Data module instance
        trainer: Trainer instance
        evaluator: Evaluator instance
        device: Computing device
        args: Command line arguments
    """
    logger.info("=" * 50)
    logger.info("STARTING INFERENCE PIPELINE")
    logger.info("=" * 50)
    
    checkpoint_path = args.resume
    if not checkpoint_path:
        checkpoint_dir = Path(config.get_output_directory()) / "checkpoints"
        candidates = [checkpoint_dir / "best_model.pth", checkpoint_dir / "final_model.pth"]
        checkpoint_path = next((p for p in candidates if p.exists()), None)
    if not checkpoint_path:
        raise ValueError("No checkpoint found. Pass one with --resume")
    
    predictor = NextPurchasePredictor.from_checkpoint(config, data_module, checkpoint_path, device)
    
    if args.compare_baselines:
        result = predictor.evaluate(max_users=args.max_users)
        print(f"\nHeld-out next baskets, {result['n_customers']:,} customers (repeat purchases count)")
        print(f"{'method':<10}{'K':>4}{'recall':>10}{'precision':>11}{'hit rate':>10}")
        for method, by_k in result["metrics"].items():
            for k, m in by_k.items():
                print(f"{method:<10}{k:>4}{m['recall']:>10.4f}{m['precision']:>11.4f}{m['hit_rate']:>10.4f}")
        print("\nModel recall minus baseline recall (95% interval)")
        for baseline, by_k in result["model_vs_baselines"].items():
            for k, d in by_k.items():
                verdict = "better" if d["ci_low"] > 0 else "worse" if d["ci_high"] < 0 else "no clear difference"
                print(f"vs {baseline:<8} @{k:<3} {d['recall_diff']:+.4f} "
                      f"[{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]  {verdict}")
        return
    
    if args.user_id is not None and args.user_id not in predictor.user_baskets:
        logger.warning(f"Customer {args.user_id} is not in the training data; treating as a new customer")
    label = "new customer" if args.user_id is None else f"customer {args.user_id}"
    print(f"\nTop {args.top_k} next-purchase items for {label} ({args.method})")
    for r in predictor.recommend(args.user_id, args.top_k, args.cart, not args.new_items_only, args.method):
        seen = f"bought {r['times_bought']}x" if r["times_bought"] else "new"
        print(f"{r['rank']:>3}. {r['item_name']} (id {r['item_id']}, {seen})")


def main():
    """Main entry point."""
    # Parse arguments
    args = parse_arguments()
    
    try:
        # Load configuration
        config = load_config(args.config)
        
        # Set up logging
        experiment_name = f"{config.model.variant}_{config.data.dataset}"
        setup_logging(
            log_level=config.system.log_level,
            log_to_file=config.system.log_to_file,
            log_dir=config.system.log_dir,
            experiment_name=experiment_name
        )
        
        logger.info("=" * 60)
        logger.info("UNIFIED BASKET PREDICTION PIPELINE")
        logger.info("=" * 60)
        logger.info(f"Mode: {args.mode.upper()}")
        logger.info(f"Model variant: {config.model.variant.upper()}")
        logger.info(f"Dataset: {config.data.dataset}")
        logger.info(f"Configuration: {args.config}")
        
        # Set up experiment
        data_module, trainer, evaluator, device = setup_experiment(config, args)
        
        # Run appropriate pipeline
        if args.mode == "train":
            run_training(config, data_module, trainer, evaluator, device, args)
        elif args.mode == "test":
            run_testing(config, data_module, trainer, evaluator, device, args)
        elif args.mode == "inference":
            run_inference(config, data_module, trainer, evaluator, device, args)
        
        logger.info("Pipeline completed successfully")
        
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Pipeline failed with error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main() 
