#!/usr/bin/env python3
"""
FAST Training Script for Hybrid IDS
Optimized for speed - completes in 15-20 minutes!
"""

import os
import argparse
import sys
from hybrid_ids import train_models


def main():
    parser = argparse.ArgumentParser(
        description="⚡ FAST Train Advanced Hybrid IDS",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
⚡ OPTIMIZATIONS:
   • Random sampling: 500K rows per file
   • Smart SMOTE limiting
   • Optimized model complexity
   • Training time: 30-45 minutes

Examples:
  # Standard training (recommended)
  python train_model.py --csv datasets/*.csv

  # Custom parameters
  python train_model.py --csv datasets/*.csv --epochs 15 --rf-trees 200

  # Fast mode (20 minutes)
  python train_model.py --csv datasets/*.csv --epochs 5 --rf-trees 100
        """
    )

    parser.add_argument(
        "--csv",
        nargs="+",
        required=True,
        help="One or more CSV files"
    )

    parser.add_argument(
        "--save-dir",
        default="models/",
        help="Model output directory (default: models/)"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="LSTM training epochs (default: 10, fast!)"
    )

    parser.add_argument(
        "--rf-trees",
        type=int,
        default=150,
        help="Random Forest trees (default: 150, optimized!)"
    )

    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test set ratio (default: 0.2)"
    )

    args = parser.parse_args()

    # Validate CSV files
    for csv_file in args.csv:
        if not os.path.exists(csv_file):
            print(f"\n❌ Error: File not found: {csv_file}")
            sys.exit(1)

    # Create output directory
    os.makedirs(args.save_dir, exist_ok=True)

    print("\n" + "="*70)
    print("⚡ HYBRID IDS TRAINING")
    print("="*70)
    print("\n🚀 Random Sampling: 500K rows per file!")
    print(f"\n📋 Configuration:")
    print(f"   • Dataset(s): {len(args.csv)} file(s)")
    for csv in args.csv:
        print(f"     - {os.path.basename(csv)}")
    print(f"   • Output dir: {args.save_dir}")
    print(f"   • LSTM epochs: {args.epochs} (fast!)")
    print(f"   • RF trees: {args.rf_trees} (optimized!)")
    print(f"   • Test size: {args.test_size*100:.0f}%")
    print(f"\n⏱️  Estimated time: 30-45 minutes")

    try:
        # Train models
        results = train_models(
            csv_files=args.csv,
            save_dir=args.save_dir,
            rf_trees=args.rf_trees,
            epochs=args.epochs,
            test_size=args.test_size
        )

        print("\n" + "="*70)
        print("✅ FAST TRAINING SUCCESSFUL")
        print("="*70)
        print(f"\n📊 Summary:")
        print(f"   • Total features: {len(results['features'])}")
        print(f"   • Classes: {', '.join(results['classes'])}")
        print(f"   • Models saved: {results['save_dir']}")
        print(f"   • Accuracy: {results['metrics']['ensemble']['accuracy']:.4f}")
        
        print(f"\n🚀 Next Steps:")
        print(f"   1. Start dashboard: python app.py")
        print(f"   2. Open browser: http://localhost:5002")
        print(f"   3. Upload test CSV file")
        
        return 0

    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
        return 1

    except Exception as e:
        print(f"\n\n❌ Training failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())