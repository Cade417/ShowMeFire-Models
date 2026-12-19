"""Single entrypoint for incremental diagnostic preparation and hybrid fitting."""
from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
import sys
from .prepare import prepare
from .train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--panel",type=Path,help="Use an already prepared modern panel instead of the diagnostic migration")
    parser.add_argument("--spatial",type=Path,help="Use precomputed, checked OOF spatial shards")
    parser.add_argument("--landscape",type=Path,help="Native-source canonical 1km landscape")
    parser.add_argument("--risk-scale",type=Path,help="Reuse the frozen reference scale for comparable tiers")
    parser.add_argument("--sync",action="store_true",help="Run the existing training-data synchronization command first")
    parser.add_argument("--rounds",type=int,default=250)
    parser.add_argument("--epochs",type=int,default=15)
    parser.add_argument("--spatial-hours",type=int,default=48)
    args = parser.parse_args()
    if args.sync:
        subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/"scripts/sync_training_data.py")],check=True)
    panel = args.panel or args.output.parent/"diagnostic-panel.parquet"
    if not args.panel:
        prepare(args.data_root,panel)
    train(panel,args.output,spatial=args.spatial,rounds=args.rounds,epochs=args.epochs,risk_scale=args.risk_scale,
          native_data_root=args.data_root if not args.spatial else None,spatial_hours=args.spatial_hours,landscape=args.landscape)


if __name__ == "__main__":
    main()

