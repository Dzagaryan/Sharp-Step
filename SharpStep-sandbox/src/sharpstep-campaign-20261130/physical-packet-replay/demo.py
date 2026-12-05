"""Run the complete local replay. Output path must be new to preserve recorded experiments."""
import argparse
from pathlib import Path
from common import SPEC
from replay import run

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source',choices=['go',*SPEC['holdout']],default='go')
parser.add_argument('--mode',choices=['actualQueue','replay50Queue','norm30causal','jpeg10readout','actualCausal','actualROI','replay50ROI'],default='actualQueue')
parser.add_argument('--start',type=int,default=1150)
parser.add_argument('--method',choices=['hold','visual','gyro','all'],default='all')
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
if (args.source=='go')==(args.mode=='jpeg10readout'):
    parser.error('Use jpeg10readout for GrandTour and a Go2 clock for go')
if args.source!='go' and not 100<=args.start<=685:
    parser.error('Available GrandTour JPEG index range for a complete demo is 100..685')
if args.source=='go' and not 1<=args.start<=11195:
    parser.error('Starting frame falls outside the available short HEVC stream')
args.output.mkdir(parents=True,exist_ok=False)
only=None if args.method=='all' else ['hold','visual','gyro'].index(args.method)
if args.mode=='actualCausal':
    if only is not None:parser.error('The event-driven comparison emits all three alternatives')
    from causal_replay import run as run_causal
    run_causal(args.start,0,args.output.parent,args.output)
else:
    run(args.source,args.mode,args.start,0,only,args.output)
