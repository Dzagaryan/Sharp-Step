"""Validate the public packet-based call against frame MSE, then record PSNR, SSIM, crops and latency."""
import argparse
import time

from candidate_quality import audit
from choice_train import Samples
from screen import configure
from study_data import ARMS


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('experiment',choices=('integral','signed'))
    args=parser.parse_args()
    configure()
    if args.experiment=='integral':
        from integrated_restore import IntegratedRestorer as restorer, PROGRAMS, ROOT
    else:
        from signed_confidence_restore import SignedRestorer as restorer, PROGRAMS, ROOT
    data=Samples('validation')
    for p in PROGRAMS:
        while not all((ROOT/'scores'/p/(a+'.csv')).is_file() for a in ARMS):
            time.sleep(20)
        audit(data,p,ROOT,restorer,by_route=args.experiment=='signed')
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    main()
