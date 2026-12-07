"""Replicate the closest previous RGB-only challenger to the archived candidate-generator controls."""
import numpy as np
import choice_train as training
import latent_study as study
from candidate_repeat import locations
from choice_cache import ROOT as BANK
from fourth_screen import ROOT
from next_validation_decision import frame_mse, manifest
from screen import configure, SEEDS
from selection import digest
from study_data import HERE, save_json


def path(seed):
    root=study_home() if seed==SEEDS[0] else ROOT/'rgb-controls'/str(seed)
    return root/'fits'/f'center_only-rgb-{seed}'


def study_home():
    return HERE/'latent-exposure'


def main():
    configure()
    compare={}
    reference={(r['family'],r['route'],r['frame']) for r in manifest(BANK/'cache/historical/frames.csv')}
    for seed in SEEDS:
        if seed!=SEEDS[0]:
            training.ROOT=locations(seed)[1]
            study.BANK=training.ROOT
            study.ROOT=ROOT/'rgb-controls'/str(seed)
            study.SEED=seed
            study.fit(training.Samples('train'),training.Samples('historical'),None,'center_only','rgb')
        dest=path(seed)
        m=frame_mse(dest/'validation.csv','rgb',reference)
        if m is None:
            raise ValueError('Different RGB comparison frames')
        compare[str(seed)]=dict(mse=m,weights=digest(dest/'best.pt'),validation=digest(dest/'validation.csv'))
    save_json(ROOT/'rgb-controls/latent-rgb.json', dict(model='center_only',mean_mse=float(np.mean([r['mse'] for r in compare.values()])),
              by_seed=compare, reason='Closest distinct earlier challenger to conditioned-candidates on the 87 selection frames.'))


if __name__=='__main__':
    main()
