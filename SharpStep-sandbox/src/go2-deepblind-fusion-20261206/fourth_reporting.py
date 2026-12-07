"""Publish measured milestones and replay complete finalist images through their actual packet entry point."""
import time
from candidate_quality import audit
from choice_train import Samples
from data import read
from followup_jobs import publish
from fourth_models import MECHANISMS
from fourth_restore import FourthRestorer
from fourth_screen import ROOT
from screen import configure, SEEDS
from study_data import ARMS, save_json


def main():
    configure()
    dest=ROOT/'report-status.json'
    link=ROOT/'scores'
    if not link.is_symlink() and not link.exists():
        link.symlink_to('development/'+str(SEEDS[0]),target_is_directory=True)
    if link.resolve()!=(ROOT/'development'/str(SEEDS[0])).resolve():
        raise ValueError('Unexpected validation score location')
    prior=read(dest)['published'] if dest.is_file() else []
    while True:
        first=SEEDS[0]
        ready=sum(all((ROOT/'fits'/f'{n}-{a}-{first}'/'done.json').is_file() for a in ARMS) for n in MECHANISMS)
        for k in (1,5,10,15,20):
            if k<=ready and k not in prior:
                publish()
                prior.append(k)
                save_json(dest,dict(published=prior))
        if (ROOT/'finalist-nominations.json').is_file():
            break
        if (ROOT/'search-decision.json').is_file() and read(ROOT/'search-decision.json')['strong_candidates']:
            return
        time.sleep(20)
    data=Samples('validation')
    for n in sorted(set(read(ROOT/'finalist-nominations.json')['winners'].values())):
        audit(data,n,ROOT,FourthRestorer,inference_weights=False)
    publish()


if __name__=='__main__':
    main()
