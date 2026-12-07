"""Restore RGB8 with the coefficient-supervised model using only signals at shutter close."""
from candidate_restore import CandidateRestorer,command
from teacher_study import ROOT,PROGRAMS,selector
from equivalent_teacher import MODE

RECIPES=(*PROGRAMS,MODE)


class TeacherRestorer(CandidateRestorer):
    fit_root=ROOT

    @staticmethod
    def network_factory(recipe,device):
        if recipe not in RECIPES:
            raise ValueError(recipe)
        return selector(device)


if __name__=='__main__':
    command(TeacherRestorer,RECIPES)
