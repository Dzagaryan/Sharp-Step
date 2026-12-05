"""Prioritize the end of the slower lanes on already released P cores."""
import sys
import confirmation
# The first fold is already in progress on the two original E-core lanes.
# Only provide the last pending second-fold windows. The frozen scorer skips existing rows.
confirmation.DESIGN['folds']['holdout']={}
for j in map(int,sys.argv[1:]):
    confirmation.score('five',j,36,2)
