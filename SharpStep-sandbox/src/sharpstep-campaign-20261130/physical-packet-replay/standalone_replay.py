from replay import run
from common import SPEC

if __name__=='__main__':
    cases=[('go','actual',j) for j in (750,2350,3950,5550,7150,8750)]
    cases.extend((t,'jpeg10',145) for t in SPEC['holdout'])
    for k,(tag,mode,j) in enumerate(cases):
        for i in range(3):
            arm=(i+k)%3
            run(tag,mode,j,k*3+arm,arm)
