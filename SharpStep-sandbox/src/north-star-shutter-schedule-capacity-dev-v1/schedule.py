from itertools import combinations,product
DURATIONS=(2,8,10,20)
def schedules(limit=2):
    out=[]
    for n in range(limit+1):
        for stops in combinations(range(1,12),n):
            for runs in product(DURATIONS,repeat=n+1):
                if any(a==b for a,b in zip(runs,runs[1:])):continue
                ends=(0,*stops,12)
                out.append(tuple(v for i,v in enumerate(runs) for _ in range(ends[i+1]-ends[i])))
    assert len(out)==len(set(out))
    return out
def permitted(schedule,cap):
    if cap=='cap8':return max(schedule)<=8
    if cap=='dose96':return sum(schedule)<=96
    if cap=='cap20':return max(schedule)<=20
    raise ValueError(cap)
