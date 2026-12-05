import json
def at(case,design,spec,kind):
    row=json.loads((case/'material-witness.json').read_text())
    a,b=tuple(row['before_rgb']),tuple(row['after_rgb'])
    assert list(a)==design['materials']['before'] and list(b)==design['materials'][kind]
    assert abs(row['native_s']-spec['cue_s'])<1.e-8 and row['host_s']>0 and row['property']
    def color(t): return b if t+1.e-12>=row['native_s'] else a
    return color,dict(before=a,after=b,switch_s=row['native_s'],property=row['property'])
