from design import D,dump
import json
s=(D/'launch.py').read_text()
s=s.replace("design=D/stage/'design.json'","design=D/stage/'live-design.json'").replace("str(D/'native.py')","str(D/'native_live.py')")
if __name__=='__main__':
    out=json.loads((D/'dev/design.json').read_text());out['arms']=['mhc-live','wiener-live','tiny-live'];dump(D/'dev/live-design.json',out)
    exec(compile(s,'<native-measured-cost>','exec'),dict(__name__='__main__',__file__=str(D/'launch.py')))
