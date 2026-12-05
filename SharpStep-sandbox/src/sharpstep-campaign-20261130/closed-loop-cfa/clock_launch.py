from design import D,dump
import json
s=(D/'launch.py').read_text()
s=s.replace("design=D/stage/'design.json'","design=D/stage/'clock-design.json'").replace("str(D/'native.py')","str(D/'native_clock.py')")
if __name__=='__main__':
    out=json.loads((D/'dev/design.json').read_text());out['arms']=['tiny-matched'];dump(D/'dev/clock-design.json',out)
    exec(compile(s,'<one-alternative-slot>','exec'),dict(__name__='__main__',__file__=str(D/'launch.py')))
