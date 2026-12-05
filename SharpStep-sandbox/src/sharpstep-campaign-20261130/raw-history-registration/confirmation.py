from analysis_reg import *
def main():
    here=D/'confirm';design=read(here/'design.json')['clips'];expected=len(design)
    waves=[];pan=[];sha=[];loss={}
    for c in design:
        key=c['clip_id'];out=read(here/'outcomes'/(key+'.json'))
        if out['status']!='complete':loss[key]=out
        valid=read(here/'images'/key/'complete.json')['windows'];w=[read(here/'scores'/key/f'{s}.json') for s in valid]
        if w:waves.append(w)
        if int(key)<=15:
            ids=read(here/'panels'/key/'complete.json')['windows'];q=[read(here/'panel-scores'/key/f'{s}.json') for s in ids]
            if q:pan.append(q)
    def vector(m,f):return np.array([np.mean([w['result'][m][f] for w in world]) for world in waves])
    methods=waves[0][0]['result'];tbl={m:{f:float(vector(m,f).mean()) for f in ('db','epe','ret')} for m in methods}
    def diff(a,b):
        return {f:boot((vector(a,f)-vector(b,f))*(-1 if f=='epe' else 1)) for f in ('epe','db','ret')}
    comparisons={a+' vs '+b:diff(a,b) for a,b in [('sweep','rgb-past'),('sweep','raw-past'),('sweep','post-visual'),('sweep','half-direct'),('sweep','half'),('sweep','dis'),('sweep','fixed4'),('fixed4','rgb-past'),('fixed4','half-direct'),('fixed4','post-visual'),('fixed4','cmd4'),('fixed4','rot-only'),('cmd4','rot-only'),('rot-only','half-direct')]}
    def panel_values(m,sc,scope,meas):
        arr=[]
        for world in pan:
            if meas=='db':
                s=np.sum([w[sc]['result'][m]['regions'][scope] for w in world],axis=0)
                v=10*np.log10(255**2/(s[0]/s[1])) if s[1] else np.nan
            else:
                vals=[w[sc]['result'][m]['tracks'][scope].get(meas,np.nan) for w in world]
                v=np.nanmean(vals) if np.isfinite(vals).any() else np.nan
            arr.append(v)
        return np.array(arr)
    def panel_contrast(a,b,sc,scope,metric):
        v=(panel_values(a,sc,scope,metric)-panel_values(b,sc,scope,metric))*(-1 if metric=='epe' else 1)
        v=v[np.isfinite(v)];return dict(n=len(v),values=boot(v)) if len(v) else dict(n=0)
    panelrows={}
    for sc in ('0','1'):
        choices={}
        for a,b in [('sweep','rgb-past'),('sweep','half-direct'),('sweep','fixed4'),('fixed4','rgb-past'),('fixed4','half-direct')]:
            q={}
            for scope in ('full','panel','background','newly_visible'):
                q[scope]={'db':panel_contrast(a,b,sc,scope,'db')}
                if scope in ('panel','background'):
                    for f in ('epe','ret'):q[scope][f]=panel_contrast(a,b,sc,scope,f)
            choices[a+' vs '+b]=q
        panelrows[sc]=choices
    cover={}
    for sc in ('0','1'):
        vals=[w[sc] for world in pan for w in world]
        cover[sc]=dict(panel=sum(v['panel_pixels'] for v in vals),newly_visible=sum(v['new_pixels'] for v in vals),total=sum(v['n_pixels'] for v in vals),
            anchors={k:dict(initial=sum(v['result']['sweep']['tracks'][k]['initial'] for v in vals),always_visible=sum(v['result']['sweep']['tracks'][k]['n'] for v in vals)) for k in ('panel','background')})
    cs=comparisons['sweep vs rgb-past']['epe'];rgb=comparisons['sweep vs post-visual']['db']
    timings={k:float(np.median([w['timing'][k] for world in waves for w in world])) for k in waves[0][0]['timing']}
    st=dict(assigned=expected,observed_worlds=len(waves),windows=sum(map(len,waves)),frames=sum(map(len,waves))*12,anchors=sum(w['anchors'] for world in waves for w in world),censored=loss,static_table=tbl,comparisons=comparisons,panel_worlds=len(pan),panel_windows=sum(map(len,pan)),panel_contrasts=panelrows,panel_coverage=cover,passes=bool(cs[0]>=.020 and cs[1]>0 and rgb[0]>=-.10),timings=timings)
    write(here/'summary.json',st)
if __name__=='__main__':main()
