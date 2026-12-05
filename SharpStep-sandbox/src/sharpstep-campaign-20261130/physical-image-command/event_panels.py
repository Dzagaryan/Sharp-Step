from event_run import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def one(tag):
    bind(ordered.index(tag));bank=pickle.loads((E/'models.pkl').read_bytes());d0=augment(load(tag,'event5'),'event5');de=augment(load(tag,'pre50'),'pre50')
    mask=d0['valid']&de['valid']&d0['mask'].any(1);m=d0['mask'];n=m.sum(1)
    lead=float(np.median(d0['lead'][mask])*1000) if mask.any() else None
    traces=dict(ids=np.arange(101,700)[mask],xy=d0['xy'][mask],target=d0['target'][mask],mask=m[mask],large_change=d0['change'][mask])
    result={}
    for phase,d in [('fixed',de),('event',d0)]:
        pred={}
        for arm in ('prev','current','zero','wrong'):
            a=bank['current' if arm=='zero' else arm].predict(x(d,arm)).reshape(599,8,2)
            v=d['xy']+d['base']+np.einsum('tni,tij->tnj',d['basis'],a);pred[arm]=v;traces[phase+'_'+arm]=v[mask].astype('f4');e=errors(d,v)[0]
            result[phase+'_'+arm]=e
        if phase=='event' and mask.any():
            for arm,v,ok in late_track(d,pred,['prev','current']):
                err=np.minimum(20,np.linalg.norm(v-d['target'],axis=2));err[~ok]=20
                result[arm]=(err*m).sum(1)/n.clip(1);traces[arm]=v[mask].astype('f4');traces[arm+'_valid']=ok[mask]
    (E/'point-traces').mkdir(exist_ok=True)
    np.savez_compressed(E/'point-traces'/(tag+'.npz'),**traces)
    rows={}
    for g,sel in [('all',mask),('changed_message',mask&d0['payload_change']),('large',mask&d0['change'])]:
        if sel.any():
            e={name:v[sel].mean() for name,v in result.items()}
            a={k:e[ref]-e[who] for k,who,ref in [('fixed','fixed_current','fixed_prev'),('event','event_current','event_prev'),('rgb','late_rgb_current','late_rgb_prev'),('event_replace_by_prev','event_current','event_zero'),('event_vs_trained_wrong','event_current','event_wrong')]}
        else:a={k:None for k in ('fixed','event','rgb','event_replace_by_prev','event_vs_trained_wrong')}
        rows[g]=dict(N=int(sel.sum()),points=int(m[sel].sum()),paired=a)
    write(E/'timelines'/(tag+'.json'),dict(lead_ms=lead,groups=rows))
def report():
    tags=list(SPEC['holdout']);rs={DES[t]:parse(E/'timelines'/(t+'.json')) for t in tags}
    eligible=[t for t in rs if rs[t]['groups']['all']['N']]
    sensitivity={}
    for g in ('all','changed_message','large'):
        sensitivity[g]={}
        for omit in eligible:
            rr=[t for t in eligible if t!=omit]
            sensitivity[g][omit]={k:float(np.mean([rs[t]['groups'][g]['paired'][k] for t in rr])) for k in rs[rr[0]]['groups'][g]['paired']}
    write(E/'timelines.json',dict(routes=rs,leave_one_mission_out=sensitivity))
    # Every panel uses identical indices, cutoff-specific allowed inputs, one model, one comparator.
    fig,axes=plt.subplots(1,3,figsize=(10.3,4.0),sharey=True)
    fig.subplots_adjust(left=.077,right=.922,bottom=.265,top=.81,wspace=.10)
    styles=[('fixed','o','#315578','фикс. −50 мс'),('event','D','#bd5b29','по сообщению'),('rgb','s','#36836b','после изображения')]
    for j,(ax,name) in enumerate(zip(axes,eligible)):
        v=rs[name];offs=[-50,-v['lead_ms'],21.5];y=[v['groups']['all']['paired'][k] for k,_,_,_ in styles];o=np.argsort(offs)
        ax.plot(np.array(offs)[o],np.array(y)[o],ls=':',lw=1.2,c='#73777a',zorder=1)
        for t,(key,marker,col,label) in enumerate(styles):ax.scatter(offs[t],y[t],s=51,marker=marker,color=col,label=label,zorder=3)
        ax.axhline(.1,ls='--',c='#9e7139',lw=1);ax.axhline(0,c='#727878',lw=.8);ax.axvline(0,lw=.6,c='#bec5c9')
        ax.set_title(f"{name} · n = {v['groups']['all']['N']}\nсообщение за {v['lead_ms']:.2f} мс")
        ax.set_xlim(-80,28);ax.set_xticks([-75,-50,-25,0,22]);ax.set_ylim(-.024,.122);ax.grid(axis='y',alpha=.16);ax.tick_params(labelsize=8)
    axes[0].set_ylabel('Сокращение EPE, px480');sec=axes[-1].secondary_yaxis('right',functions=(lambda t:.4*t,lambda t:t/.4));sec.set_ylabel('То же сокращение, px192')
    fig.supxlabel('Время решения относительно центра проверяемого кадра, мс',fontsize=10,y=.115)
    axes[0].text(-77,.102,'порог 0,10 px480',fontsize=8,color='#87512e')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='lower center',bbox_to_anchor=(.5,.008),frameon=False,fontsize=9)
    fig.savefig(P/'command-event-timeline.png',dpi=180)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as q:list(q.map(one,SPEC['holdout']))
    report()
