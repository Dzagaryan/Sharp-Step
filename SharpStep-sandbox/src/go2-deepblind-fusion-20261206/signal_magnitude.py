"""Measure correction size and direction in family-balanced RGB8 risk."""
import numpy as np
from signal_scale import RECIPES, CONDITIONS, SOURCES
from shutter_visibility import rows
from study_data import HERE, write_rows

ROOT=HERE/"signal-location"


def bounds(mse,energy,alignment):
    ratio=np.sqrt(energy/mse)
    bound=100*(1-np.maximum(0,1-ratio)**2)
    ideal=np.sqrt(mse)*(1-np.sqrt(.90))
    cosine=np.divide(alignment,2*np.sqrt(energy*mse),out=np.zeros_like(np.asarray(energy)),where=energy>0)
    return bound,ideal,cosine


def historical():
    out=[]
    for recipe in RECIPES:
        obs=rows(SOURCES/recipe/"interventions-frames.csv")
        for condition in CONDITIONS:
            part=[r for r in obs if r["condition"]==condition]
            families=sorted({r["family"] for r in part})
            if len(families)!=6 or len(part)!=87:raise ValueError((recipe,condition))
            data=np.array([np.mean([[float(r[k]) for k in ("mse_wrong","mse_native","output_delta_mse","alignment")]
                                    for r in part if r["family"]==f],axis=0) for f in families])
            draws=np.random.default_rng(126206).integers(len(families),size=(20000,len(families)))
            e,on,energy,alignment=data.mean(0)
            bound,required,cosine=bounds(e,energy,alignment)
            mse,_,power,align=data[draws].mean(1).T
            interval=np.quantile(bounds(mse,power,align)[0],[.025,.975])
            if not np.allclose(e-on,alignment-energy,rtol=0,atol=1.e-10) or (1-on/e)*100>bound+1.e-8:
                raise ValueError("RGB risk identity")
            out.append(dict(recipe=recipe,condition=condition,frames=len(part),families=len(families),
                mse_off=e,mse_on=on,actual_gain=100*(1-on/e),correction_rms=np.sqrt(energy),
                rms_needed_for_10=required,alignment_cosine=cosine,upper_gain=bound,low=interval[0],high=interval[1]))
    write_rows(ROOT/"magnitude-historical.csv",out)


if __name__=="__main__":historical()
