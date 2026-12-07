"""Visualize how three direct input switches change exactly the same preselected pixels."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from pathlib import Path
from location_restore import LocalRestorer
from development_inputs import DevelopmentInputs
from selection import digest
from shutter_visibility import rows
from study_data import HERE,IDENTITY,save_json

ROOT=HERE/'signal-location'

def srgb(rgb):
    z=rgb.astype('f4')/255
    return np.where(z<=.0031308,12.92*z,1.055*np.power(z,1/2.4)-.055).clip(0,1)


def main():
    recipe='two__usr';model=LocalRestorer(recipe,'cpu');data=DevelopmentInputs('development_validation')
    i,j=min(data.new_hard,key=lambda ij:(data.routes[ij[0]].r['key'],data.routes[ij[0]].r['ids'][ij[1]]))
    route=data.routes[i];rgb=route.x[j];target=route.y[j];motion=Path(route.r['motion'])
    packet=model.prepare(rgb,model.open(motion,motion.parents[1]/'wire.json'),(j+.5)/30)
    x,xy,p,s,c=packet;active=model.image(packet)
    conditions={'path':(torch.as_tensor(IDENTITY).expand_as(p),s,c),'sensors':(p,torch.zeros_like(s),c),'commands':(p,s,torch.zeros_like(c))}
    crop=np.s_[60:156,128:256]
    fig,axes=plt.subplots(2,3,figsize=(9,5.6),layout='constrained');stats={}
    for ax,img,title in zip(axes[0],(rgb,target,active),('Смазанная картинка','Резкий эталон','DeepBlind со всеми входами'),strict=True):
        ax.imshow(srgb(img[crop]),interpolation='nearest');ax.set_title(title,fontsize=11)
    for ax,(key,off),title in zip(axes[1],conditions.items(),('Траектория камеры','Сырые датчики','Управляющие команды'),strict=True):
        disabled=model.image((x,xy,*off));delta=active.astype('i2')-disabled
        z=delta[crop].astype('f8');maximum=np.abs(z).max(2)
        plot=ax.imshow(maximum,vmin=0,vmax=4,cmap='magma',interpolation='nearest')
        rms=float(np.sqrt(np.square(z).mean()));changed=float(np.mean(maximum>0))
        stats[key]=dict(crop_rms=rms,fraction_pixels_changed=changed,above_intensity_scale=float((maximum>4).mean()))
        ax.set_title(title+'\nRMS '+f'{rms:.3f}'.replace('.',',')+' уровня RGB8',fontsize=10)
    for ax in axes.flat:ax.set_axis_off()
    bar=fig.colorbar(plot,ax=axes[1].tolist(),location='bottom',shrink=.64,pad=.03,aspect=45,ticks=[0,1,2,3,4]);bar.ax.set_xticklabels(['0','1','2','3','≥4'])
    bar.set_label('Максимальное изменение канала при включении входа, уровни линейного RGB8',fontsize=9)
    file=ROOT/'same-crop.png';fig.savefig(file,dpi=160);plt.close(fig)
    save_json(ROOT/'same-crop.json',dict(recipe=recipe,seed=6261201,route=route.r['key'],family=route.r['family'],frame=route.r['ids'][j],
           xywh=[128,60,128,96],resolution=[384,216],whole_frame_full_mse=float(np.square(active.astype('f8')-target).mean()),data=stats,
           image_sha256=digest(file),protocol_sha256=digest(ROOT/'figure-protocol.txt')))

if __name__=='__main__':main()
