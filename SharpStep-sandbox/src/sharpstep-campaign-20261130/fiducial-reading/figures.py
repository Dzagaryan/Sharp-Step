"""Static scientific figures using saved outcomes and one pre-specified first world."""
import cv2,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paths import H,read
from matched import Revalidate
from pre_head import PreHead
def main():
 ds=read(H/'deadline-results.json');a=read(H/'matched-results.json');third=read(H/'third-results.json');loss=read(H/'loss-map.json')['prehead']['totals'];base=['raw','photon','prehead','compact','four'];names=['RAW','Photon, 1 кадр','Быстрая история','История + CNN','Полные 4 кадра'];fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.5),gridspec_kw={'width_ratios':[1.2,1]});y=np.arange(5)
 ax.barh(y-.15,[100*a['methods'][m+'/1']['macro'] for m in base],height=.27,label='Панель 2, одинаковый LK',color='#6d9fc7')
 ax.barh(y+.15,[100*third['methods'][m]['macro'] for m in base],height=.27,label='Свежая панель 3',color='#25506e')
 ax.invert_yaxis();ax.set_yticks(y,names);ax.set_xlabel('Своевременный ID и углы ≤2 px, %');ax.set_title('Применимость при 30 Гц',loc='left',fontweight='bold',fontsize=12);ax.grid(axis='x',alpha=.15);ax.legend(fontsize=8,loc='lower right');ax.set_xlim(0,51)
 cats=['Прочитано точно','Нет близкого четырёхугольника,\nгеометрический оракул читает','Четырёхугольник есть,\nID не принят','Четырёхугольника и\nуверенного ID нет','ID есть, углы вне допуска'];values=[loss[k] for k in ['useful','no_quad_soft4_readable','existing_quad_unread','no_quad_soft4_unread','corner_gate']];by=np.arange(len(cats))
 bx.barh(by,values,color=['#55957e','#c97c46','#d5a07b','#8b8b8b','#8b8b8b']);bx.set_yticks(by,cats,fontsize=8);bx.invert_yaxis();bx.set_xlim(0,max(values)*1.13)
 for j,v in enumerate(values):bx.text(v+7,j,str(v),va='center',fontsize=9)
 bx.set_title('Куда теряются 1008 наблюдений',loc='left',fontweight='bold',fontsize=12);bx.set_xlabel('Наблюдения, панель 2');bx.grid(axis='x',alpha=.15)
 for z in [ax,bx]:z.spines[['top','right']].set_visible(False)
 fig.tight_layout(w_pad=2.2);fig.savefig(H/'task-and-losses.png',dpi=180,bbox_inches='tight');plt.close(fig)
 # A fixed case: third input from world 0001, 50-electron condition.
 folder=H/'captures/fresh/0001';z=np.load(folder/'observations.npz');gt=read(folder/'truth.json');op=PreHead();reader=Revalidate();j=2
 for jj,(im,t) in enumerate(zip(z['raw50'][:j+1],z['centers'])):restored=op.run(im,t,50);pred=reader.step(restored)
 fig,axs=plt.subplots(1,3,figsize=(12,3))
 for ax,img,title in zip(axs,[z['sharp'][j],z['raw50'][j],restored],['Мгновенный центр','Полученный RGB, 50 e⁻/8 мс','Быстрая история, ID и углы']):
  # The same display transfer on every panel, used only for the figure.
  ax.imshow(np.sqrt(img.astype('f4')/255).clip(0,1));ax.set_title(title,fontsize=10);ax.axis('off')
 for tag in gt[j]:
  if tag['eligible']:
   pts=np.array(tag['corner']);axs[0].plot(*np.r_[pts,pts[:1]].T,color='#ffc95c',lw=1);axs[0].text(*pts[0],str(tag['id']),color='k',bbox={'boxstyle':'square,pad=.12','fc':'#ffc95c','ec':'none'},fontsize=6)
 for obj in pred:
  pts=np.array(obj['corners']);axs[-1].plot(*np.r_[pts,pts[:1]].T,color='#69ffd1',lw=1);axs[-1].text(*pts[0],str(obj['id']),color='k',bbox={'boxstyle':'square,pad=.12','fc':'#69ffd1','ec':'none'},fontsize=6)
 fig.tight_layout();fig.savefig(H/'example.png',dpi=170,bbox_inches='tight');plt.close(fig)
if __name__=='__main__':main()
