"""Generate two dimensioned vector A4 cards and verify PDF raster against an actual OpenCV reader."""
import cv2,numpy as np,subprocess,tempfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from paths import H,write
from reader import DICT
from cheap import Quick
def verify_code(ID,cell):
 # First quadrant bit coordinates from the upstream tag36h11 family; subsequent quadrants rotate 90 degrees.
 codes=[0xd7e00984b,0xdda664ca7,0xdc4a1c821]
 a=[(1,1),(2,1),(3,1),(4,1),(5,1),(2,2),(3,2),(4,2),(3,3)];bits=[]
 for turn in range(4):bits+=a;a=[(7-y,x) for x,y in a]
 marker=np.zeros((8,8),'u1')
 for i,(x,y) in enumerate(bits):marker[y,x]=(codes[ID]>>(35-i))&1
 rot=[k*90 for k in range(4) if np.array_equal(np.rot90(marker,k),cell)]
 assert len(rot)==1
 return rot[0]
def main():
 marks=[(0,51,75,32),(1,151,82,48),(2,95,180,64)];check={};truth={}
 fn=H/'A4-inventory-card.pdf'
 with PdfPages(fn) as dest:
  for page in [1,2]:
   fig=plt.figure(figsize=(210/25.4,297/25.4));a=fig.add_axes([0,0,1,1],xlim=(0,210),ylim=(297,0));a.axis('off');a.set_aspect('equal')
   a.text(15,18,'SharpStep  |  Inventory camera reference',fontsize=15,weight='bold')
   a.text(15,26,'A4 at 100%   /   coordinates in mm   /   card '+('A: valid' if page==1 else 'B: negative control'),fontsize=9)
   for x,y in [(15,38),(195,38),(195,252),(15,252)]:
    a.plot([x-3,x+3],[y,y],color='k',linewidth=.6);a.plot([x,x],[y-3,y+3],color='k',linewidth=.6)
   for ID,cx,cy,side in marks:
    if page==2 and ID==2:continue
    tile=(cv2.aruco.generateImageMarker(DICT,ID,8)>0).astype('u1')
    if page==1:check[str(ID)]=verify_code(ID,tile)
    else:
     tile=tile.copy()
     for y,x in [(1,1),(2,3),(4,4)]:tile[y,x]^=1
    for y,x in list(zip(*np.where(tile==0))):a.add_patch(Rectangle((cx-side/2+x*side/8,cy-side/2+y*side/8),side/8,side/8,fc='black',ec='none'))
    a.text(cx,cy+side*.66+4,(f'ID {ID}' if page==1 else 'Invalid 3-bit print')+f'  /  {side} mm',ha='center',fontsize=8)
    if page==1:truth[str(ID)]=[[cx-side/2,cy-side/2],[cx+side/2,cy-side/2],[cx+side/2,cy+side/2],[cx-side/2,cy+side/2]]
   a.plot([20,120],[267,267],color='k',lw=1);a.plot([20,20],[265,269],color='k');a.plot([120,120],[265,269],color='k');a.text(20,277,'Scale check: 100.0 mm between ticks. Matte print; disable fit-to-page.',fontsize=8)
   dest.savefig(fig);plt.close(fig)
 with tempfile.TemporaryDirectory() as td:
  subprocess.run(['pdftoppm','-r','150','-png',str(fn),td+'/card'],check=True);found=[]
  for page in [1,2]:
   b=cv2.imread(td+f'/card-{page}.png');rd=Quick('1_2_2');found.append(sorted(x['id'] for x in rd.step(b)))
 assert found==[[0,1,2],[]],found
 write(H/'card-layout.json',dict(units='mm from upper left paper, x right y down',paper=[210,297],detector_oriented_corners_mm=truth,registration_crosses_mm=[[15,38],[195,38],[195,252],[15,252]],official_to_opencv_ccw_degrees=check,pdf_validation_ids=found,pdf_validation_dpi=150))
if __name__=='__main__':main()
