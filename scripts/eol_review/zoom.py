import cv2, numpy as np, pandas as pd, sys
from sheet import man, pathcol, R
def zoom(box,t0,t1,step,out,scale=2,cols=6):
    x0,y0,x1,y1=box
    ts=pd.date_range(pd.Timestamp(t0,tz='Asia/Ho_Chi_Minh'),pd.Timestamp(t1,tz='Asia/Ho_Chi_Minh'),freq=f'{step}h')
    tiles=[]
    for t in ts:
        j=(man.t-t).abs().idxmin()
        im=cv2.imread(R+man[pathcol][j])
        if im is None: continue
        c=cv2.resize(im[y0:y1,x0:x1],None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
        L=int(14*scale); cv2.line(c,(5,c.shape[0]-8),(5+L,c.shape[0]-8),(255,0,0),3)
        cv2.putText(c,man.t[j].strftime('%d/%m %H:%M'),(3,16),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,255),1); tiles.append(c)
    while len(tiles)%cols: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(out,np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0,len(tiles),cols)]))
if __name__=='__main__':
    b=tuple(int(v) for v in sys.argv[1].split(',')); zoom(b,sys.argv[2],sys.argv[3],float(sys.argv[4]),sys.argv[5],float(sys.argv[6]) if len(sys.argv)>6 else 2)
