import cv2, numpy as np, pandas as pd, sys
import os
R=os.environ.get('RAW_SESSION','data/raw/mango/20261208_181219_MANGO_01').rstrip('/')+'/'
man=pd.read_csv(R+'manifest.csv',low_memory=False)
man['t']=pd.to_datetime(man.iloc[:,1],format='ISO8601')
pathcol=[c for c in man.columns if man[c].astype(str).str.startswith('rgb/').any()][0]
BOX=dict(M1=(230,20,680,520),M2=(800,0,1260,500),M3=(1340,0,1810,520),M4=(230,550,720,1080),M5=(790,560,1290,1080),M6=(1330,530,1810,1075))
def sheet(f,t0,t1,step_h,out,w=200,cols=10):
    ts=pd.date_range(pd.Timestamp(t0,tz='Asia/Ho_Chi_Minh'),pd.Timestamp(t1,tz='Asia/Ho_Chi_Minh'),freq=f'{step_h}h')
    tiles=[]
    for t in ts:
        j=(man.t-t).abs().idxmin(); 
        if abs(man.t[j]-t)>pd.Timedelta('20min'): continue
        im=cv2.imread(R+man[pathcol][j])
        if im is None: continue
        x0,y0,x1,y1=BOX[f]; c=im[y0:y1,x0:x1]; c=cv2.resize(c,(w,int(w*(y1-y0)/(x1-x0))))
        sc=w/(x1-x0); L=int(round(14*sc)); cv2.line(c,(5,c.shape[0]-8),(5+L,c.shape[0]-8),(255,0,0),3)
        cv2.putText(c,man.t[j].strftime('%d/%m %H:%M'),(3,14),cv2.FONT_HERSHEY_SIMPLEX,0.42,(0,0,255),1)
        tiles.append(c)
    h=max(t.shape[0] for t in tiles); tiles=[cv2.copyMakeBorder(t,0,h-t.shape[0],0,0,cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles)%cols: tiles.append(np.zeros_like(tiles[0]))
    rows=[np.hstack(tiles[i:i+cols]) for i in range(0,len(tiles),cols)]
    cv2.imwrite(out,np.vstack(rows))
if __name__=='__main__':
    f,t0,t1,st=sys.argv[1:5]; sheet(f,t0,t1,float(st),sys.argv[5],int(sys.argv[6]) if len(sys.argv)>6 else 200,int(sys.argv[7]) if len(sys.argv)>7 else 10)
