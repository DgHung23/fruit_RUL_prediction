import cv2, numpy as np, pandas as pd
from sheet import man, pathcol, BOX, R
rows=[]
sel=man[(man.t.dt.minute%30==0)].reset_index(drop=True)
for j,r in sel.iterrows():
    im=cv2.imread(R+r[pathcol])
    if im is None: continue
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32)
    L=lab[...,0]*100/255; a=lab[...,1]-128; b=lab[...,2]-128; C=np.hypot(a,b)
    for f,(x0,y0,x1,y1) in BOX.items():
        Lb,Cb=L[y0:y1,x0:x1],C[y0:y1,x0:x1]
        m=((Cb>14)|(Lb<40)).astype(np.uint8)
        m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))
        n,lbl,st,_=cv2.connectedComponentsWithStats(m)
        if n<2: continue
        k=1+np.argmax(st[1:,4]); fm=(lbl==k).astype(np.uint8)
        cs,_=cv2.findContours(fm,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); fm=np.zeros_like(fm); cv2.drawContours(fm,cs,-1,1,-1)
        fe=cv2.erode(fm,np.ones((9,9),np.uint8)).astype(bool)
        med=np.median(Lb[fe])
        dk=((Lb<med-22)&fe).astype(np.uint8)
        dk=cv2.morphologyEx(dk,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        n2,_,st2,_=cv2.connectedComponentsWithStats(dk)
        ar=st2[1:,4] if n2>1 else np.array([0])
        rows.append(dict(t=r.t,f=f,fruit_px=int(fm.sum()),dark_px=int(ar[ar>=30].sum()),largest=int(ar.max()),n_blobs=int((ar>=30).sum()),Lmed=float(med)))
    if j%100==0: print(j,len(sel),flush=True)
pd.DataFrame(rows).to_csv('lesion_ts.csv',index=False)
