import cv2, numpy as np, pandas as pd
from sheet import man, pathcol, R
E=[('M1',(400,420,620,535),['2026-12-14T12:00','2026-12-14T18:00','2026-12-15T18:00']),
   ('M2',(990,280,1240,470),['2026-12-16T06:00','2026-12-16T12:00','2026-12-17T12:00']),
   ('M3',(1480,20,1740,200),['2026-12-17T12:00','2026-12-17T18:00','2026-12-18T18:00']),
   ('M4',(480,820,720,1060),['2026-12-21T09:15','2026-12-22T09:15',None]),
   ('M5',(1000,740,1240,960),['2026-12-13T00:00','2026-12-13T02:00','2026-12-14T02:00']),
   ('M6',(1500,880,1760,1075),['2026-12-18T02:00','2026-12-18T06:00','2026-12-19T06:00'])]
H=230; rows=[]
lab=['truoc EOL','EOL de xuat','+24 h']
for f,(x0,y0,x1,y1),ts in E:
    tiles=[]
    for k,t in enumerate(ts):
        if t is None: tiles.append(np.full((H,int(H*(x1-x0)/(y1-y0)),3),255,np.uint8)); continue
        tt=pd.Timestamp(t,tz='Asia/Ho_Chi_Minh'); j=(man.t-tt).abs().idxmin()
        im=cv2.imread(R+man[pathcol][j]); c=im[y0:y1,x0:x1]; s=H/(y1-y0); c=cv2.resize(c,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC)
        L=int(14*s); cv2.line(c,(6,H-10),(6+L,H-10),(255,0,0),3); cv2.putText(c,'3 mm',(8+L,H-6),cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,0,0),1)
        name = ('con tot, kiem duyet' if (f=='M4' and k==1) else lab[k])
        cv2.putText(c,f"{f} {man.t[j].strftime('%d/%m %H:%M')} {name}",(4,18),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,255),1)
        tiles.append(c)
    W=max(t.shape[1] for t in tiles); tiles=[cv2.copyMakeBorder(t,2,2,2,W-t.shape[1]+2,cv2.BORDER_CONSTANT,value=(255,255,255)) for t in tiles]
    rows.append(np.hstack(tiles))
W=max(r.shape[1] for r in rows); rows=[cv2.copyMakeBorder(r,0,0,0,W-r.shape[1],cv2.BORDER_CONSTANT,value=(255,255,255)) for r in rows]
cv2.imwrite('eol_v2_evidence.png',np.vstack(rows)); print('ok')
