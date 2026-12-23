import json, numpy as np, subprocess
d=json.load(open('feats.json'))['test']; m=json.load(open('model.json'))
X,y,s,g=(np.array(d[k]) for k in ('X','y','subj','g'))
g=g/np.linalg.norm(g,axis=1,keepdims=True)
v=(X-m['mean'])/m['scale']
for i,(W,b) in enumerate(zip(m['W'],m['b'])):
    v=v@np.array(W)+b
    if i<len(m['W'])-1: v=np.maximum(v,0)
move=v[:,:3].argmax(1)+1
# same stillness rule as the page: last-5 block is log std(vert), log std(horiz), log std(gyro), ...
still=(X[:,-5]<np.log(0.06))&(X[:,-3]<np.log(0.18))
pred=move.copy(); keep=np.ones(len(y),bool)
ang=lambda a,b: np.degrees(np.arccos(np.clip(a@b,-1,1)))
for sub in np.unique(s):
    idx=np.where(s==sub)[0]; cal=idx[y[idx]==4][:4]; keep[cal]=False
    sit=g[cal].mean(0); sit/=np.linalg.norm(sit); stand=np.array(d['ref'][str(sub)])
    for i in idx[still[idx]]:
        a,b=ang(g[i],stand),ang(g[i],sit)
        pred[i]=6 if min(a,b)>50 else (5 if a<=0.3*(a+b) else 4)
from sklearn.metrics import classification_report, accuracy_score
print('acc',accuracy_score(y[keep],pred[keep])); print(classification_report(y[keep],pred[keep],digits=3))
