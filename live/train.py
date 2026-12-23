import json, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
d=json.load(open('feats.json'))
X,y,g=(np.array(d['train'][k]) for k in ('X','y','subj'))
Xt,yt=np.array(d['test']['X']),np.array(d['test']['y'])
def fit(X,y,p):
    s=StandardScaler().fit(X); m=MLPClassifier(max_iter=600,random_state=0,**p).fit(s.transform(X),y); return s,m
grid=[dict(hidden_layer_sizes=(h,),alpha=a) for h in (32,64) for a in (0.1,0.5,1.0)]
def cv(p):
    out=[]
    for a,b in GroupKFold(5).split(X,y,g):
        s,m=fit(X[a],y[a],p); out.append(accuracy_score(y[b],m.predict(s.transform(X[b]))))
    return np.mean(out)
scores=[cv(p) for p in grid]; best=grid[int(np.argmax(scores))]
s,m=fit(X,y,best); pred=m.predict(s.transform(Xt))
print(best,max(scores),accuracy_score(yt,pred))
print(classification_report(yt,pred,digits=3)); print(confusion_matrix(yt,pred))
json.dump(dict(mean=s.mean_.tolist(),scale=s.scale_.tolist(),classes=m.classes_.tolist(),
  W=[w.tolist() for w in m.coefs_],b=[b.tolist() for b in m.intercepts_]),open('model.json','w'))
