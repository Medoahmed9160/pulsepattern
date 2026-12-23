import json, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report
d=json.load(open('feats.json'))
X,y,g=(np.array(d['train'][k]) for k in ('X','y','subj'))
Xt,yt=np.array(d['test']['X']),np.array(d['test']['y'])
search=GridSearchCV(make_pipeline(StandardScaler(),SVC(kernel='linear',decision_function_shape='ovo')),
    {'svc__C':[0.03,0.1,0.3,1,3]},cv=GroupKFold(5),n_jobs=-1).fit(X,y,groups=g)
s,m=search.best_estimator_[0],search.best_estimator_[1]
pred=search.predict(Xt)
print(search.best_params_,'cv',search.best_score_,'test',accuracy_score(yt,pred))
print(classification_report(yt,pred,digits=3))
json.dump(dict(mean=s.mean_.tolist(),scale=s.scale_.tolist(),
  coef=m.coef_.tolist(),intercept=m.intercept_.tolist()),open('model.json','w'))
