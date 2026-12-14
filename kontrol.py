import json
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, confusion_matrix
import egitim as e
import pandas as pd
import numpy as np

data=pd.read_csv('loanapproval.csv')
y=data[e.TARGET].to_numpy()
test=pd.read_csv('test_tahminleri.csv')
r=json.load(open('sonuclar.json'))['results']
assert test.applicant_id.tolist()==data.iloc[e.stratified_split(y)[2]].applicant_id.tolist()
t=test[e.TARGET]
assert np.array_equal(t,data.set_index('applicant_id').loc[test.applicant_id,e.TARGET])
for name,v in r.items():
    pred=test[name+'_tahmin']
    assert confusion_matrix(t,pred).tolist()==v['matrix']
    assert np.allclose([accuracy_score(t,pred),f1_score(t,pred,average='macro'),matthews_corrcoef(t,pred)],[v[k] for k in ('accuracy','macro_f1','mcc')])
    print(name,'OK',flush=True)

# Aynı başlangıç ve hiperparametrelerle bölme duyarlılığı
rows=[]
for seed in range(42,52):
    a,b,c=e.stratified_split(y,seed)
    for name,features,width in [('lr2',e.BASIC,0),('lr9',e.FULL,0),('mlp2',e.BASIC,16),('mlp9',e.FULL,16)]:
        spec=e.fit_transform(data.iloc[a],features)
        x,xv,xt=[e.encode(data.iloc[i],spec) for i in (a,b,c)]
        net,epoch,_=e.fit(x,y[a],xv,y[b],width)
        prob=e.predict(net,xt)
        if seed==42:
            assert np.array_equal(prob>=.5,test[name+'_tahmin'])
            if name=='mlp9':print(prob[:6],flush=True)
        rows.append([seed,name,epoch,f1_score(y[c],prob>=.5,average='macro')])
df=pd.DataFrame(rows,columns=['seed','model','epoch','macro_f1'])
df.to_csv('bolme_kontrol.csv',index=False)
print(df.groupby('model').macro_f1.agg(['mean','std']))
q=df.pivot(index='seed',columns='model',values='macro_f1')
print(q, (q.mlp9>q.lr9).sum())
