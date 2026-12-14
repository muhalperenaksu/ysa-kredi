from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ['age','gender','marital_status','annual_income','loan_amount','credit_score','num_dependents','existing_loans_count','employment_status']
CATEGORY = ['gender','marital_status','employment_status']
BASIC = ['credit_score','loan_income_ratio']
FULL = RAW + ['loan_income_ratio']
TARGET = 'loan_approved'


def encode(frame, spec):
    frame = frame.copy()
    frame['loan_income_ratio'] = frame.loan_amount / frame.annual_income
    columns = []
    for name, settings in spec.items():
        if isinstance(settings, list):
            columns.extend((frame[name] == category).to_numpy(dtype=float) for category in settings)
        else:
            columns.append((frame[name].to_numpy(dtype=float)-settings['mean'])/settings['scale'])
    return np.column_stack(columns)


def fit_transform(train, names):
    train = train.assign(loan_income_ratio=train.loan_amount/train.annual_income)
    return {n: sorted(train[n].unique().tolist()) if n in CATEGORY else
            {'mean':float(train[n].mean()), 'scale':float(train[n].std(ddof=0)) or 1.0} for n in names}


def stratified_split(y, seed=42):
    rng = np.random.default_rng(seed)
    sets = [[], [], []]
    for label in [0,1]:
        group = rng.permutation(np.flatnonzero(y == label))
        a,b = round(.7*len(group)), round(.85*len(group))
        for target, items in zip(sets, [group[:a],group[a:b],group[b:]], strict=True):
            target.extend(items)
    return [rng.permutation(indices) for indices in sets]


import torch
from torch import nn
import copy

torch.set_num_threads(1)


def fit(x,y,xv,yv,width,seed=42):
    """CPU, çift hassasiyet ve tam yığın ile eğitim."""
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    x,y,xv,yv=[torch.as_tensor(a,dtype=torch.float64) for a in (x,y,xv,yv)]
    dim=x.shape[1]
    net=(nn.Sequential(nn.Linear(dim,width),nn.ReLU(),nn.Linear(width,1))
         if width else nn.Sequential(nn.Linear(dim,1))).double()
    # NumPy deneyiyle aynı başlangıç noktası
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
        if width:
            net[0].weight.copy_(torch.from_numpy(rng.normal(0,np.sqrt(2/dim),(dim,width)).T))
            net[2].weight.copy_(torch.from_numpy(rng.normal(0,np.sqrt(1/width),(1,width))))
    opt=torch.optim.Adam([
        {'params':[p for p in net.parameters() if p.ndim==2],'weight_decay':.001},
        {'params':[p for p in net.parameters() if p.ndim==1]}],lr=.015)
    criterion=nn.BCEWithLogitsLoss()
    best_loss,best_epoch,history=float('inf'),0,[]
    for epoch in range(1,401):
        net.train()
        opt.zero_grad()
        loss=criterion(net(x).flatten(),y)
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            val=criterion(net(xv).flatten(),yv).item()
            train=criterion(net(x).flatten(),y).item()
        history.append([epoch,train,val])
        if val < best_loss-1e-5:
            best_loss,best_epoch=val,epoch
            best=copy.deepcopy(net.state_dict())
        if epoch-best_epoch>=45:
            break
    net.load_state_dict(best)
    return net,best_epoch,history


@torch.no_grad()
def predict(net,x):
    return torch.sigmoid(net(torch.as_tensor(x,dtype=torch.float64))).flatten().numpy()


def metrics(y,pred):
    tn,fp,fn,tp=[int(np.sum((y==a)&(pred==b))) for a,b in [(0,0),(0,1),(1,0),(1,1)]]
    f0=2*tn/max(1,2*tn+fp+fn)
    f1=2*tp/max(1,2*tp+fp+fn)
    denominator=np.sqrt(float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))
    return dict(accuracy=(tp+tn)/len(y),macro_f1=(f0+f1)/2,
                mcc=(tp*tn-fp*fn)/denominator if denominator else 0,
                matrix=[[tn,fp],[fn,tp]], recall_rejected=tn/max(1,tn+fp))


def main():
    data=ROOT/'loanapproval.csv'
    d=pd.read_csv(data)
    assert len(d)==1000 and d.applicant_id.is_unique and not d.isna().any().any()
    assert not d[RAW].duplicated().any() and (d.annual_income>0).all()
    y=d[TARGET].to_numpy()
    a,b,c=stratified_split(y)
    assert len(set(a)&set(b))==len(set(b)&set(c))==len(set(a)&set(c))==0
    results={}
    artifacts={}
    predictions={}
    for key, names, width in [('lr2',BASIC,0),('lr9',FULL,0),('mlp2',BASIC,16),('mlp9',FULL,16)]:
        spec=fit_transform(d.iloc[a],names)
        x,xv,xt=[encode(d.iloc[idx],spec) for idx in [a,b,c]]
        net,epoch,history=fit(x,y[a],xv,y[b],width)
        predictions[key]=(predict(net,xt)>=.5).astype(int)
        results[key]=metrics(y[c],predictions[key])
        results[key].update(epoch=epoch, params=sum(w.numel() for w in net.parameters()), inputs=x.shape[1])
        if key=='mlp9':
            weights=[net[0].weight.T,net[0].bias,net[2].weight.flatten(),net[2].bias]
            artifacts[key]={'spec':spec,'weights':[w.tolist() for w in weights]}
            pd.DataFrame(history,columns=['epoch','train_bce','validation_bce']).to_csv(ROOT/'egitim_egrisi.csv',index=False)
    (ROOT/'model.json').write_text(json.dumps(artifacts['mlp9'],ensure_ascii=False),encoding='utf-8')
    summary={'sizes':[len(i) for i in [a,b,c]],'counts':[np.bincount(y[i],minlength=2).tolist() for i in [a,b,c]],
             'sha256':hashlib.sha256(data.read_bytes()).hexdigest(),'results':results}
    (ROOT/'sonuclar.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    test=d.iloc[c].copy()
    for key, labels in predictions.items():
        test[f'{key}_tahmin']=labels
    test[['applicant_id',TARGET,*[f'{key}_tahmin' for key in predictions]]].to_csv(ROOT/'test_tahminleri.csv',index=False)
    picks=test.groupby(TARGET,sort=True).head(3)
    picks[RAW].to_csv(ROOT/'demo_girdi.csv',index=False)
    picks[['applicant_id',TARGET,'mlp9_tahmin']].to_csv(ROOT/'demo_cevap_anahtari.csv',index=False)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()


