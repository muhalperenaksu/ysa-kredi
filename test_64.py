"""Önceden incelenmiş test bölümünde ek karşılaştırma. Seçim için kullanılmaz."""
import egitim as e
import pandas as pd
import numpy as np

d = pd.read_csv(e.ROOT / 'loanapproval.csv')
y = d[e.TARGET].to_numpy()
a,b,c = e.stratified_split(y,42)
spec = e.fit_transform(d.iloc[a], e.FULL)
x,xv,xt = [e.encode(d.iloc[i],spec) for i in (a,b,c)]
ref = pd.read_csv(e.ROOT / 'test_tahminleri.csv')
out = d.iloc[c][['applicant_id',e.TARGET]].copy()
assert np.array_equal(out.applicant_id,ref.applicant_id)
runs = []
for seed in range(42,52):
    for width in (16,64):
        net,epoch,_ = e.fit(x,y[a],xv,y[b],width,seed)
        prob = e.predict(net,xt)
        pred = (prob>=.5).astype(int)
        m = e.metrics(y[c],pred)
        assert np.isclose(m['mcc'],np.corrcoef(y[c],pred)[0,1])
        runs.append(dict(seed=seed,width=width,epoch=epoch,**m))
        if seed==42:
            if width==16:
                assert np.array_equal(pred,ref.mlp9_tahmin)
            out[f'p{width}'] = prob
            out[f'y{width}'] = pred
            print(width,epoch,m,flush=True)
res = pd.DataFrame(runs)
res.to_csv(e.ROOT/'test_16_64.csv',index=False)
out.to_csv(e.ROOT/'tahmin_16_64.csv',index=False)
print(out[out.y16!=out.y64].to_string(index=False))
print(res.groupby('width')[['accuracy','macro_f1','mcc']].agg(['mean','std']).to_string())
print(res.pivot(index='seed',columns='width',values='macro_f1'))
