"""Gizli katman genişliği deneyi. Seçim ölçütü ortalama doğrulama makro F1."""
import pandas as pd
import egitim as e

data = pd.read_csv(e.ROOT / "loanapproval.csv")
y = data[e.TARGET].to_numpy()
a, b, _ = e.stratified_split(y, seed=42)
spec = e.fit_transform(data.iloc[a], e.FULL)
x, xv = [e.encode(data.iloc[idx], spec) for idx in (a, b)]
rows = []
for width in (4, 8, 16, 32, 64, 128):
    for seed in range(42, 52):
        net, epoch, history = e.fit(x, y[a], xv, y[b], width, seed)
        metrics = e.metrics(y[b], e.predict(net, xv) >= 0.5)
        _, train, val = history[epoch - 1]
        params = sum(p.numel() for p in net.parameters())
        assert params == 17 * width + 1
        rows.append(dict(width=width, seed=seed, params=params,
                         epoch=epoch, stop=len(history),
                         train_bce=train, val_bce=val, gap=val-train,
                         accuracy=metrics["accuracy"], macro_f1=metrics["macro_f1"],
                         mcc=metrics["mcc"]))
    print(width, flush=True)
df = pd.DataFrame(rows)
df.to_csv(e.ROOT / "noron_60.csv", index=False)
summary = df.groupby("width").mean().drop(columns="seed")
summary["sd_f1"] = df.groupby("width").macro_f1.std()
summary.to_csv(e.ROOT / "noron_ozet.csv")
print(summary.round(4).to_string())
print("En yüksek ortalama F1:", summary.macro_f1.idxmax())
