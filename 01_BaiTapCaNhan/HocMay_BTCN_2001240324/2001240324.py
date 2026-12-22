import time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_val_score, validation_curve
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             accuracy_score, f1_score, ConfusionMatrixDisplay)

SEED = 324
np.random.seed(SEED)

def save(name):
    plt.tight_layout(); plt.savefig(name, dpi=150); plt.close()

df = pd.read_csv("BTCN_2001240324.csv")
num = [c for c in df.columns if c != "nhan"]
print("So hang, so cot:", df.shape); print(df.dtypes)

inv = pd.DataFrame({
    "khuyet": df.isna().sum(), "ti_le_%": (df.isna().mean()*100).round(2),
    "khac_nhau": df.nunique()})
stats = df[num].agg(["min", "max", "mean", "median", "std"]).T
inv = inv.join(stats.round(4))
print(inv.to_string()); inv.to_csv("A_kiem_ke.csv")
print("Ban ghi trung:", df.duplicated().sum())

q1, q3 = df[num].quantile(.25), df[num].quantile(.75)
iqr = q3 - q1
m_iqr = (df[num] < q1 - 1.5*iqr) | (df[num] > q3 + 1.5*iqr)
m_z = ((df[num] - df[num].mean()) / df[num].std()).abs() > 3
print(pd.DataFrame({"IQR": m_iqr.sum(), "Z>3": m_z.sum(), "ca_hai": (m_iqr & m_z).sum()}))

df[num].hist(bins=40, figsize=(12, 7))
for ax in plt.gcf().axes:
    ax.set_xlabel("Gia tri (mm/200 hoac gam/200)"); ax.set_ylabel("So mau (con)")
save("h1_histogram.png")
df[num].boxplot(figsize=(10, 5)); plt.xlabel("Dac trung"); plt.ylabel("Gia tri (mm/200 hoac gam/200)"); save("h2_boxplot.png")

clean = df.drop_duplicates().copy()
clean.loc[clean["Diameter"] > 1, "Diameter"] = np.nan
clean.loc[clean["Whole weight"] > 3, "Whole weight"] = np.nan
clean = clean[clean["Height"] > 0].reset_index(drop=True)
print("So hang sau xu ly:", len(clean))

corr = clean[num].corr()
plt.figure(figsize=(7, 6)); plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="He so tuong quan r")
plt.xticks(range(len(num)), num, rotation=45, ha="right"); plt.yticks(range(len(num)), num)
for i in range(len(num)):
    for j in range(len(num)):
        plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
plt.xlabel("Dac trung"); plt.ylabel("Dac trung"); save("h3_tuong_quan.png")
plt.scatter(clean["Length"], clean["Height"], s=6, alpha=.4)
plt.xlabel("Length (mm/200)"); plt.ylabel("Height (mm/200)"); save("h4_scatter.png")
clean["nhan"].value_counts().plot.bar(); plt.xlabel("Lop"); plt.ylabel("So mau (con)"); save("h5_nhan.png")
print(clean["nhan"].value_counts(normalize=True))

def pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)

X, y = clean[[c for c in num if c != "Height"]], clean["Height"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=SEED)
regs = {"Linear": LinearRegression()}
for a in [0.1, 1, 10]: regs[f"Ridge a={a}"] = Ridge(alpha=a)
for a in [0.0001, 0.001, 0.01]: regs[f"Lasso a={a}"] = Lasso(alpha=a, max_iter=20000)
rows, preds = [], {}
for name, m in regs.items():
    p = pipe(m); t = time.perf_counter(); p.fit(Xtr, ytr); t = time.perf_counter() - t
    preds[name] = pred = p.predict(Xte)
    cv = -cross_val_score(pipe(m), Xtr, ytr, scoring="neg_root_mean_squared_error",
                          cv=KFold(5, shuffle=True, random_state=SEED))
    mse = mean_squared_error(yte, pred)
    rows.append([name, mse, np.sqrt(mse), mean_absolute_error(yte, pred), r2_score(yte, pred),
                 cv.mean(), cv.std(), t])
reg = pd.DataFrame(rows, columns=["mo_hinh","MSE","RMSE","MAE","R2","CV_RMSE","CV_std","giay"])
print(reg.round(6).to_string(index=False)); reg.to_csv("B_hoi_quy.csv", index=False)

best = reg.loc[reg["CV_RMSE"].idxmin(), "mo_hinh"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(yte, preds[best], s=8); ax[0].plot([yte.min(), yte.max()]*1, [yte.min(), yte.max()], "r")
ax[0].set_xlabel("Height that (mm/200)"); ax[0].set_ylabel("Height du doan (mm/200)"); ax[0].set_title(best)
ax[1].scatter(preds[best], yte - preds[best], s=8); ax[1].axhline(0, color="r")
ax[1].set_xlabel("Height du doan (mm/200)"); ax[1].set_ylabel("Phan du (mm/200)"); save("B_du_doan_phan_du.png")

X, y = clean[num], clean["nhan"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=SEED, stratify=y)
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
clfs = {"Logistic": LogisticRegression(max_iter=1000),
        "KNN k=21": KNeighborsClassifier(21),
        "RandomForest": RandomForestClassifier(200, min_samples_leaf=5, random_state=SEED)}
rows = []
for name, m in clfs.items():
    acc = cross_val_score(pipe(m), Xtr, ytr, cv=skf, scoring="accuracy")
    f1 = cross_val_score(pipe(m), Xtr, ytr, cv=skf, scoring="f1_macro")
    p = pipe(m); t = time.perf_counter(); p.fit(Xtr, ytr); t = time.perf_counter() - t
    pred = p.predict(Xte)
    rows.append([name, acc.mean(), acc.std(), f1.mean(), f1.std(),
                 accuracy_score(yte, pred), f1_score(yte, pred, average="macro"), t])
    ConfusionMatrixDisplay.from_predictions(yte, pred); plt.title(name)
    plt.xlabel("Nhan du doan"); plt.ylabel("Nhan that"); save(f"C_cm_{name.split()[0]}.png")
clf = pd.DataFrame(rows, columns=["mo_hinh","CV_acc","CV_acc_std","CV_f1","CV_f1_std","test_acc","test_f1","giay"])
print(clf.round(4).to_string(index=False)); clf.to_csv("C_phan_lop.csv", index=False)

ks = [1, 3, 5, 11, 21, 41, 81, 151, 301]
tr, va = validation_curve(pipe(KNeighborsClassifier()), Xtr, ytr,
    param_name="kneighborsclassifier__n_neighbors", param_range=ks, cv=skf, scoring="accuracy")
plt.plot(ks, tr.mean(1), "o-", label="Huan luyen"); plt.plot(ks, va.mean(1), "o-", label="Kiem dinh cheo")
plt.xscale("log"); plt.xlabel("So lang gieng k"); plt.ylabel("Do chinh xac (ti le)"); plt.legend(); save("D_kiem_chung.png")
print(pd.DataFrame({"k": ks, "train": tr.mean(1).round(4), "cv": va.mean(1).round(4)}).to_string(index=False))
