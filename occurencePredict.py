import os
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    balanced_accuracy_score
)
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    AdaBoostClassifier, ExtraTreesClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
import numpy as np
import warnings
warnings.filterwarnings("ignore", message="loaded more than 1 DLL from .libs")

# ===== NEW: SHAP imports =====
# pip install shap
import shap
import matplotlib.pyplot as plt

# ==============================
# 路径与数据
# ==============================
os.chdir('D:\\LiuWork\\L1lungFailure\\S2occur')
trainData = pd.read_csv("train_top.csv", index_col=0)
testData  = pd.read_csv("test_top.csv",  index_col=0)

target_col = "group"

# ==============================
# 特征/标签（明确 normal=0, rfpe=1）
# ==============================
X_train = trainData.drop(columns=[target_col])
y_train = trainData[target_col].map({"normal": 0, "rfpe": 1}).astype(int)

X_test  = testData.drop(columns=[target_col])
y_test  = testData[target_col].map({"normal": 0, "rfpe": 1}).astype(int)

feature_names = X_train.columns

# ==============================
# 模型 & 网格（5折CV）
# ==============================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "LDA": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LDA())
    ]),
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(probability=True, random_state=42))
    ]),
    "RandomForest": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(random_state=42, n_jobs=-1))
    ]),
    "GradientBoosting": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(random_state=42))
    ]),
    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier())
    ]),
    "DecisionTree": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", DecisionTreeClassifier(random_state=42))
    ]),
    "AdaBoost": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", AdaBoostClassifier(random_state=42))
    ]),
    "ExtraTrees": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", ExtraTreesClassifier(random_state=42, n_jobs=-1))
    ]),
}

param_grids = {
    "LDA": [
        {"clf__solver": ["svd"]},
        {"clf__solver": ["lsqr"], "clf__shrinkage": ["auto", None]},
    ],
    "SVM": {
        "clf__C": [0.5, 1, 2],
        "clf__gamma": ["scale", "auto"],
        "clf__kernel": ["rbf"],
    },
    "RandomForest": {
        "clf__n_estimators": [200, 500],
        "clf__max_depth": [None, 5, 10],
        "clf__min_samples_leaf": [1, 3],
    },
    "GradientBoosting": {
        "clf__n_estimators": [200, 500],
        "clf__learning_rate": [0.05, 0.1],
        "clf__max_depth": [2, 3],
    },
    "KNN": {
        "clf__n_neighbors": [3, 5, 7, 11],
        "clf__weights": ["uniform", "distance"],
        "clf__p": [1, 2],
    },
    "DecisionTree": {
        "clf__max_depth": [None, 5, 10],
        "clf__min_samples_split": [2, 5],
        "clf__min_samples_leaf": [1, 3],
    },
    "AdaBoost": {
        "clf__n_estimators": [200, 500],
        "clf__learning_rate": [0.05, 0.1, 0.5],
    },
    "ExtraTrees": {
        "clf__n_estimators": [200, 500],
        "clf__max_depth": [None, 5, 10],
        "clf__min_samples_leaf": [1, 3],
    },
}

# ==============================
# 训练与评估 + 保存最佳模型
# ==============================
all_metrics = []
pred_df = testData.copy()
best_models = {}

for name, pipe in models.items():
    print(f"\n=== Training {name} with 5-fold CV (scoring=f1) ===")
    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grids[name],
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=0
    )
    grid.fit(X_train, y_train)

    print(f"Best params for {name}: {grid.best_params_}")
    best_model = grid.best_estimator_
    best_models[name] = best_model

    # 测试集预测
    y_pred = best_model.predict(X_test)
    y_score = best_model.predict_proba(X_test)[:, 1]

    # 指标（含 Balanced Accuracy）
    acc   = accuracy_score(y_test, y_pred)
    bacc  = balanced_accuracy_score(y_test, y_pred)
    prec  = precision_score(y_test, y_pred, zero_division=0)
    rec   = recall_score(y_test, y_pred, zero_division=0)
    f1    = f1_score(y_test, y_pred, zero_division=0)
    auc   = roc_auc_score(y_test, y_score)

    all_metrics.append({
        "model": name,
        "auc": auc,
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "precision": prec,
        "recall": rec,
        "f1": f1
    })

    pred_df[f"pred_{name}"] = y_pred

metrics_df = pd.DataFrame(all_metrics).sort_values(by="f1", ascending=False)
print("\n===== 测试集指标汇总 =====")
print(metrics_df)
metrics_df.to_csv("metrics.csv", index=False, encoding="utf-8-sig")

# ==============================
# 变量重要性（仅 RandomForest；无条件计算）
# ==============================
rf_pipe = best_models["RandomForest"]
rf_scaler = rf_pipe.named_steps["scaler"]
rf_clf = rf_pipe.named_steps["clf"]

# 原生 Gini 重要性
imp = pd.Series(rf_clf.feature_importances_, index=feature_names, name="importance")
df_imp = imp.sort_values(ascending=False).reset_index().rename(columns={"index": "feature"})
df_imp["model"] = "RandomForest"
df_imp.to_csv("feature_importance_all_models.csv", index=False, encoding="utf-8-sig")
print("\n===== RandomForest Top20 重要特征（Gini）=====")
print(df_imp.head(20))

# ===== NEW: SHAP 解释性分析（TreeSHAP，仅 RF） =====
# 使用与训练一致的输入空间：对 X_test 做相同的标准化变换
X_test_scaled = rf_scaler.transform(X_test)

# 计算 SHAP 值（对二分类取正类索引 1）
explainer = shap.TreeExplainer(rf_clf)
shap_values = explainer.shap_values(X_test_scaled)

# 兼容不同 shap 版本：二分类时有时返回 list，有时返回 ndarray
if isinstance(shap_values, list):
    shap_pos = shap_values[1]  # 正类
else:
    # 若返回 ndarray，假设最后一列为正类贡献（某些版本返回 shape=(n_samples, n_features) 即直接是正类）
    shap_pos = shap_values

# 将特征名附着到矩阵，方便 downstream 处理
shap_df = pd.DataFrame(shap_pos, columns=feature_names, index=X_test.index)

# 导出 |SHAP| 的均值（全球重要性）
mean_abs_shap = shap_df.abs().mean().sort_values(ascending=False)
mean_abs_shap.to_csv("shap_mean_abs.csv", header=["mean_abs_shap"], encoding="utf-8-sig")

# --- 绘图：beeswarm summary ---
plt.figure()
shap.summary_plot(shap_pos, X_test_scaled, feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig("shap_summary_beeswarm.pdf", format="pdf", bbox_inches="tight")
plt.close()

# --- 绘图：bar summary ---
plt.figure()
shap.summary_plot(shap_pos, X_test_scaled, feature_names=feature_names, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig("shap_summary_bar.pdf", format="pdf", bbox_inches="tight")
plt.close()

# --- 绘图：dependence plot（针对 RF Gini 的第一重要特征）---
top_feature = df_imp.loc[0, "feature"]
plt.figure()
shap.dependence_plot(top_feature, shap_pos, X_test_scaled, feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig(f"shap_dependence_{top_feature}.pdf", format="pdf", bbox_inches="tight")
plt.close()

print("\nSHAP PDF files saved:")
print(" - shap_summary_beeswarm.pdf")
print(" - shap_summary_bar.pdf")
print(f" - shap_dependence_{top_feature}.pdf")
print(" - shap_mean_abs.csv")


# ==============================
# 保存最佳 RandomForest 模型
# ==============================
import joblib
rf_pipe = best_models["RandomForest"]
# 保存为 pkl 文件
joblib.dump(rf_pipe, "random_forest_model.pkl")
print("RandomForest 模型已保存为 random_forest_model.pkl")



# ==============================
# 保存精简版 requirements.txt（无 shap）
# ==============================
import importlib.metadata

core_pkgs = [
    "streamlit",
    "scikit-learn",
    "pandas",
    "numpy",
    "joblib",
    "matplotlib"
]

lines = []
for pkg in core_pkgs:
    try:
        ver = importlib.metadata.version(pkg)
        lines.append(f"{pkg}=={ver}")
    except importlib.metadata.PackageNotFoundError:
        print(f"⚠️ {pkg} not installed, skipped")

with open("requirements.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("精简版 requirements.txt 已保存，可以直接推送到 GitHub 部署。")
