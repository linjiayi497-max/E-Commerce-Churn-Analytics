import os
import pandas as pd
import numpy as np
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import shap

def print_metrics(y_true, y_pred, y_pred_proba):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred_proba)
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"AUC-ROC  : {auc:.4f}")
    return acc, prec, rec, f1, auc

def main():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_root, "data")
    
    # 1. 载入数据集
    print("[Train] 正在加载训练与测试特征集...")
    X_train = pd.read_csv(os.path.join(data_dir, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(data_dir, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(data_dir, "y_train.csv")).values.ravel()
    y_test = pd.read_csv(os.path.join(data_dir, "y_test.csv")).values.ravel()
    
    # 载入完整数据以计算所有库内用户的 churn_proba 以及计算整体 SHAP
    full_data = pd.read_csv(os.path.join(data_dir, "processed_data.csv"))
    X_all = full_data.drop(['customerID', 'Churn'], axis=1)
    
    # 2. 模型训练与评估
    neg_count = np.sum(y_train == 0)
    pos_count = np.sum(y_train == 1)
    scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1
    print(f"[Train] 类别不平衡权重 scale_pos_weight = {scale_pos_weight:.2f}")
    
    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='logloss'
    )
    
    # 5折交叉验证
    print("[Train] 执行 5 倍交叉验证对于 AUC 分析...")
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
    print(f"[Train] Mean CV AUC: {np.mean(cv_scores):.4f} +/- {np.std(cv_scores):.4f}")
    
    print("[Train] 使用全量训练集最终拟合...")
    model.fit(X_train, y_train)
    
    print("[Train] 测试集评估结果:")
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    print_metrics(y_test, y_pred, y_pred_proba)
    
    # 3. 保存模型与全库预测
    models_dir = os.path.join(project_root, "models")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "xgb_model.pkl")
    joblib.dump(model, model_path)
    
    all_probas = model.predict_proba(X_all)[:, 1]
    churn_proba_df = pd.DataFrame({
        'customerID': full_data['customerID'],
        'churn_proba': all_probas
    })
    churn_proba_df.to_csv(os.path.join(data_dir, "churn_proba.csv"), index=False)
    print("[Train] 已输出每个用户的预测流失概率到了 data/churn_proba.csv")
    
    # 4. 图表环节
    print("[Train] 绘制混淆矩阵与 ROC 图...")
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(data_dir, "confusion_matrix.png"))
    plt.close()
    
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='#5B6CEB', label=f'AUC = {roc_auc_score(y_test, y_pred_proba):.4f}')
    plt.plot([0, 1], [0, 1], color='#FF6B6B', linestyle='--')
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(data_dir, "roc_curve.png"))
    plt.close()
    
    # 5. SHAP 归因解释
    print("[Train] TreeExplainer 构建，并解释全集特征 (这将耗费数秒)...")
    explainer = shap.TreeExplainer(model)
    # 对于 XGBoost，它能直接接受 DataFrame，并输出 array 给 shap_values
    shap_values = explainer.shap_values(X_all)
    # 缓存为 np
    np.save(os.path.join(data_dir, "shap_values.npy"), shap_values)
    
    # 生成 Explanation 对象以便执行 Waterfall
    shap_expl = explainer(X_all)
    
    plt.figure()
    shap.summary_plot(shap_values, X_all, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(data_dir, "shap_summary_plot.png"))
    plt.close()
    
    plt.figure()
    shap.summary_plot(shap_values, X_all, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(data_dir, "shap_bar_plot.png"))
    plt.close()
    
    # 最高风险单用户的 Waterfall
    highest_risk_idx = np.argmax(all_probas)
    plt.figure(figsize=(10, 6))
    from matplotlib import rcParams
    rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans'] # 增加中文字体支撑避免部分警告
    shap.plots.waterfall(shap_expl[highest_risk_idx], show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(data_dir, "shap_waterfall_plot.png"))
    plt.close()
    
    # Top 10 Feature
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_10_idx = np.argsort(mean_abs_shap)[-10:][::-1]
    features_cols = X_all.columns
    print("\n[Train] ⚠️ Top 10 最重要流失驱动因素:")
    for rank, i in enumerate(top_10_idx, 1):
        print(f"  {rank}. {features_cols[i]:<25} : {mean_abs_shap[i]:.4f}")
        
    print("[Train] 所有处理并作图完成。")

if __name__ == "__main__":
    main()
