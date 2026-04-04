import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

def main():
    """
    负责加载原始数据，执行清洗、特征工程与特征标准化，并输出模型所需的训练与验证集结构
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_root, "data")
    input_file = os.path.join(data_dir, "telco_churn.csv")
    
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"缺失原始数据文件 {input_file}，请先运行 src/download_data.py")
        
    print(f"[Preprocess] 正在加载数据：{input_file}")
    df = pd.read_csv(input_file)
    
    # 1. 缺失值处理: TotalCharges 含有空格，转为 float 后填充中位数
    print("[Preprocess] 处理缺失值...")
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(r'^\s*$', np.nan, regex=True))
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
    
    # 2. 目标变量编码
    print("[Preprocess] 编码目标变量 Churn...")
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # 3. 特征工程
    print("[Preprocess] 构建业务衍生特征 AvgMonthlyCharges 与 ChargeChangeRatio...")
    # 避免除零，如果 tenure 为 0，默认 Avg = MonthlyCharges
    df['AvgMonthlyCharges'] = np.where(df['tenure'] > 0, df['TotalCharges'] / df['tenure'], df['MonthlyCharges'])
    # 计算当前月供 相对于在网期间总均值的偏离度
    df['ChargeChangeRatio'] = df['MonthlyCharges'] / df['AvgMonthlyCharges']
    df['ChargeChangeRatio'] = df['ChargeChangeRatio'].fillna(1.0) # 如果极端情况也补1
    
    # 把 ID 单独立在一边
    customer_ids = df['customerID'].copy()
    df.drop('customerID', axis=1, inplace=True)
    
    # 4. 类别特征编码
    print("[Preprocess] 执行类别特征哑变量分解与二元变量的 Label Encoding...")
    binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
    
    le = LabelEncoder()
    for col in binary_cols:
        if df[col].dtype == 'object':
            df[col] = le.fit_transform(df[col])
            
    # 对于多分类执行 get_dummies
    multi_cat_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 
                      'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 
                      'Contract', 'PaymentMethod']
    
    df = pd.get_dummies(df, columns=multi_cat_cols, drop_first=False)
    # 对于 boolean 的 get_dummies 需要转成 0 和 1 (pandas 最新表现)
    for col in df.columns:
        if df[col].dtype == bool:
            df[col] = df[col].astype(int)
            
    # 加回 ID 以便聚类保存可溯源
    df.insert(0, 'customerID', customer_ids)
    
    # 5. 标准化数值特征
    print("[Preprocess] 标准化处理连续型数值特征...")
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'AvgMonthlyCharges', 'ChargeChangeRatio']
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])
    
    # 落盘完整数据 (For Clustering Dashboard 等后续组件全量使用)
    processed_path = os.path.join(data_dir, "processed_data.csv")
    df.to_csv(processed_path, index=False)
    print(f"[Preprocess] 完整处理后的全样本保存完毕: {processed_path}")
    
    # 保存 Scaler
    models_dir = os.path.join(project_root, "models")
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    
    # 6. 分割训练与验证集
    X = df.drop(['customerID', 'Churn'], axis=1)
    y = df['Churn']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("[Preprocess] 切出留出测试集 (test_size=0.2, random_state=42)")
    X_train.to_csv(os.path.join(data_dir, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(data_dir, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(data_dir, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(data_dir, "y_test.csv"), index=False)
    
    print("[Preprocess] 完成! Shape 记录如下:")
    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"X_test:  {X_test.shape}, y_test:  {y_test.shape}")

if __name__ == "__main__":
    main()
