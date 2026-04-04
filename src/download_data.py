import os
import uuid
import random
import numpy as np
import pandas as pd

def generate_dummy_data(output_path: str):
    """
    生成 1000 条测试用的流失结构等价数据。
    """
    print(f"正在生成 1000 条测试数据...")
    n_samples = 1000
    
    np.random.seed(42)
    random.seed(42)
    
    customerID = [str(uuid.uuid4())[:18] for _ in range(n_samples)]
    gender = np.random.choice(['Male', 'Female'], n_samples)
    SeniorCitizen = np.random.choice([0, 1], n_samples, p=[0.8, 0.2])
    Partner = np.random.choice(['Yes', 'No'], n_samples)
    Dependents = np.random.choice(['Yes', 'No'], n_samples)
    tenure = np.random.randint(0, 73, n_samples)
    PhoneService = np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1])
    MultipleLines = np.random.choice(['No phone service', 'No', 'Yes'], n_samples)
    InternetService = np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples)
    OnlineSecurity = np.random.choice(['No', 'Yes', 'No internet service'], n_samples)
    OnlineBackup = np.random.choice(['No', 'Yes', 'No internet service'], n_samples)
    DeviceProtection = np.random.choice(['No', 'Yes', 'No internet service'], n_samples)
    TechSupport = np.random.choice(['No', 'Yes', 'No internet service'], n_samples)
    StreamingTV = np.random.choice(['No', 'Yes', 'No internet service'], n_samples)
    StreamingMovies = np.random.choice(['No', 'Yes', 'No internet service'], n_samples)
    Contract = np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples)
    PaperlessBilling = np.random.choice(['Yes', 'No'], n_samples)
    PaymentMethod = np.random.choice([
        'Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'
    ], n_samples)
    MonthlyCharges = np.round(np.random.uniform(18.0, 118.0, n_samples), 2)
    
    TotalCharges = []
    for t, m in zip(tenure, MonthlyCharges):
        if t == 0:
            TotalCharges.append(" ") # 还原真实数据总消费含空格情况
        else:
            TotalCharges.append(str(round(t * m + np.random.uniform(-5, 5), 2)))
            
    Churn = np.random.choice(['Yes', 'No'], n_samples, p=[0.26, 0.74])
    
    df = pd.DataFrame({
        'customerID': customerID,
        'gender': gender,
        'SeniorCitizen': SeniorCitizen,
        'Partner': Partner,
        'Dependents': Dependents,
        'tenure': tenure,
        'PhoneService': PhoneService,
        'MultipleLines': MultipleLines,
        'InternetService': InternetService,
        'OnlineSecurity': OnlineSecurity,
        'OnlineBackup': OnlineBackup,
        'DeviceProtection': DeviceProtection,
        'TechSupport': TechSupport,
        'StreamingTV': StreamingTV,
        'StreamingMovies': StreamingMovies,
        'Contract': Contract,
        'PaperlessBilling': PaperlessBilling,
        'PaymentMethod': PaymentMethod,
        'MonthlyCharges': MonthlyCharges,
        'TotalCharges': TotalCharges,
        'Churn': Churn
    })
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f" Dummy 测试数据生成成功并保存至: {output_path}")


def download_data():
    """
    优先通过 Kaggle CLI 下载数据，回退时使用模拟数据。
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_root, "data")
    os.makedirs(data_dir, exist_ok=True)
    
    final_output_path = os.path.join(data_dir, "telco_churn.csv")
    
    if os.path.exists(final_output_path):
        print(f"数据文件已存在于 {final_output_path}，跳过下载。")
        return
        
    try:
        print("尝试通过 kagglehub 获取真实数据集...")
        import kagglehub
        import shutil
        
        # 内置您的专属长 Token 进行过权保证
        os.environ['KAGGLE_API_TOKEN'] = "KGAT_d1c73d3f126029cb9bb0397c1e6513e5"
        download_path = kagglehub.dataset_download("blastchar/telco-customer-churn")
        print("数据集下载成功。")
        
        # 官方数据集内部文件全名为 WA_Fn-UseC_-Telco-Customer-Churn.csv
        actual_download_name = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
        downloaded_file = os.path.join(download_path, actual_download_name)
        
        if os.path.exists(downloaded_file):
            shutil.copy(downloaded_file, final_output_path)
            print(f"已将其提取为标准路径: {final_output_path}")
            return
        elif not os.path.exists(final_output_path):
            raise FileNotFoundError("未发现预期的文件解压内容。")
            
    except Exception as e:
        print(f"[警告] Kaggle 数据下载失败原因：{e}")
        print("进入保底流程，降级生成包含 1000 条记录的假预设 Dummy 数据集...")
        generate_dummy_data(final_output_path)


if __name__ == "__main__":
    download_data()
