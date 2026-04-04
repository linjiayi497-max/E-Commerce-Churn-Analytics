# 客户流失预测与运营策略系统

本项目是一个端到端的用户流失分析平台，包含：预测模型、用户分群、交互式 Dashboard 三个模块。
基于 Telco Customer Churn 数据集，致力于通过可解释的机器学习技术诊断用户流失原因，并基于分群提出有效的智能运营留存策略。

## 快速开始

### 1. 环境准备与依赖安装
确保您的环境为 Python 3.10+。执行以下命令安装依赖：
```bash
pip install -r requirements.txt
```

### 2. 数据准备与获取
真实数据集采用 Kaggle 的 [Telco Customer Churn 数据集](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)。
通过 CLI 下载真实数据需要配置 Kaggle API Key。
- Kaggle API Key 获取方式：访问 kaggle.com → Settings/Account → Create New Token。
- 下载的 `kaggle.json` 需放置于对应系统的用户目录（Windows: `C:\Users\<Username>\.kaggle\kaggle.json`，Mac/Linux: `~/.kaggle/kaggle.json`）。

运行准备脚本自动获取或生成初始数据：
```bash
python src/download_data.py
```
> ⚠️ 提示：若未成功配置 API Key，脚本将作为备用方案为您自动生成 1000 条结构等价、流失率接近 26% 的 Dummy 测试数据，以保证项目流程后续依旧可跑通。

## 运行步骤

请按照以下顺序执行模块脚本：

**Step 1: 数据预处理**
执行数据清洗、特征构建和编码操作，产出全量待聚类及部分待训练的格式化样本。
```bash
python src/preprocess.py
```

**Step 2: 模型训练与分析**
使用 XGBoost 训练并由 TreeExplainer(SHAP) 解析单体及整体特征，预计算出并落盘每一名用户的流失概率。
```bash
python src/train_model.py
```

**Step 3: 用户特征聚类**
将原特征库与流失概率结合使用 K-Means 进行分群，提供用户群体落盘，并在同目录下附带一版运营策略建议 Markdown 报告。
```bash
python src/clustering.py
```

**Step 4: 启动可视化 Dashboard 面板**
利用 Streamlit 浏览全库预测指标、分析单用户风险，使用投资模拟器计算策略ROI。
```bash
streamlit run app/dashboard.py
```

## 模型性能与展示 (占位)
- 预测模型性能：待本轮模型训练完成后填入如 AUC、F1-Score 等关键指标。
- Dashboard 截图预留：待启动服务后补充截图。
