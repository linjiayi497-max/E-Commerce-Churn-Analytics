# 客户流失预测与运营留存策略系统

这是一个面向互联网运营、用户运营、CRM、客户成功和数据分析岗位的端到端客户流失分析项目。项目基于 Telco Customer Churn 数据集，并提供备用模拟数据生成方案，完成客户流失预测、用户分群、SHAP 可解释性分析和运营留存策略设计。

## 项目定位

本项目关注三个业务问题：

1. 哪些客户更可能流失？
2. 流失风险背后的关键原因是什么？
3. 针对不同客户群体应该采取什么留存策略？

## 核心功能

- 数据获取与清洗：支持 Kaggle Telco Customer Churn 数据集；若无法下载，会自动生成结构相近的备用测试数据。
- 特征工程：处理客户合同、账单、服务使用、客户年限等变量。
- 流失预测：使用 XGBoost 训练客户流失模型。
- 模型解释：使用 SHAP 解释整体特征重要性和单个客户风险原因。
- 用户分群：结合流失概率和客户特征进行 KMeans 聚类。
- 留存策略：为不同客户群体输出运营建议和策略报告。
- 交互式看板：使用 Streamlit 展示客户风险、分群、策略 ROI 和用户明细。

## 项目结构

```text
.
|-- app/
|   `-- dashboard.py              # Streamlit 可视化看板
|-- src/
|   |-- download_data.py          # 数据下载或备用数据生成
|   |-- preprocess.py             # 数据预处理与特征工程
|   |-- train_model.py            # 模型训练与 SHAP 分析
|   `-- clustering.py             # 用户分群与留存策略
|-- data/                         # 原始数据与处理后数据
|-- reports/                      # 模型结果与策略报告
|-- requirements.txt
`-- README.md
```

## 快速开始

```bash
pip install -r requirements.txt
python src/download_data.py
python src/preprocess.py
python src/train_model.py
python src/clustering.py
streamlit run app/dashboard.py
```

## 适配岗位

- 互联网运营实习
- 用户运营实习
- CRM 运营实习
- 客户成功 / 客户留存分析实习
- 数据分析实习
- 商业分析实习

## 简历表达方向

可强调：

- 使用 XGBoost 和 SHAP 构建客户流失预测模型，识别高风险客户与主要流失驱动因素。
- 基于客户风险分数和行为特征进行用户分群，输出差异化留存策略。
- 搭建 Streamlit 看板支持运营人员查看客户风险、分群表现和留存策略 ROI。

## 面试可讲点

- 如何定义流失标签和观察窗口。
- 如何避免模型只追求准确率而忽视运营可执行性。
- SHAP 如何帮助解释客户流失原因。
- 用户分群如何转化为 CRM 动作。
- 留存策略如何评估投入产出比。

## 数据说明

主要数据来源为公开 Telco Customer Churn 数据集。若本地缺少 Kaggle API 配置，项目会生成备用模拟数据以保证流程可运行。

