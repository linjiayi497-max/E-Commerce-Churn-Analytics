import os
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

def generate_report(cluster_profiles, output_path):
    report_lines = ["# 智能用户分群与运营策略报告\n"]
    for cl_name, profile in cluster_profiles.items():
        report_lines.append(f"## 组别：{cl_name}\n")
        
        # 根据命名走不同模板
        if "高风险" in cl_name:
             desc = f"该群体平均流失概率极大（目前估计 {profile['churn_proba']:.2f}），在网时长相对较低且没有长期合约。对外界变动敏感度极高。"
             goal = "紧急止损，挽留客户，通过短期让利来换取长期生命周期。"
             strategies = [
                 "即时挽留与高频触达：发送含首月 5 折或定向减免的召回短信。",
                 "客服真人介入：对于高价值的疑似流失户安排人工专席外呼，解决痛点。",
                 "长效引导：设计免费享受 1 个月增值的包裹优惠，激励签订长期捆绑条约。"
             ]
             kpi = "首月留存率提高 20%，流失挽留优惠券核销率。"
             
        elif "高价值" in cl_name:
             desc = f"该群体在网时长久（平均大于 {profile['tenure']:.1f} 月），月均消费高（均值 {profile['MonthlyCharges']:.2f} ），拥有较多附加服务且流失意愿最低。是平台的主力利润贡献者。"
             goal = "提升忠诚度和满意度，促进口碑推荐与交叉带单。"
             strategies = [
                 "尊享服务权益：提供 VIP 快速响应专属客服通道及定期节日关怀。",
                 "增值交叉体验：赠送体验月度高级影视/宽带提速服务包。",
                 "裂变营销刺激：邀请好友注册及办理套餐得现金奖励或者直接免单（MGM）。"
             ]
             kpi = "NPS（净推荐值），老带新系数以及 ARPU 值增长率。"
             
        elif "新用户" in cl_name:
             desc = f"入网时间极短（均值仅 {profile['tenure']:.1f} 个月左右），处于能否转化为长期用户的观察期。由于未使用满长期服务，粘性偏脆。"
             goal = "加速用户达到 AHA 时刻，快速培养对系统服务的使用依赖。"
             strategies = [
                 "新客打卡奖励：设置首月每周阶梯签到/浏览任务。",
                 "沉浸式引导试用：提供前 7-15 天的热门增值产品无门槛试用，降低体验壁垒。",
                 "到期保级提醒：在首月或试用期结束前 3 天推发大幅满减续订券。"
             ]
             kpi = "第 2、3 个月续订留存率，核心附加服务激活率。"
             
        else: # 沉默用户
             desc = f"该群体在网有一定月数，但月均消费低（{profile['MonthlyCharges']:.2f}），附加订阅占比少。处在缺乏活力的隐形维系阶段。"
             goal = "活跃唤醒与兴趣诱发，尝试挖掘提升个人的 ARPU。"
             strategies = [
                 "低门槛促活：推送微小面额、甚至免费的超低价流量加餐包建立互动。",
                 "专属“升舱计划”：趁账单日投递仅针对老客户定制的超值套餐更迭计划。",
                 "互动调研：下发短平快的问卷抽奖或直接送福利换取满意度及流失原因反馈。"
             ]
             kpi = "月活增长情况（或最近3个月登录频次提升），活动触达转化率。"
             
        report_lines.append(f"**【群体特征描述】**：\n{desc}\n")
        report_lines.append(f"**【核心运营目标】**：\n{goal}\n")
        report_lines.append("**【具体运营策略】**：")
        for st in strategies:
            report_lines.append(f"- {st}")
        report_lines.append(f"\n**【KPI 建议指标】**：\n{kpi}\n\n---\n")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

def main():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_root, "data")
    
    telco_path = os.path.join(data_dir, "telco_churn.csv")
    proba_path = os.path.join(data_dir, "churn_proba.csv")
    
    print("[Clustering] 联合加载原始合并数据与预测概率...")
    raw_df = pd.read_csv(telco_path)
    proba_df = pd.read_csv(proba_path)
    df = pd.merge(raw_df, proba_df, on="customerID", how="inner")
    
    # 抽取规定聚类所需特征
    # tenure, MonthlyCharges, TotalCharges, churn_proba, Contract 编码值, NumAddonServices
    cluster_df = pd.DataFrame()
    cluster_df['tenure'] = df['tenure']
    cluster_df['MonthlyCharges'] = df['MonthlyCharges']
    
    tc = df['TotalCharges'].replace(r'^\s*$', np.nan, regex=True).astype(float)
    cluster_df['TotalCharges'] = tc.fillna(tc.median())
    
    cluster_df['churn_proba'] = df['churn_proba']
    
    contract_map = {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
    cluster_df['Contract_Enc'] = df['Contract'].map(contract_map)
    
    addons = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    addon_count = (df[addons] == 'Yes').sum(axis=1)
    cluster_df['NumAddonServices'] = addon_count
    
    feat_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'churn_proba', 'Contract_Enc', 'NumAddonServices']
    X = cluster_df[feat_cols].values
    
    # 特征缩放
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("[Clustering] KMeans Elbow Method 试探 2-8 维度...")
    inertias = []
    k_range = range(2, 9)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
        
    plt.figure(figsize=(6,4))
    plt.plot(list(k_range), inertias, marker='o', color='#5B6CEB')
    plt.title("Elbow Method For Optimal clusters (k)")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")
    plt.tight_layout()
    plt.savefig(os.path.join(data_dir, "kmeans_elbow.png"))
    plt.close()
    
    # 最终聚类 k=4
    print("[Clustering] 使用终局设定的 K=4 进行分群与评估...")
    km_final = KMeans(n_clusters=4, random_state=42, n_init=10)
    clusters = km_final.fit_predict(X_scaled)
    cluster_df['cluster'] = clusters
    
    cluster_means = cluster_df.groupby('cluster')[feat_cols].mean()
    print("群组重心数据探索：\n", cluster_means)
    
    cluster_name_map = {}
    cluster_profiles = {}
    
    for c in range(4):
        c_mean = cluster_means.loc[c]
        c_prob = c_mean['churn_proba']
        c_tenure = c_mean['tenure']
        c_charge = c_mean['MonthlyCharges']
        
        # 判断并分发特定语义 Name
        if c_prob >= 0.45:
            name = "高风险流失用户"
        elif c_tenure < 18:
            name = "新用户潜力群"
        elif c_charge >= 65:
            name = "高价值留存用户"
        else:
            name = "低价值沉默用户"
            
        cluster_name_map[c] = name
        cluster_profiles[name] = c_mean.to_dict()
        
    cluster_df['cluster_name'] = cluster_df['cluster'].map(cluster_name_map)
    df['cluster'] = cluster_df['cluster']
    df['cluster_name'] = cluster_df['cluster_name']
    df['NumAddonServices'] = cluster_df['NumAddonServices']
    
    print("[Clustering] 计算主成分 PCA 降为二维绘图使用...")
    pca = PCA(n_components=2, random_state=42)
    pca_comps = pca.fit_transform(X_scaled)
    df['pca_1'] = pca_comps[:, 0]
    df['pca_2'] = pca_comps[:, 1]
    
    # 绘制 Plotly 
    fig = px.scatter(
        df, x='pca_1', y='pca_2', color='cluster_name',
        hover_data=['customerID', 'tenure', 'MonthlyCharges', 'churn_proba'],
        color_discrete_map={
            "高风险流失用户": "#FF6B6B",      # 警告红
            "新用户潜力群": "#FFD166",        # 新人橙
            "高价值留存用户": "#51CF66",      # 商业绿
            "低价值沉默用户": "#ADB5BD"       # 沉默灰
        },
        title="用户分群 PCA 二维降维可视化"
    )
    fig.write_html(os.path.join(data_dir, "cluster_scatter.html"))
    
    out_csv = os.path.join(data_dir, "users_clustered.csv")
    df.to_csv(out_csv, index=False)
    
    report_md = os.path.join(data_dir, "cluster_report.md")
    generate_report(cluster_profiles, report_md)
    print(f"[Clustering] 全部分群结果及报表皆已落地。 ({out_csv}, {report_md})")

if __name__ == "__main__":
    main()
