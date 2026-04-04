import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import shap
import os
import matplotlib.pyplot as plt

# -- 页面配置 --
st.set_page_config(page_title="客户流失与运营策略分析大盘", layout="wide")

# -- 辅助函数：统一UI色彩 --
COLORS = {"primary": "#5B6CEB", "warn": "#FF6B6B", "success": "#51CF66"}
CLUSTER_COLORS = {
    "高风险流失用户": "#FF6B6B",
    "新用户潜力群": "#FFD166",
    "高价值留存用户": "#51CF66",
    "低价值沉默用户": "#ADB5BD"
}

# --- 数据加载缓存区 ---
@st.cache_data
def load_data():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_root, "data")
    
    df_cluster = pd.read_csv(os.path.join(data_dir, "users_clustered.csv"))
    df_processed = pd.read_csv(os.path.join(data_dir, "processed_data.csv"))
    shap_vals = np.load(os.path.join(data_dir, "shap_values.npy"))
    
    report_md = ""
    report_path = os.path.join(data_dir, "cluster_report.md")
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            report_md = f.read()
            
    summary_img_path = os.path.join(data_dir, "shap_summary_plot.png")
    
    # 修复原始 CSV 中 TotalCharges 等列可能为 object 类型导致 mean() 失败的问题
    for col in ['TotalCharges', 'MonthlyCharges', 'tenure', 'churn_proba', 'NumAddonServices']:
        if col in df_cluster.columns:
            df_cluster[col] = pd.to_numeric(df_cluster[col], errors='coerce')
    df_cluster['TotalCharges'] = df_cluster['TotalCharges'].fillna(df_cluster['TotalCharges'].median())
    
    return df_cluster, df_processed, shap_vals, report_md, summary_img_path

@st.cache_resource
def load_model_and_explainer():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(project_root, "models", "xgb_model.pkl")
    model = joblib.load(model_path)
    explainer = shap.TreeExplainer(model)
    return model, explainer

df_cluster, df_processed, shap_vals, report_md, summary_img_path = load_data()
model, explainer = load_model_and_explainer()


# ===============================
# 导航切页
# ===============================
st.sidebar.title("🧠 智客营观测站")
tabs_options = ["📊 大盘总览", "🔮 流失预警分析", "👥 用户画像与分群", "🎯 增收策略模拟器"]
selected_tab = st.sidebar.radio("导航菜单", tabs_options)


if selected_tab == "📊 大盘总览":
    st.title("📊 全局业务状态总览")
    st.markdown("通过关键指标透视全局概貌，快速了解当前订阅状态与流失基本盘。")
    
    # 顶部 4 指标卡
    total_users = len(df_cluster)
    churn_users = len(df_cluster[df_cluster['Churn'] == 'Yes'])
    churn_rate = churn_users / total_users
    avg_mc = df_cluster['MonthlyCharges'].mean()
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("总订阅用户数", f"{total_users:,}")
    col2.metric("已流失数 (历史)", f"{churn_users:,}")
    col3.metric("大盘流失率", f"{churn_rate*100:.1f}%")
    col4.metric("平均月客单价 (ARPU)", f"¥ {avg_mc:.1f}")
    
    st.divider()
    
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("平台流失预测概率全景分布")
        # Plotly Histogram
        fig1 = px.histogram(df_cluster, x="churn_proba", nbins=50, 
                            color_discrete_sequence=[COLORS["primary"]],
                            labels={'churn_proba': '预测流失概率 (Churn Probability)'})
        st.plotly_chart(fig1, use_container_width=True)
        
    with c2:
        st.subheader("当前客群漏斗占比")
        # Plotly Pie Chart
        fig2 = px.pie(df_cluster, names='cluster_name', color='cluster_name',
                      color_discrete_map=CLUSTER_COLORS, hole=0.3)
        fig2.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig2, use_container_width=True)
        
    st.subheader("时效抗性：在网时长与流失率的关系")
    # 流失率 vs Tenure
    df_line = df_cluster.copy()
    df_line['tenure_bin'] = pd.cut(df_line['tenure'], bins=range(0, 75, 6), right=False)
    # 取 'Yes' 比例
    churn_map = {'Yes': 1, 'No': 0}
    df_line['churn_num'] = df_line['Churn'].map(churn_map)
    line_data = df_line.groupby('tenure_bin', observed=True)['churn_num'].mean().reset_index()
    line_data['tenure_bin_str'] = line_data['tenure_bin'].astype(str)
    
    fig3 = px.line(line_data, x="tenure_bin_str", y="churn_num", markers=True,
                   labels={'tenure_bin_str': '在网月数 (区间)', 'churn_num': '历史流失率'})
    fig3.update_traces(line_color=COLORS['warn'])
    st.plotly_chart(fig3, use_container_width=True)


elif selected_tab == "🔮 流失预警分析":
    st.title("预警监控室")
    
    with st.expander("筛选控制台", expanded=True):
        col_f1, col_f2 = st.columns(2)
        threshold = col_f1.slider("流失红线概率阈值", min_value=0.0, max_value=1.0, value=0.5, step=0.01)
        contracts = df_cluster['Contract'].unique().tolist()
        sel_contract = col_f2.multiselect("合同类型筛选", contracts, default=contracts)
        
    # 表格过滤
    risk_df = df_cluster[(df_cluster['churn_proba'] >= threshold) & (df_cluster['Contract'].isin(sel_contract))]
    risk_df_display = risk_df[['customerID', 'churn_proba', 'cluster_name', 'Contract', 'MonthlyCharges', 'tenure']] \
        .sort_values('churn_proba', ascending=False)
        
    st.subheader(f"⚠️ 高危触达清单 (共发现 {len(risk_df)} 名待挽留用户)")
    st.dataframe(risk_df_display, use_container_width=True, height=200)
    
    st.divider()
    
    c1, c2 = st.columns([1,1])
    with c1:
        st.subheader("大盘因子重要性排行")
        # Bar Plot Plotly
        mean_abs_shap = np.abs(shap_vals).mean(axis=0)
        X_cols = df_processed.drop(['customerID', 'Churn'], axis=1).columns
        top10_idx = np.argsort(mean_abs_shap)[-10:]
        top10_vals = mean_abs_shap[top10_idx]
        top10_names = X_cols[top10_idx]
        
        fig4 = px.bar(x=top10_vals, y=top10_names, orientation='h',
                      labels={'x': 'Mean |SHAP Value| (全局影响推力)', 'y': '特征'},
                      color_discrete_sequence=[COLORS['primary']])
        st.plotly_chart(fig4, use_container_width=True)

    with c2:
        st.subheader("全局特征影响蜂群图 (SHAP Summary)")
        st.image(summary_img_path, use_container_width=True)
        
    st.divider()
    
    st.subheader("单用户级流失因果追查 (Waterfall)")
    user_to_explain = st.selectbox("搜索或选择一位用户的 ID 进行把脉", df_cluster['customerID'].head(500).tolist())
    if st.button("开始诊脉"):
        idx = df_processed.index[df_processed['customerID'] == user_to_explain][0]
        X_single = df_processed.drop(['customerID', 'Churn'], axis=1).iloc[[idx]]
        shap_expl = explainer(X_single)
        
        fig_waterfall, ax = plt.subplots(figsize=(8, 5))
        # 汉字可能会报警，故去除强标题或用英文字体
        shap.plots.waterfall(shap_expl[0], show=False)
        st.pyplot(fig_waterfall)


elif selected_tab == "👥 用户画像与分群":
    st.title("智能人群探视引擎")
    
    c1, c2 = st.columns([1.5, 1])
    with c1:
        st.subheader("降维映射下的虚拟人群聚落 (PCA-2D)")
        fig_pca = px.scatter(
            df_cluster, x='pca_1', y='pca_2', color='cluster_name',
            hover_data=['customerID', 'tenure', 'MonthlyCharges', 'churn_proba'],
            color_discrete_map=CLUSTER_COLORS,
            opacity=0.6
        )
        st.plotly_chart(fig_pca, use_container_width=True)
        
    with c2:
        st.subheader("跨世代簇群能力雷达图")
        # 分群均值
        feat_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'churn_proba', 'NumAddonServices']
        mean_df = df_cluster.groupby('cluster_name')[feat_cols].mean()
        
        # 为了雷达图正常展现，必须做0-1或等比缩放
        from sklearn.preprocessing import minmax_scale
        scaled_mean = pd.DataFrame(minmax_scale(mean_df), columns=feat_cols, index=mean_df.index)
        
        fig_radar = go.Figure()
        for idx, row in scaled_mean.iterrows():
            fig_radar.add_trace(go.Scatterpolar(
                r=row.values.tolist(),
                theta=feat_cols,
                fill='toself',
                name=idx,
                marker=dict(color=CLUSTER_COLORS.get(idx, "#000"))
            ))
        fig_radar.update_layout(polar=dict(radialaxis=dict(visible=False, range=[0, 1])),
                                margin=dict(l=40, r=40, t=20, b=20))
        st.plotly_chart(fig_radar, use_container_width=True)
        
    st.subheader("族群指标白皮书对照")
    st.dataframe(df_cluster.groupby('cluster_name')[feat_cols].mean().round(2), use_container_width=True)
    
    st.divider()
    st.subheader("专家级建议：业务增长赋能策略")
    selected_cluster = st.selectbox("查阅该族群的《AI运营锦囊》", list(CLUSTER_COLORS.keys()))
    
    # 简单的文本切片展现
    lines = report_md.split('\n')
    is_target_section = False
    section_content = []
    
    for l in lines:
        if l.startswith("## ") and l != f"## 组别：{selected_cluster}":
            if is_target_section:
                break
        if l == f"## 组别：{selected_cluster}":
            is_target_section = True
            
        if is_target_section:
            section_content.append(l)
            
    st.info("\n".join(section_content).replace('## ', '### '))


elif selected_tab == "🎯 增收策略模拟器":
    st.title("留存大攻坚 —— ROI投资收益模拟器")
    st.markdown("计算对潜在流失用户的干预投入及挽回收益")
    
    # 获取默认值
    high_risk_users = df_cluster[df_cluster['cluster_name'] == "高风险流失用户"]
    risk_count = len(high_risk_users)
    avg_revenue = df_cluster['MonthlyCharges'].mean()
    
    with st.form("roi_form"):
        col1, col2 = st.columns(2)
        discount_rate = col1.slider("向触达户送去的特权折扣力度(%)", 0, 50, 20) / 100.0
        reach_pct = col2.slider("我们打算短信/电话触达高风险人员的比例(%)", 0, 100, 50) / 100.0
        
        col3, col4 = st.columns(2)
        success_rate = col3.slider("乐观期望：优惠触达后的留存转化率(%)", 5, 40, 15) / 100.0
        ltv_months = col4.number_input("挽留计算收益周期 (月数)", min_value=1, max_value=24, value=12)
        
        submitted = st.form_submit_button("运行财务测算局")
        
    if submitted:
        # 指标计算
        target_users = risk_count * reach_pct
        saved_users = target_users * success_rate
        
        # 策略成本 = 所有打出去的折扣（只有留存的人会用折扣？假设给所有人都打出短信成本基本为0，这里的特权折扣发放在留存/购买时抵扣）
        # 这里定义成本 = “预期发放折扣力度 * 挽回后的首笔/总抵扣等价金”。为简单化：
        # 这里定义优惠券是“一次性首月抵扣券”，只有留存下来的人使用了。
        cost_per_succ = avg_revenue * discount_rate
        total_cost = saved_users * cost_per_succ
        
        # 挽回收入 = 挽回的人接下去的贡献
        total_winback_revenue = saved_users * avg_revenue * ltv_months
        
        roi = (total_winback_revenue - total_cost) / total_cost if total_cost > 0 else 0
        
        cc1, cc2, cc3, cc4 = st.columns(4)
        cc1.metric("被拯救的用户数", f"~ {int(saved_users)} 人")
        cc2.metric("营销投放预估成本", f"¥ {total_cost:,.0f}")
        cc3.metric("保级带来的未来金矿", f"¥ {total_winback_revenue:,.0f}")
        cc4.metric("财务计算 ROI", f"{roi:.1f} X", delta="稳赚不赔" if roi > 0 else "血本无归")
        
        st.divider()
        
        r1, r2 = st.columns([1, 1.2])
        with r1:
            # 瀑布图
            fig_waterfall = go.Figure(go.Waterfall(
                name="Revenue Flow",
                orientation="v",
                measure=["relative", "relative", "total"],
                x=["营销优惠支出 (抵扣额)", f"{ltv_months}个月 LTV新进收入", "净赚收益计算 (投资回报)"],
                textposition="outside",
                text=[f"-¥{total_cost/10000:.1f}w", f"+¥{total_winback_revenue/10000:.1f}w", f"¥{(total_winback_revenue - total_cost)/10000:.1f}w"],
                y=[-total_cost, total_winback_revenue, total_winback_revenue - total_cost],
                connector={"line": {"color": "rgb(63, 63, 63)"}},
                decreasing={"marker": {"color": COLORS['warn']}},
                increasing={"marker": {"color": COLORS['success']}},
                totals={"marker": {"color": COLORS['primary']}}
            ))
            fig_waterfall.update_layout(title="一期策略行动：盈亏账本分解")
            st.plotly_chart(fig_waterfall, use_container_width=True)
            
        with r2:
            st.markdown("#### 活动力度脱敏测试 (动态敏感性分析图)")
            # 敏感性曲线，不同触达率对应不同的折扣度
            sim_discounts = np.arange(0.00, 0.51, 0.05)
            sim_reaches = [0.2, 0.5, 0.8, 1.0]
            
            sim_data = []
            for r in sim_reaches:
                for d in sim_discounts:
                    s_tcu = risk_count * r
                    s_saved = s_tcu * success_rate
                    s_cost = s_saved * avg_revenue * d
                    s_rev = s_saved * avg_revenue * ltv_months
                    if s_cost <= 0.1:
                        s_roi = 0  # 避免除以0
                    else:
                        s_roi = (s_rev - s_cost) / s_cost
                    sim_data.append({'Discount_Pct': d*100, 'Reach_Pct': f"{int(r*100)}%", 'ROI': s_roi})
                    
            sim_df = pd.DataFrame(sim_data)
            fig_sens = px.line(sim_df, x='Discount_Pct', y='ROI', color='Reach_Pct', markers=True,
                               labels={'Discount_Pct': '给予的流失折返优惠力度(%)', 'ROI': 'ROI(倍数)'},
                               title="当优惠力度变化时，不同打捞触及面下的ROI边界曲线")
            
            st.plotly_chart(fig_sens, use_container_width=True)
