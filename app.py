"""
财报质量体检器 —— 网页版
运行：在项目文件夹的终端输入   streamlit run app.py
需要安装：pip install streamlit plotly（其余依赖和命令行版相同）
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import stage2_health_check as hc

st.set_page_config(page_title="财报质量体检器", page_icon="🩺", layout="wide")

INDUSTRIES = ["不确定/其他", "消费", "制造", "医药", "地产", "科技"]
TABLE_LABELS = {
    "cash": "货币资金", "ar": "应收（含票据）", "inventory": "存货",
    "short_loan": "短期借款", "noncur_1y": "一年内到期非流动负债",
    "revenue": "营业总收入", "cost": "营业成本",
    "net_profit": "净利润", "cfo": "经营现金流净额",
}


# ------------------------------------------------------------------
# 取数（带缓存：同一家公司一小时内不重复计算）
# ------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def analyze(code: str, industry: str, refresh: bool):
    ind_arg = None if industry == INDUSTRIES[0] else industry
    return hc.run(code, refresh=refresh, quiet=True, industry=ind_arg)


# ------------------------------------------------------------------
# 画图
# ------------------------------------------------------------------
def trend_chart(r: dict) -> go.Figure:
    rule = r["rule"]
    s = r["series"].tail(5).astype(float)
    cap = rule.get("cap")
    if cap is not None:                                  # 太大的数画图没意义（如茅台没有短债）
        s = s.replace([np.inf, -np.inf], cap).clip(upper=cap)
    else:
        s = s.replace([np.inf, -np.inf], np.nan)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[str(y) for y in s.index], y=s.values,
                             mode="lines+markers", name=r["name"]))
    g, y = rule["green"], rule["yellow"]
    levels = [(g, "green", "绿灯线"), (y, "orange", "黄灯线")]
    if rule["direction"] == "abs_lower_better":          # 涨跌都算异常，上下各画一组线
        levels += [(-g, "green", ""), (-y, "orange", "")]
    for value, color, label in levels:
        fig.add_hline(y=value, line_dash="dash", line_color=color,
                      annotation_text=label, annotation_position="top left")
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="年份", showlegend=False)
    fig.update_xaxes(type="category")                    # 年份按分类显示，避免出现 2021.5
    return fig


# ------------------------------------------------------------------
# 页面
# ------------------------------------------------------------------
st.title("🩺 财报质量体检器")
st.caption("输入A股公司代码，自动计算6项财报质量指标，亮红黄绿灯，并告诉你下一步该翻年报哪一部分。"
           "异常定位工具，不构成投资建议。")

with st.sidebar:
    st.header("输入")
    code = st.text_input("股票代码（6位数字）", value="600519")
    industry = st.selectbox("行业", INDUSTRIES,
                            help="选地产后，应收风险和存货风险会显示“不适用”，因为地产的收入确认方式特殊。")
    refresh = st.checkbox("重新联网获取（忽略缓存）")
    clicked = st.button("开始体检", type="primary")
    st.markdown("---")
    st.caption("⚠️ 暂不支持银行、保险、券商等金融类公司。第一次查询一家公司需要联网，约30秒。")

if clicked:
    st.session_state["query"] = (code, industry, refresh)

if "query" not in st.session_state:
    st.info("在左侧输入股票代码，点击“开始体检”。例如：600519（贵州茅台）、000333（美的集团）、600436（片仔癀）。")
    st.stop()

q_code, q_industry, q_refresh = st.session_state["query"]

try:
    with st.spinner("正在获取并计算……第一次查询需要约30秒"):
        table, ind, results = analyze(q_code, q_industry, q_refresh)
except hc.FinancialCompanyError as e:
    st.warning(str(e))
    st.stop()
except Exception as e:
    st.error(f"运行失败：{e}")
    st.caption("可能原因：代码输入有误、网络问题，或数据接口变动。可以稍后重试。")
    st.stop()

# ---------- 总览 ----------
latest = ind.index[-1]
st.subheader(f"{hc.to_em_symbol(q_code)} · 最新年报：{latest} 年")

n_red = sum(r["light"] == hc.RED for r in results)
n_yellow = sum(r["light"] == hc.YELLOW for r in results)
n_green = sum(r["light"] == hc.GREEN for r in results)
n_grey = sum(r["light"] == hc.GREY for r in results)
c1, c2, c3, c4 = st.columns(4)
c1.metric("🔴 红灯", n_red)
c2.metric("🟡 黄灯", n_yellow)
c3.metric("🟢 绿灯", n_green)
c4.metric("⚪ 不适用", n_grey)

cols = st.columns(3)
for i, r in enumerate(results):
    with cols[i % 3]:
        with st.container(border=True):
            st.markdown(f"**{r['light']} {r['name']}**")
            st.markdown(f"### {hc.fmt_value(r['value'], r['rule'])}")
            st.caption(r["rule"]["formula"])

st.info("💡 红灯不代表财务造假，只代表值得翻年报附注多看一眼。")

# ---------- 指标明细 ----------
st.subheader("指标明细与趋势")
for r in results:
    with st.expander(f"{r['light']} {r['name']}：{hc.fmt_value(r['value'], r['rule'])}",
                     expanded=(r["light"] == hc.RED)):
        st.write(r["text"])
        st.caption(f"计算方式：{r['rule']['formula']}")
        st.plotly_chart(trend_chart(r))

# ---------- 原始数据 ----------
with st.expander("查看整理后的年度数据（单位：亿元）"):
    show = (table / 1e8).round(2).rename(columns=TABLE_LABELS)
    st.dataframe(show.sort_index(ascending=False))

st.caption("数据来源：东方财富（经 akshare 获取），仅使用年报数据。阈值为初始参考值，已用29家A股公司的分布做过初步检查。"
           "指标只能提示异常，原因需要结合年报附注判断。")
