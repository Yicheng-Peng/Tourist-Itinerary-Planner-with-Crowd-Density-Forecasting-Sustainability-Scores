"""
🗺️ 绿途智游 — 景区人流预测与可持续旅行推荐系统
==================================================
Streamlit 前端 · Global-Local Deep Learning Framework

Usage:
    pip install streamlit pandas numpy plotly
    streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import os, glob, json
from datetime import datetime, timedelta

# ============================================================
# 页面配置
# ============================================================
st.set_page_config(
    page_title="绿途智游 · 景区人流预测",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CSS
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@300;400;500;600;700&family=Noto+Serif+SC:wght@400;600;700&display=swap');
    :root {
        --g700:#2E7D32; --g600:#388E3C; --g500:#43A047;
        --g400:#66BB6A; --g300:#81C784; --g200:#A5D6A7;
        --g100:#C8E6C9; --g50:#E8F5E9;
    }
    .stApp { background: #f4f9f4; }
    .main .block-container { max-width: 1200px; padding-top: 1.5rem; }
    .js-plotly-plot text { fill: #000 !important; opacity: 1 !important; }

    section[data-testid="stSidebar"] { background: #FFFFFF !important; }
    section[data-testid="stSidebar"] > div:first-child { background: #FFFFFF !important; }
    section[data-testid="stSidebar"] [data-testid="stSidebarHeader"],
    section[data-testid="stSidebar"] header { background: #FFFFFF !important; }
    section[data-testid="stSidebar"] * { color: #333 !important; }
    section[data-testid="stSidebar"] h2 { font-family:'Noto Serif SC',serif !important; color:#2E7D32 !important; font-size:1.15rem !important; }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label,
    section[data-testid="stSidebar"] [data-testid="stRadio"] label span,
    section[data-testid="stSidebar"] [data-testid="stRadio"] label p {
        color:#333 !important; font-family:'Noto Sans SC' !important; font-size:0.92rem !important; font-weight:500 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"],
    section[data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"] span {
        color:#2E7D32 !important; font-weight:600 !important;
    }
    section[data-testid="stSidebar"] hr { border-color:#E8F5E9 !important; }

    [data-baseweb="select"] > div, [data-baseweb="select"] > div > div {
        background-color:#FFF !important; border-color:#A5D6A7 !important; color:#333 !important;
    }
    [data-baseweb="select"] span, [data-baseweb="select"] input { color:#1a1a1a !important; }
    [data-baseweb="popover"], [data-baseweb="menu"], ul[role="listbox"], ul[role="listbox"] li {
        background-color:#FFF !important; color:#333 !important;
    }
    ul[role="listbox"] li:hover { background-color:#E8F5E9 !important; }
    [data-baseweb="tag"] { background-color:#43A047 !important; }
    [data-baseweb="tag"] span { color:#FFF !important; }

    [data-testid="stMetricLabel"] label, [data-testid="stMetricLabel"] p { color:#555 !important; }
    [data-testid="stMetricValue"] div { color:#1a1a1a !important; font-weight:700 !important; }
    [data-testid="stMetricDelta"] div { color:#2E7D32 !important; }

    .hero {
        background: linear-gradient(135deg, #2E7D32 0%, #43A047 50%, #81C784 100%);
        padding:2rem 2.5rem; border-radius:14px; margin-bottom:1.5rem; position:relative; overflow:hidden;
    }
    .hero::after { content:''; position:absolute; top:-60px; right:-40px; width:260px; height:260px; background:radial-gradient(circle,rgba(255,255,255,0.12) 0%,transparent 70%); border-radius:50%; }
    .hero h1 { font-family:'Noto Serif SC'; font-size:1.85rem; font-weight:700; color:#FFF !important; margin:0 0 .25rem 0; text-shadow:0 1px 4px rgba(0,0,0,.15); }
    .hero p { font-family:'Noto Sans SC'; font-size:.95rem; color:rgba(255,255,255,.88) !important; margin:0; }

    .mrow { display:flex; gap:1rem; margin-bottom:1.5rem; flex-wrap:wrap; }
    .mc { flex:1; min-width:160px; background:#FFF; border-radius:14px; padding:1.1rem 1.3rem; box-shadow:0 1px 8px rgba(46,125,50,.07); border-top:3px solid #43A047; transition:transform .2s; }
    .mc:hover { transform:translateY(-2px); box-shadow:0 3px 18px rgba(46,125,50,.12); }
    .mc .ml { font-family:'Noto Sans SC'; font-size:.75rem; color:#777; font-weight:500; }
    .mc .mv { font-family:'Noto Serif SC'; font-size:1.7rem; font-weight:700; color:#2E7D32; margin:.15rem 0; }
    .mc .md { font-family:'Noto Sans SC'; font-size:.78rem; color:#43A047; font-weight:500; }
    .mc.sky { border-top-color:#42A5F5; } .mc.sky .mv { color:#1565C0; }
    .mc.amb { border-top-color:#F59E0B; } .mc.amb .mv { color:#D97706; }

    .st2 { font-family:'Noto Serif SC'; font-size:1.25rem; font-weight:600; color:#2E7D32; margin:1.8rem 0 .8rem; padding-bottom:.45rem; border-bottom:2px solid #A5D6A7; }

    .pc { background:#FFF; border-radius:10px; padding:1rem 1.2rem; box-shadow:0 1px 8px rgba(46,125,50,.07); margin-bottom:.7rem; border-left:4px solid #43A047; transition:all .2s; }
    .pc:hover { box-shadow:0 3px 18px rgba(46,125,50,.12); transform:translateX(2px); }
    .pc .pn { font-family:'Noto Serif SC'; font-size:1.05rem; font-weight:600; color:#1a1a1a; }
    .pc .pt { font-family:'Noto Sans SC'; font-size:.82rem; color:#999; }
    .pc .pm { display:flex; gap:.8rem; margin-top:.45rem; align-items:center; flex-wrap:wrap; }
    .bd { display:inline-block; padding:.12rem .55rem; border-radius:20px; font-size:.72rem; font-weight:600; }
    .bd-l { background:#E8F5E9; color:#2E7D32; } .bd-m { background:#FFF8E1; color:#D97706; } .bd-h { background:#FFEBEE; color:#C62828; }

    .dc { background:#FFF; border-radius:10px; padding:.9rem 1rem; box-shadow:0 1px 8px rgba(46,125,50,.07); border-top:3px solid #66BB6A; margin-bottom:.5rem; min-height:120px; }
    .dc .dn { font-family:'Noto Serif SC'; font-weight:600; color:#1a1a1a; font-size:.95rem; }
    .dc .dtt { color:#999; font-size:.78rem; margin-bottom:.4rem; }
    .dc .dr { display:flex; justify-content:space-between; font-size:.8rem; }

    .pref-panel { background:#FFF; border:1px solid #E8F5E9; border-radius:14px; padding:1.2rem 1.5rem; box-shadow:0 1px 8px rgba(46,125,50,.07); margin-bottom:1rem; }
    .pref-panel .pref-title { font-family:'Noto Serif SC'; font-weight:600; color:#2E7D32; font-size:1rem; margin-bottom:.6rem; }
    .pref-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:.8rem; }
    .pref-item { background:#f4f9f4; border-radius:10px; padding:.7rem .9rem; text-align:center; }
    .pref-item .pi-label { font-size:.72rem; color:#777; margin-bottom:.15rem; }
    .pref-item .pi-value { font-family:'Noto Serif SC'; font-weight:600; color:#1a1a1a; font-size:1rem; }
    .pref-item .pi-note  { font-size:.7rem; color:#43A047; margin-top:.1rem; }

    .filter-bar { background:#E8F5E9; border-radius:10px; padding:.7rem 1.2rem; margin-bottom:1rem; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:.5rem; }
    .filter-bar .fb-item { font-size:.82rem; color:#2E7D32; font-weight:500; }
    .filter-bar .fb-num { font-weight:700; font-size:1rem; color:#1a1a1a; }

    .stButton > button { background:linear-gradient(135deg,#2E7D32,#43A047) !important; color:#FFF !important; border:none !important; border-radius:8px !important; font-weight:600 !important; padding:.5rem 2rem !important; }
    .stButton > button:hover { box-shadow:0 4px 16px rgba(46,125,50,.3) !important; }
    .stTabs [data-baseweb="tab"] { color:#555 !important; font-weight:500 !important; }
    .stTabs [aria-selected="true"] { color:#2E7D32 !important; font-weight:600 !important; }
    #MainMenu, footer, .stDeployButton { display:none !important; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# 数据加载
# ============================================================
@st.cache_data
def load_data():
    d = {}
    for k, p in {
        'poi_dim':'result_data/poi_dim.csv', 'eligible':'result_data/eligible_pois.csv',
        'sustainability':'result_data/pois_with_sustainability.csv',
        'crowd_status':'result_data/step6_poi_status_latest.csv',
        'recommendations':'result_data/step6_recommendation_latest.csv',
        'model_comparison':'result_data/step5_3_model_comparison.csv',
        'ridge_metrics':'result_data/step5_metrics.csv',
        'exog':'result_data/exog_daily_city.csv',
    }.items():
        if os.path.exists(p): d[k] = pd.read_csv(p)
    for pat, k in [('outputs/forecast_*.csv','forecast'),('outputs/recommendations_*.csv','daily_recs')]:
        fs = sorted(glob.glob(pat))
        if fs: d[k] = pd.read_csv(fs[-1])
    return d

data = load_data()

# ============================================================
# 工具函数
# ============================================================
def fcol(df, cands, default=None):
    for c in cands:
        if c in df.columns: return c
    return default or df.columns[0]

def detect_date(df):
    for c in df.columns:
        if 'date' in c.lower():
            try: pd.to_datetime(df[c].iloc[:3]); return c
            except: continue
    return None

def clabel(lv):
    return {'Low':'低','Medium':'中','High':'高','low':'低','medium':'中','high':'高'}.get(lv, str(lv))

def ccolor(v):
    if v < 0.15: return '#2E7D32','低'
    elif v < 0.4: return '#D97706','中'
    return '#C62828','高'

PW = {"solo":0.7,"couple":0.6,"family":0.5,"group":0.5}
PCN = {"solo":"独行","couple":"情侣","family":"家庭","group":"团队"}
TCN_ = {"public":"公共交通","mixed":"混合出行","private":"自驾"}
DCN = {"half_day":"半日游","full_day":"全日游","multi_day":"多日游"}
DM = {"half_day":2,"full_day":4,"multi_day":5}
WD_CN = ['周一','周二','周三','周四','周五','周六','周日']

# ============================================================
# 景区智能分类系统
# ============================================================
# 用户可选的兴趣类别
ICN_FULL = {
    "temple":      "寺庙/宗教",
    "museum":      "博物馆/展馆",
    "park":        "公园/花园",
    "ancient":     "古城/古镇/古街",
    "monument":    "纪念碑/纪念馆",
    "nature":      "自然山水",
    "zoo":         "动物园/水族馆",
    "theme_park":  "主题乐园",
    "cultural":    "人文景观",
    "lake_river":  "湖泊/滨水",
}

# 关键词 → 类别映射（每个POI可多标签）
_TAG_RULES = [
    ("temple",    ["寺","庙","观","殿","教堂","清真","禅","祠","宫"]),
    ("museum",    ["博物","展览","纪念馆","科技馆","美术馆","陈列","故居","遗址","文化园"]),
    ("park",      ["公园","花园","植物","绿地","森林公园","郊野","湿地"]),
    ("ancient",   ["古城","古镇","古街","古村","老街","古巷","老城","古道","牌坊","历史文化街"]),
    ("monument",  ["纪念碑","纪念塔","纪念","革命","烈士","起义","解放"]),
    ("nature",    ["山","峰","岭","崖","峡","瀑","溪","洞","石窟","石林","岩","地质","雪山","草原"]),
    ("zoo",       ["动物","野生","水族","海洋","海底","极地","海昌"]),
    ("theme_park",["乐园","欢乐","游乐","方特","欢乐谷","长隆","水世界","水上","嬉戏","梦幻"]),
    ("cultural",  ["影视","文化","艺术","创意","民俗","风情","非遗","书院","塔","楼","阁","城墙","故里"]),
    ("lake_river",["湖","海","湾","滩","河","江","水","泉","池","岛","洲","滨"]),
]

@st.cache_data
def classify_poi(name: str) -> list:
    """根据景区名称推断所属类别（可多标签）"""
    tags = set()
    name = str(name)
    for tag_id, keywords in _TAG_RULES:
        for kw in keywords:
            if kw in name:
                tags.add(tag_id)
                break
    # 如果一个标签都没有, 根据通用特征分配
    if not tags:
        # 含"景区""风景"的归自然山水+人文
        if any(k in name for k in ["景区","风景","旅游"]):
            tags = {"nature", "cultural"}
        else:
            tags = {"cultural"}  # 最宽泛的兜底
    return sorted(tags)


def build_recommendation_pool():
    """
    构建推荐池: 50个eligible POIs × 7天预测 = ~350条
    而非仅使用28条recommendations
    """
    pool = None

    # 优先用 forecast (50 POIs × 7 days)
    if 'forecast' in data and 'eligible' in data:
        fc = data['forecast'].copy()
        el = data['eligible'].copy()

        fc_poi = fcol(fc, ['poi_name','poi_id','name'])
        el_poi = fcol(el, ['poi_name','poi_id','name'])
        el_city = fcol(el, ['city','城市'])

        # 确保 eligible 有城市信息
        city_map = {}
        if el_city in el.columns:
            city_map = dict(zip(el[el_poi], el[el_city]))

        fc_date = detect_date(fc)
        fc_pred = fcol(fc, ['y_pred','crowd_pred','predicted_crowd','y_pred_effective','crowd_index'])

        if fc_date and fc_poi and fc_pred:
            pool = fc.copy()
            pool['_date'] = pd.to_datetime(pool[fc_date], errors='coerce')
            pool['_poi'] = pool[fc_poi]
            pool['_pred'] = pool[fc_pred]
            pool['_city'] = pool['_poi'].map(city_map).fillna('')

            # 加入 eco_score（从 sustainability）
            if 'sustainability' in data:
                sus = data['sustainability']
                sp = fcol(sus, ['poi_name','poi_id'])
                se = fcol(sus, ['eco_score'])
                if sp in sus.columns and se in sus.columns:
                    eco_map = dict(zip(sus[sp], sus[se]))
                    pool['_eco'] = pool['_poi'].map(eco_map).fillna(70)
                else:
                    pool['_eco'] = 70
            else:
                pool['_eco'] = 70

            pool['_tags'] = pool['_poi'].apply(classify_poi)

    # 退而求其次: daily_recs 或 recommendations
    if pool is None:
        for key in ['daily_recs', 'recommendations']:
            if key in data:
                src = data[key].copy()
                pc = fcol(src, ['poi_name','poi_id','name'])
                cc = fcol(src, ['city','城市'])
                dc = detect_date(src)
                yc = fcol(src, ['y_pred','crowd_pred','predicted_crowd','crowd_index','y_pred_effective'])
                ec = fcol(src, ['eco_score'])
                pool = src.copy()
                pool['_poi'] = pool[pc]
                pool['_city'] = pool[cc] if cc in pool.columns else ''
                pool['_pred'] = pool[yc] if yc in pool.columns else 0
                pool['_eco'] = pool[ec] if ec in pool.columns else 70
                if dc and dc in pool.columns:
                    pool['_date'] = pd.to_datetime(pool[dc], errors='coerce')
                pool['_tags'] = pool['_poi'].apply(classify_poi)
                break

    return pool


# ============================================================
# 侧边栏 — logo 在最上面
# ============================================================
with st.sidebar:
    # Logo 在最上面
    for p in ['logo.png','logo.png']:
        if os.path.exists(p):
            st.image(p, width=300)
            break

    st.markdown("## 🗺️ 导航")
    page = st.radio(
        "选择页面",
        ["🏠 系统总览", "📊 预测探索", "🎯 智能推荐",
         "🌿 可持续评估", "🌤️ 气象查询"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("## 🎛️ 出行偏好")
    st.markdown(
        '<div style="background:#E8F5E9;border-radius:8px;padding:.45rem .7rem;margin-bottom:.6rem;font-size:.76rem;color:#2E7D32;line-height:1.5;">'
        '💡 此偏好将实时作用于「🎯 智能推荐」页面的筛选排序，修改后自动生效。'
        '</div>',
        unsafe_allow_html=True,
    )

    travel_party = st.selectbox("👥 出行人群", list(PCN), format_func=lambda x: PCN[x])
    transport = st.selectbox("🚌 交通方式", list(TCN_), format_func=lambda x: TCN_[x], index=1)
    duration = st.selectbox("⏱️ 行程时长", list(DCN), format_func=lambda x: DCN[x], index=1)
    interests = st.multiselect(
        "❤️ 兴趣偏好（可多选）",
        list(ICN_FULL.keys()),
        format_func=lambda x: ICN_FULL[x],
        default=["nature", "park", "ancient"],
    )

    st.markdown("---")
    st.markdown(
        f"<div style='text-align:center;color:#999;font-size:.72rem;line-height:1.5;'>"
        f"绿途智游 v3 · {datetime.now().strftime('%Y-%m-%d')}<br>"
        f"Global-Local 深度学习框架</div>",
        unsafe_allow_html=True,
    )

w_crowd = PW.get(travel_party, 0.6)
w_eco = 1.0 - w_crowd
max_pois = DM.get(duration, 4)


# ============================================================
# 🏠 系统总览
# ============================================================
if page == "🏠 系统总览":
    st.markdown('<div class="hero"><h1>🗺️ 绿途智游 · 景区人流预测系统</h1><p>基于 Global-Local 深度学习的客流密度预测与可持续旅行推荐</p></div>', unsafe_allow_html=True)

    ne = len(data.get('eligible', pd.DataFrame()))
    nc = "—"
    if 'eligible' in data:
        cc = fcol(data['eligible'],['city','城市'])
        if cc in data['eligible'].columns: nc = data['eligible'][cc].nunique()

    st.markdown(f'''<div class="mrow">
        <div class="mc"><div class="ml">入选景区数</div><div class="mv">{ne}</div><div class="md">从 441 个景区中筛选</div></div>
        <div class="mc sky"><div class="ml">覆盖城市</div><div class="mv">{nc}</div><div class="md">横跨 18 个省份</div></div>
        <div class="mc"><div class="ml">最优模型 R²</div><div class="mv">0.9739</div><div class="md">TCN · 5 折交叉验证</div></div>
        <div class="mc amb"><div class="ml">平均生态评分</div><div class="mv">80.3</div><div class="md">百分制 · 50 个景区</div></div>
    </div>''', unsafe_allow_html=True)

    cL, cR = st.columns([3,2])
    with cL:
        st.markdown('<div class="st2">📋 推荐景区排行</div>', unsafe_allow_html=True)
        if 'recommendations' in data:
            for _, r in data['recommendations'].head(8).iterrows():
                pn = r.get('poi_name', r.get('poi_id',''))
                ct = r.get('city','')
                cv = r.get('y_pred_effective', r.get('crowd_index',0))
                ec = r.get('eco_score',70)
                lv = r.get('crowd_level_absolute','Low')
                sc = r.get('preference_score',0)
                lcn = clabel(lv)
                bc = 'bd-l' if 'Low' in str(lv) else ('bd-m' if 'Med' in str(lv) else 'bd-h')
                st.markdown(f'<div class="pc"><div class="pn">{pn}</div><div class="pt">📍 {ct}</div><div class="pm"><span class="bd {bc}">{lcn}</span><span style="font-size:.82rem;color:#555;">拥挤度: {cv:.3f} · 生态: {ec:.0f}/100 · 综合: {sc:.3f}</span></div></div>', unsafe_allow_html=True)
        else:
            st.info("请先运行 step6 生成推荐数据。")

    with cR:
        st.markdown('<div class="st2">🏆 模型对比</div>', unsafe_allow_html=True)
        if 'model_comparison' in data:
            try:
                import plotly.graph_objects as go
                mc = data['model_comparison']; ms = mc.iloc[:,0].tolist()
                vc = fcol(mc,['Val R² (mean)','val_r2_mean']); vs = mc[vc].tolist()
                fig = go.Figure(go.Bar(x=ms,y=vs,marker_color=['#42A5F5','#66BB6A','#2E7D32'][:len(ms)],
                    text=[f"{v:.4f}" for v in vs],textposition='outside',
                    textfont=dict(size=13,color='#000',family='Noto Sans SC')))
                fig.update_layout(height=300,margin=dict(l=30,r=15,t=25,b=45),yaxis_title="验证集 R²",yaxis_range=[0,1.12],
                    plot_bgcolor='rgba(0,0,0,0)',paper_bgcolor='rgba(0,0,0,0)',font=dict(family="Noto Sans SC",color='#000'))
                fig.update_yaxes(gridcolor='#E8F5E9')
                st.plotly_chart(fig, use_container_width=True)
            except ImportError: st.dataframe(data['model_comparison'])

        st.markdown('<div class="st2">🌿 生态评分分布</div>', unsafe_allow_html=True)
        if 'sustainability' in data:
            ec = fcol(data['sustainability'],['eco_score'])
            if ec in data['sustainability'].columns:
                try:
                    import plotly.express as px
                    fig2 = px.histogram(data['sustainability'],x=ec,nbins=10,color_discrete_sequence=['#66BB6A'],labels={ec:'生态评分'})
                    fig2.update_layout(height=200,margin=dict(l=30,r=15,t=10,b=40),showlegend=False,
                        plot_bgcolor='rgba(0,0,0,0)',paper_bgcolor='rgba(0,0,0,0)',font=dict(family="Noto Sans SC",color='#000'),
                        xaxis_title="生态评分",yaxis_title="景区数量")
                    fig2.update_yaxes(gridcolor='#E8F5E9')
                    st.plotly_chart(fig2, use_container_width=True)
                except ImportError: pass


# ============================================================
# 📊 预测探索
# ============================================================
elif page == "📊 预测探索":
    st.markdown('<div class="hero"><h1>📊 7 天客流预测探索</h1><p>LSTM-TCN-Ridge 集成模型递归预测 · 周末效应可视化</p></div>', unsafe_allow_html=True)
    if 'forecast' in data:
        df = data['forecast'].copy()
        dc = detect_date(df)
        pc = fcol(df,['poi_name','poi_id','name'])
        yc = fcol(df,['y_pred','crowd_pred','predicted_crowd','y_pred_effective','crowd_index'])
        if dc is None: st.error("⚠️ 无法检测到日期列。"); st.stop()
        try: df[dc] = pd.to_datetime(df[dc])
        except: st.error("⚠️ 日期解析失败。"); st.stop()
        aps = sorted(df[pc].unique())
        sel = st.multiselect("选择景区（可多选）", aps, default=aps[:5])
        if not sel: st.warning("请至少选择一个景区。"); st.stop()
        dfs = df[df[pc].isin(sel)]
        try:
            import plotly.express as px
            fig = px.line(dfs,x=dc,y=yc,color=pc,markers=True,
                color_discrete_sequence=['#2E7D32','#66BB6A','#A5D6A7','#42A5F5','#F59E0B','#EF5350','#AB47BC','#26A69A','#8D6E63','#78909C'],
                labels={yc:'预测拥挤度',dc:'日期',pc:'景区'})
            for d in pd.to_datetime(dfs[dc].unique()):
                if d.weekday()>=5:
                    fig.add_vrect(x0=d-timedelta(hours=12),x1=d+timedelta(hours=12),
                        fillcolor="#66BB6A",opacity=0.08,line_width=0,
                        annotation_text="周末" if d.weekday()==5 else None,
                        annotation_position="top left",annotation_font_color="#2E7D32",annotation_font_size=10)
            fig.update_layout(height=480,margin=dict(l=30,r=20,t=25,b=80),
                plot_bgcolor='rgba(0,0,0,0)',paper_bgcolor='rgba(0,0,0,0)',font=dict(family="Noto Sans SC",color='#000'),
                legend=dict(orientation="h",y=-0.22,x=0.5,xanchor="center",font_size=11))
            fig.update_yaxes(gridcolor='#E8F5E9',title='预测拥挤度')
            fig.update_xaxes(gridcolor='#E8F5E9',title='日期')
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            st.line_chart(dfs.pivot(index=dc,columns=pc,values=yc))
    else:
        st.warning("⚠️ 未找到预测数据，请先运行 step7。")


# ============================================================
# 🎯 智能推荐 — 使用50个eligible POIs的完整推荐池
# ============================================================
elif page == "🎯 智能推荐":
    st.markdown('<div class="hero"><h1>🎯 智能行程推荐</h1><p>基于用户偏好的智慧筛选 · 拥挤度预测 · 可持续评分联合优化</p></div>', unsafe_allow_html=True)

    int_str = "、".join(ICN_FULL.get(i,i) for i in interests) if interests else "全部"
    st.markdown(f'''<div class="pref-panel">
        <div class="pref-title">🎛️ 当前偏好设置 <span style="font-size:.8rem;color:#999;font-weight:400;">（左侧侧边栏修改后实时生效）</span></div>
        <div class="pref-grid">
            <div class="pref-item"><div class="pi-label">👥 出行人群</div><div class="pi-value">{PCN[travel_party]}</div><div class="pi-note">拥挤权重 {w_crowd}</div></div>
            <div class="pref-item"><div class="pi-label">🚌 交通方式</div><div class="pi-value">{TCN_[transport]}</div><div class="pi-note">&nbsp;</div></div>
            <div class="pref-item"><div class="pi-label">⏱️ 行程时长</div><div class="pi-value">{DCN[duration]}</div><div class="pi-note">每日最多 {max_pois} 个景区</div></div>
            <div class="pref-item"><div class="pi-label">❤️ 兴趣偏好</div><div class="pi-value" style="font-size:.85rem;">{int_str}</div><div class="pi-note">{len(interests)} 个类别</div></div>
        </div>
    </div>''', unsafe_allow_html=True)

    pool = build_recommendation_pool()

    if pool is not None and len(pool) > 0:
        total_before = len(pool)
        total_pois = pool['_poi'].nunique()

        # ===== 智慧筛选 =====
        df_f = pool.copy()

        # 1. 兴趣筛选
        if interests:
            interest_set = set(interests)
            mask = df_f['_tags'].apply(lambda t: bool(set(t) & interest_set))
            matched = df_f[mask]
            if len(matched) > 0:
                df_f = matched
            else:
                st.info(f"💡 当前兴趣偏好未精确匹配到景区，已展示全部 {total_pois} 个景区的推荐结果。")

        # 2. 拥挤度阈值
        crowd_th = {"public":0.5, "mixed":1.0, "private":2.0}
        th = crowd_th.get(transport, 1.0)
        before_crowd = len(df_f)
        df_f = df_f[df_f['_pred'].fillna(0) <= th]
        if len(df_f) == 0:
            df_f = pool.copy()  # 阈值太严，回退
            st.info("💡 拥挤度阈值过严，已展示全部景区。")

        # 3. 综合评分
        df_f['_score'] = (w_eco * df_f['_eco'].fillna(70)/100.0 - w_crowd * df_f['_pred'].fillna(0.5))
        if interests:
            interest_set = set(interests)
            df_f['_match'] = df_f['_tags'].apply(lambda t: len(set(t) & interest_set))
            df_f['_score'] += df_f['_match'] * 0.15
        df_f = df_f.sort_values('_score', ascending=False)

        total_after = df_f['_poi'].nunique()

        # 筛选统计条
        tag_display = "、".join(ICN_FULL.get(i,i) for i in interests[:5]) if interests else "全部"
        st.markdown(f'''<div class="filter-bar">
            <div class="fb-item">🔍 筛选: <b>{tag_display}</b></div>
            <div class="fb-item">📊 匹配景区: <span class="fb-num">{total_after}</span> / {total_pois}</div>
            <div class="fb-item">🎚️ 拥挤阈值: ≤{th}</div>
            <div class="fb-item">⚖️ 生态 {w_eco:.1f} vs 拥挤 {w_crowd:.1f}</div>
        </div>''', unsafe_allow_html=True)

        # 按日期展示
        if '_date' in df_f.columns and df_f['_date'].notna().any():
            dates = sorted(df_f['_date'].dropna().unique())
            for d in dates[:7]:
                dt = pd.to_datetime(d); iw = dt.weekday()>=5; wt=" 🎉" if iw else ""
                st.markdown(f'<div class="st2">🗓️ {dt.strftime("%Y-%m-%d")} ({WD_CN[dt.weekday()]}){wt}</div>', unsafe_allow_html=True)
                dd = df_f[df_f['_date']==d].head(max_pois)
                if len(dd)==0: st.caption("该日无匹配景区。"); continue
                cols = st.columns(min(len(dd),4))
                for i,(_,row) in enumerate(dd.iterrows()):
                    pn=row['_poi']; cy=row['_city']; cv=row['_pred']; ev=row['_eco']
                    tags_str = "、".join(ICN_FULL.get(t,t) for t in row.get('_tags',[]))
                    ccl, cln = ccolor(cv)
                    with cols[i%len(cols)]:
                        st.markdown(f'''<div class="dc" style="border-top-color:{ccl};">
                            <div class="dn">{pn}</div>
                            <div class="dtt">📍 {cy} · 🏷️ {tags_str}</div>
                            <div class="dr"><span style="color:{ccl};font-weight:600;">👥 {cv:.3f} ({cln})</span>
                            <span style="color:#2E7D32;font-weight:600;">🌿 {ev:.0f}</span></div></div>''', unsafe_allow_html=True)
        else:
            st.dataframe(df_f[['_poi','_city','_pred','_eco']].head(20), use_container_width=True)

        # 景区分类一览
        with st.expander("📑 查看全部景区分类标签"):
            tag_rows = []
            for poi in sorted(pool['_poi'].unique()):
                tags = classify_poi(poi)
                tag_rows.append({'景区': poi, '自动分类': "、".join(ICN_FULL.get(t,t) for t in tags)})
            st.dataframe(pd.DataFrame(tag_rows), use_container_width=True, hide_index=True)
    else:
        st.warning("⚠️ 未找到推荐数据。请先运行 step6 和 step7。")


# ============================================================
# 🌿 可持续评估
# ============================================================
elif page == "🌿 可持续评估":
    st.markdown('<div class="hero"><h1>🌿 你的旅行有多"绿"？</h1><p>每一次出行选择，都在为地球投票 · 看看哪些景区是真正的生态优等生</p></div>', unsafe_allow_html=True)
    if 'sustainability' in data:
        ds = data['sustainability']; ec = fcol(ds,['eco_score']); pc = fcol(ds,['poi_name','poi_id']); ct = fcol(ds,['category','category_group'])
        if ec in ds.columns:
            avg_sc = ds[ec].mean(); high_n = int((ds[ec]>=80).sum()); total_n = len(ds)
            high_pct = high_n / total_n * 100 if total_n else 0
            # 根据平均分给出一句话评语
            if avg_sc >= 80: verdict_emoji, verdict = "🌟", "整体表现优秀！大部分景区都在践行可持续理念"
            elif avg_sc >= 65: verdict_emoji, verdict = "👍", "整体表现良好，部分景区仍有提升空间"
            else: verdict_emoji, verdict = "⚠️", "生态建设任重道远，需要更多关注与投入"

            st.markdown(f'''<div style="background:#FFF;border-radius:14px;padding:1.5rem 2rem;box-shadow:0 2px 12px rgba(46,125,50,.08);margin-bottom:1.5rem;border-left:5px solid #43A047;">
                <div style="font-family:'Noto Serif SC';font-size:1.3rem;font-weight:700;color:#2E7D32;margin-bottom:.4rem;">{verdict_emoji} {verdict}</div>
                <div style="font-size:.9rem;color:#555;line-height:1.7;">
                    在 <b>{total_n}</b> 个入选景区中，平均生态评分为 <b style="color:#2E7D32;font-size:1.15rem;">{avg_sc:.1f}</b> 分（百分制），
                    其中 <b style="color:#2E7D32;">{high_n} 个景区（{high_pct:.0f}%）</b>达到了 80 分以上的「生态优秀」标准。
                    评分最高 <b>{ds[ec].max():.0f}</b> 分，最低 <b>{ds[ec].min():.0f}</b> 分，中位数 <b>{ds[ec].median():.0f}</b> 分。
                </div>
            </div>''', unsafe_allow_html=True)

            # 三个生动的指标卡片
            top3 = ds.nlargest(3, ec)
            bot3 = ds.nsmallest(3, ec)
            st.markdown(f'''<div class="mrow">
                <div class="mc" style="border-top-color:#2E7D32;"><div class="ml">🏆 生态冠军</div><div class="mv" style="font-size:1.2rem;">{top3.iloc[0][pc]}</div><div class="md">{top3.iloc[0][ec]:.0f} 分 · 绿色标杆</div></div>
                <div class="mc" style="border-top-color:#66BB6A;"><div class="ml">🌱 平均生态分</div><div class="mv">{avg_sc:.1f}</div><div class="md">{"优秀" if avg_sc>=80 else "良好" if avg_sc>=65 else "待提升"} · {total_n} 个景区</div></div>
                <div class="mc sky"><div class="ml">✅ 优秀率</div><div class="mv">{high_pct:.0f}%</div><div class="md">{high_n} 个景区 ≥ 80 分</div></div>
                <div class="mc amb"><div class="ml">📏 分差</div><div class="mv">{ds[ec].max()-ds[ec].min():.0f}</div><div class="md">最高 {ds[ec].max():.0f} · 最低 {ds[ec].min():.0f}</div></div>
            </div>''', unsafe_allow_html=True)

            ca, cb = st.columns([3,2])
            with ca:
                st.markdown('<div class="st2">🏅 景区生态评分排行榜</div>', unsafe_allow_html=True)
                try:
                    import plotly.express as px
                    dss = ds.sort_values(ec,ascending=True).tail(30)
                    fig = px.bar(dss,y=pc,x=ec,orientation='h',color=ec,
                        color_continuous_scale=["#EF5350","#FFA726","#66BB6A","#2E7D32"],labels={ec:'生态评分',pc:''})
                    fig.update_layout(height=580,showlegend=False,margin=dict(l=20,r=20,t=10,b=40),
                        plot_bgcolor='rgba(0,0,0,0)',paper_bgcolor='rgba(0,0,0,0)',
                        font=dict(family="Noto Sans SC",color='#000'),coloraxis_colorbar_title_text="评分")
                    st.plotly_chart(fig, use_container_width=True)
                except ImportError: st.dataframe(ds[[pc,ec]].sort_values(ec,ascending=False))
            with cb:
                if ct in ds.columns:
                    st.markdown('<div class="st2">📂 哪类景区最环保？</div>', unsafe_allow_html=True)
                    cs = ds.groupby(ct)[ec].agg(['mean','count']).sort_values('mean',ascending=False)
                    cs.columns = ['平均生态分','景区数']; cs['平均生态分'] = cs['平均生态分'].round(1)
                    st.dataframe(cs, use_container_width=True)

                st.markdown('<div class="st2">🚗 你的出行方式碳排了多少？</div>', unsafe_allow_html=True)
                st.markdown('''<div style="font-size:.83rem;color:#666;line-height:1.6;margin-bottom:.6rem;">
                    每公里碳排放量差异巨大——一趟 10 公里的私家车行程约排放 <b>1.92 kg CO₂</b>，
                    而坐地铁仅 <b>0.41 kg</b>，差了近 <b>5 倍</b>！选择绿色出行，积少成多。
                </div>''', unsafe_allow_html=True)
                carbon_df = pd.DataFrame({
                    '出行方式':['🚶 步行','🚲 自行车','🚇 地铁','🚌 公交车','🚕 出租车','🚗 私家车'],
                    'kg CO₂/km':[0.0, 0.0, 0.041, 0.089, 0.171, 0.192],
                    '10km碳排':['0 kg','0 kg','0.41 kg','0.89 kg','1.71 kg','1.92 kg'],
                    '环保等级':['⭐⭐⭐⭐⭐','⭐⭐⭐⭐⭐','⭐⭐⭐⭐','⭐⭐⭐','⭐⭐','⭐'],
                })
                st.dataframe(carbon_df, use_container_width=True, hide_index=True)

            # 底部小贴士
            st.markdown('''<div style="background:#E8F5E9;border-radius:10px;padding:1rem 1.3rem;margin-top:.5rem;">
                <div style="font-family:'Noto Serif SC';font-weight:600;color:#2E7D32;font-size:.95rem;margin-bottom:.3rem;">🌍 可持续旅行小贴士</div>
                <div style="font-size:.83rem;color:#555;line-height:1.8;">
                    ✦ 优先选择公共交通到达景区，减少自驾碳排放<br>
                    ✦ 避开高峰时段出行，既舒适又减轻景区承载压力<br>
                    ✦ 选择生态评分高的景区，支持景区的可持续管理投入<br>
                    ✦ 减少一次性用品使用，自备水杯和环保袋
                </div>
            </div>''', unsafe_allow_html=True)
    else:
        st.warning("⚠️ 请先运行 step6_5_sustainability_ULTIMATE.py。")


# ============================================================
# 🌤️ 气象查询
# ============================================================
elif page == "🌤️ 气象查询":
    st.markdown('<div class="hero"><h1>🌤️ 气象数据查询</h1><p>基于 Open-Meteo Archive API 的真实气象观测数据 · 覆盖 62 座城市</p></div>', unsafe_allow_html=True)

    st.markdown('''<div style="background:#FFF;border-radius:10px;padding:1rem 1.3rem;box-shadow:0 1px 8px rgba(46,125,50,.07);margin-bottom:1.2rem;border-left:4px solid #42A5F5;">
        <div style="font-family:'Noto Serif SC';font-weight:600;color:#1565C0;font-size:.95rem;margin-bottom:.3rem;">📡 数据来源说明</div>
        <div style="font-size:.85rem;color:#555;line-height:1.6;">
            本系统气象数据来自 <b>Open-Meteo Archive API</b>（<a href="https://open-meteo.com/" target="_blank" style="color:#42A5F5;">open-meteo.com</a>），
            提供全球范围的历史气象观测数据。本项目获取了 <b>92 座城市中 62 座</b>的真实数据，包括每日最高/最低/平均气温、降水量和最大风速。<br>
            <span style="color:#999;">参考: Zippenfenig, P. (2023). Open-Meteo.com Weather API. Zenodo. doi:10.5281/zenodo.7970649</span>
        </div>
    </div>''', unsafe_allow_html=True)

    if 'exog' in data:
        dx = data['exog'].copy()
        cc = fcol(dx, ['city','城市']); dc = detect_date(dx)
        weather_cols = [c for c in dx.columns if c.startswith('temp') or c in ['precip_sum','wind_max']]
        if cc in dx.columns and dc and weather_cols:
            dx[dc] = pd.to_datetime(dx[dc], errors='coerce')
            all_cities = sorted(dx[cc].unique())
            selected_cities = st.multiselect("🏙️ 选择城市（可多选，建议 1~5 个）", all_cities, default=all_cities[:3])
            if not selected_cities: st.warning("请至少选择一个城市。"); st.stop()
            dxs = dx[dx[cc].isin(selected_cities)]
            WL = {'temp_max':'最高气温 (°C)','temp_min':'最低气温 (°C)','temp_mean':'平均气温 (°C)','precip_sum':'日降水量 (mm)','wind_max':'最大风速 (km/h)'}
            available = [c for c in weather_cols if c in WL]
            selected_metric = st.selectbox("📏 选择气象指标", available, format_func=lambda x: WL.get(x,x))
            try:
                import plotly.express as px
                fig = px.line(dxs,x=dc,y=selected_metric,color=cc,markers=False,
                    color_discrete_sequence=['#2E7D32','#42A5F5','#F59E0B','#EF5350','#AB47BC','#26A69A','#8D6E63','#66BB6A'],
                    labels={selected_metric:WL.get(selected_metric,selected_metric),dc:'日期',cc:'城市'})
                fig.update_layout(height=450,margin=dict(l=30,r=20,t=25,b=60),
                    plot_bgcolor='rgba(0,0,0,0)',paper_bgcolor='rgba(0,0,0,0)',font=dict(family="Noto Sans SC",color='#000'),
                    legend=dict(orientation="h",y=-0.2,x=0.5,xanchor="center",font_size=11))
                fig.update_yaxes(gridcolor='#E8F5E9',title=WL.get(selected_metric,selected_metric))
                fig.update_xaxes(gridcolor='#E8F5E9',title='日期')
                st.plotly_chart(fig, use_container_width=True)
            except ImportError: st.line_chart(dxs.pivot_table(index=dc,columns=cc,values=selected_metric))
            st.markdown('<div class="st2">📊 选中城市气象摘要</div>', unsafe_allow_html=True)
            rows = []
            for city in selected_cities:
                cd = dxs[dxs[cc]==city]; r = {'城市':city}
                for wc in available:
                    v = cd[wc].dropna()
                    if len(v)>0: r[f'{WL.get(wc,wc)} 均值']=f"{v.mean():.1f}"; r[f'{WL.get(wc,wc)} 范围']=f"{v.min():.1f}~{v.max():.1f}"
                rows.append(r)
            if rows: st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.warning("⚠️ 未找到气象数据文件。请先运行 step0_5。")


# ============================================================
st.markdown("---")
st.markdown('<div style="text-align:center;color:#999;font-size:.72rem;font-family:Noto Sans SC;padding:.8rem 0;line-height:1.6;">绿途智游 v3 · Global-Local 深度学习框架 · 计算机科学与技术 · 指导教师: 余腊生 副教授 · Streamlit 驱动</div>', unsafe_allow_html=True)
