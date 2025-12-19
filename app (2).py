import streamlit as st
import pandas as pd
import numpy as np
import requests
import joblib
import folium
from streamlit_folium import st_folium
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os

# ==========================================
# 🔧 核心設定 (Person 6: 系統整合)
# ==========================================
st.set_page_config(page_title="台灣 AI 空氣品質預測戰情室", layout="wide", page_icon="🍃")

# 用於備援的測站座標 (當爬蟲失敗時使用)
STATIONS_COORDS = {
    '台北': {'lat': 25.0330, 'lon': 121.5654},
    '板橋': {'lat': 25.0129, 'lon': 121.4624},
    '桃園': {'lat': 24.9976, 'lon': 121.3033},
    '新竹': {'lat': 24.8083, 'lon': 120.9681},
    '台中': {'lat': 24.1477, 'lon': 120.6736},
    '嘉義': {'lat': 23.4800, 'lon': 120.4491},
    '台南': {'lat': 22.9997, 'lon': 120.2270},
    '高雄': {'lat': 22.6273, 'lon': 120.3014},
    '屏東': {'lat': 22.6741, 'lon': 120.4862},
    '宜蘭': {'lat': 24.7021, 'lon': 121.7377},
    '花蓮': {'lat': 23.9871, 'lon': 121.6011},
    '台東': {'lat': 22.7583, 'lon': 121.1444}
}

# ==========================================
# 🧠 模型載入 (Person 3: 預測核心)
# ==========================================
@st.cache_resource
def load_ai_model():
    model = None
    features = []
    
    # 1. 嘗試載入模型 (處理檔名空格問題)
    model_path = 'model.pkl'
    if not os.path.exists(model_path):
        if os.path.exists('model .pkl'): # 處理你上傳的特殊檔名
            model_path = 'model .pkl'
    
    # 2. 嘗試載入特徵列表
    feat_path = 'model_features.pkl'
    
    try:
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            
        if os.path.exists(feat_path):
            features = joblib.load(feat_path)
        else:
            # 如果找不到特徵檔，預設使用訓練時的常用特徵
            features = ['pm25_t1', 'hour', 'month', 'weekday', 'is_weekend', 'site_id']
            
        return model, features
    except Exception as e:
        st.error(f"⚠️ 模型載入發生錯誤: {e}")
        return None, []

model, feature_names = load_ai_model()

# ==========================================
# 📡 資料爬蟲與處理 (Person 1 & 2)
# ==========================================
def get_realtime_data():
    """抓取 LASS 開放資料，失敗則自動切換到 Mock Data"""
    url = "https://pm25.lass-net.org/data/last-all-airbox.json"
    
    try:
        response = requests.get(url, timeout=3)
        if response.status_code == 200:
            data = response.json()
            feeds = data.get('feeds', [])
            if not feeds:
                raise ValueError("Empty data")
                
            df = pd.DataFrame(feeds)
            
            # 欄位對齊與清洗
            cols_map = {'s_d0': 'pm25', 'gps_lat': 'lat', 'gps_lon': 'lon', 'timestamp': 'time', 'SiteName': 'sitename'}
            # 只選取存在的欄位
            existing_cols = {k: v for k, v in cols_map.items() if k in df.columns}
            df = df.rename(columns=existing_cols)
            
            # 確保必要欄位存在
            if 'pm25' not in df.columns: df['pm25'] = 0
            if 'lat' not in df.columns: df['lat'] = 0
            if 'lon' not in df.columns: df['lon'] = 0
            
            # 數值轉換
            df['pm25'] = pd.to_numeric(df['pm25'], errors='coerce')
            df['lat'] = pd.to_numeric(df['lat'], errors='coerce')
            df['lon'] = pd.to_numeric(df['lon'], errors='coerce')
            
            # 過濾台灣範圍與合理數值
            df = df.dropna(subset=['pm25', 'lat', 'lon'])
            df = df[
                (df['lat'].between(21, 26)) & 
                (df['lon'].between(119, 123)) & 
                (df['pm25'] >= 0) & 
                (df['pm25'] < 500)
            ]
            return df, "LASS 即時資料"
            
    except Exception as e:
        st.warning(f"⚠️ 無法連線至 LASS API，已切換至備援模式。")
    
    # Fallback: 生成模擬資料
    mock_data = []
    base_time = datetime.now()
    for city, coords in STATIONS_COORDS.items():
        val = np.random.randint(10, 45) # 模擬健康的數值
        mock_data.append({
            'sitename': city,
            'lat': coords['lat'],
            'lon': coords['lon'],
            'pm25': val,
            'time': base_time.isoformat()
        })
    return pd.DataFrame(mock_data), "系統模擬資料 (Fallback)"

# ==========================================
# 🔮 預測邏輯 (Person 3)
# ==========================================
def predict_pollution(current_val, model, features):
    if model is None:
        return current_val # 沒有模型就回傳原值
        
    # 建構特徵向量
    now = datetime.now()
    next_hour = now + timedelta(hours=1)
    
    # 準備輸入資料 (Single Row DataFrame)
    input_data = {
        'pm25_t1': current_val,    # 現在的值就是下一小時的 t-1
        'hour': next_hour.hour,
        'month': next_hour.month,
        'weekday': next_hour.weekday(),
        'is_weekend': 1 if next_hour.weekday() >= 5 else 0,
        'site_id': 0,              # 簡化：通用站點
        'temperature': 26.0,       # 預設氣溫
        'humidity': 75.0           # 預設濕度
    }
    
    # 將字典轉為 DataFrame 並確保欄位順序正確
    df_input = pd.DataFrame([input_data])
    
    # 對齊特徵 (缺少的補0，多的丟掉)
    final_input = pd.DataFrame()
    for f in features:
        if f in df_input.columns:
            final_input[f] = df_input[f]
        else:
            final_input[f] = 0 # 補缺值
            
    try:
        prediction = model.predict(final_input)[0]
        return max(0, prediction) # PM2.5 不會是負的
    except Exception as e:
        return current_val

# ==========================================
# 🎨 前端介面 (Person 4 & 5)
# ==========================================
st.title("🍃 台灣 AI 空氣品質預測戰情室")

# 1. 側邊欄控制
st.sidebar.header("🕹️ 控制台")
st.sidebar.caption("11/30 專案成果展示")
if st.sidebar.button("🔄 重新整理數據"):
    st.cache_data.clear()

# 2. 獲取數據
df_now, data_source = get_realtime_data()

# 3. 關鍵指標 (KPI)
col1, col2, col3, col4 = st.columns(4)
avg_val = df_now['pm25'].mean()
col1.metric("全台平均 PM2.5", f"{avg_val:.1f}", delta="正常" if avg_val < 35 else "-偏高")
col2.metric("最高測值", f"{df_now['pm25'].max():.1f}")
col3.metric("監測站數", f"{len(df_now)}")
col4.metric("資料來源", data_source)

st.markdown("---")

# 4. 主畫面佈局
row1_left, row1_right = st.columns([2, 1])

with row1_left:
    st.subheader("🗺️ 即時監測地圖 (Person 4)")
    
    # 建立地圖
    m = folium.Map(location=[23.7, 121.0], zoom_start=7.5, tiles="CartoDB positron")
    
    # 顏色定義
    def get_color(val):
        if val <= 15: return 'green'
        elif val <= 35: return '#FFD700' # 金黃色
        elif val <= 54: return 'orange'
        elif val <= 150: return 'red'
        else: return 'purple'
    
    # 繪製點位 (為了效能，只畫前 300 點或隨機抽樣)
    display_df = df_now.sample(min(len(df_now), 500)) if len(df_now) > 500 else df_now
    
    for idx, row in display_df.iterrows():
        folium.CircleMarker(
            location=[row['lat'], row['lon']],
            radius=4,
            popup=f"PM2.5: {row['pm25']:.1f}",
            color=get_color(row['pm25']),
            fill=True,
            fill_opacity=0.6
        ).add_to(m)
    
    st_folium(m, width=None, height=500)

with row1_right:
    st.subheader("🔮 城市預測中心 (Person 5)")
    
    # 下拉選單
    city_list = list(STATIONS_COORDS.keys())
    target_city = st.selectbox("選擇要預測的城市", city_list)
    
    # 取得該城市當前數值
    target_coords = STATIONS_COORDS[target_city]
    
    # 在資料中找該城市附近的感測器 (半徑 0.1 度內)
    nearby_sensors = df_now[
        (df_now['lat'].between(target_coords['lat']-0.15, target_coords['lat']+0.15)) &
        (df_now['lon'].between(target_coords['lon']-0.15, target_coords['lon']+0.15))
    ]
    
    if not nearby_sensors.empty:
        current_pm = nearby_sensors['pm25'].mean()
        status_text = f"基於附近 {len(nearby_sensors)} 個感測器平均"
    else:
        # 如果附近沒站點，用全台平均當作 Base
        current_pm = avg_val
        status_text = "附近無測站，使用區域推估值"
        
    # 執行 AI 預測
    pred_pm = predict_pollution(current_pm, model, feature_names)
    
    # 顯示結果卡片
    st.markdown(f"""
    <div style="background-color: #f0f2f6; padding: 20px; border-radius: 10px;">
        <h3 style="margin:0; color: #333;">{target_city}</h3>
        <p style="font-size: 14px; color: #666;">{status_text}</p>
        <hr>
        <div style="display: flex; justify-content: space-between;">
            <div>
                <p>現在 (Current)</p>
                <h2 style="color: #0068c9;">{current_pm:.1f}</h2>
            </div>
            <div style="text-align: right;">
                <p>預測 +1H (AI)</p>
                <h2 style="color: {'#ff2b2b' if pred_pm > current_pm else '#09ab3b'};">
                    {pred_pm:.1f} 
                    <span style="font-size:16px">
                    {'⬆' if pred_pm > current_pm else '⬇'}
                    </span>
                </h2>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # 繪製趨勢圖
    st.markdown("#### 📈 未來趨勢")
    
    # 構造數據
    times = ["-3H", "-2H", "-1H", "現在", "+1H (預測)"]
    # 模擬過去數據波動
    history = [current_pm + np.random.uniform(-3, 3) for _ in range(3)]
    values = history + [current_pm, pred_pm]
    colors = ['gray']*3 + ['blue', 'red']
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=times, y=values, mode='lines+markers',
        line=dict(width=3, color='#888'),
        marker=dict(size=10, color=colors)
    ))
    fig.update_layout(
        margin=dict(l=20, r=20, t=20, b=20),
        height=250,
        yaxis_title="PM2.5",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    st.plotly_chart(fig, use_container_width=True)

# 頁尾
st.caption(f"Model: {type(model).__name__ if model else 'No Model'} | Features: {len(feature_names)}")
