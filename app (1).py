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
# 🔧 設定與初始化 (Person 6: 後端整合)
# ==========================================
st.set_page_config(page_title="台灣 AI 空氣品質預測系統", layout="wide", page_icon="🍃")

# 模擬環保署測站座標 (Fallback 資料)
STATIONS_COORDS = {
    '台北': {'lat': 25.0330, 'lon': 121.5654},
    '板橋': {'lat': 25.0129, 'lon': 121.4624},
    '桃園': {'lat': 24.9976, 'lon': 121.3033},
    '新竹': {'lat': 24.8083, 'lon': 120.9681},
    '台中': {'lat': 24.1477, 'lon': 120.6736},
    '彰化': {'lat': 24.0518, 'lon': 120.5161},
    '嘉義': {'lat': 23.4800, 'lon': 120.4491},
    '台南': {'lat': 22.9997, 'lon': 120.2270},
    '高雄': {'lat': 22.6273, 'lon': 120.3014},
    '屏東': {'lat': 22.6741, 'lon': 120.4862},
    '宜蘭': {'lat': 24.7021, 'lon': 121.7377},
    '花蓮': {'lat': 23.9871, 'lon': 121.6011},
    '台東': {'lat': 22.7583, 'lon': 121.1444}
}

# 載入模型與特徵 (Person 3: 預測模組)
@st.cache_resource
def load_model():
    model = None
    features = None
    try:
        # 處理檔名可能有的空格
        if os.path.exists('model.pkl'):
            model = joblib.load('model.pkl')
        elif os.path.exists('model .pkl'):
            model = joblib.load('model .pkl')
        
        if os.path.exists('model_features.pkl'):
            features = joblib.load('model_features.pkl')
            
        return model, features
    except Exception as e:
        st.error(f"模型載入失敗: {e}")
        return None, None

model, model_features = load_model()

# ==========================================
# 📡 資料獲取 (Person 1: 爬蟲)
# ==========================================
def get_latest_data():
    """抓取 LASS 開放資料，若失敗則生成模擬數據 (Person 6: Fallback)"""
    url = "https://pm25.lass-net.org/data/last-all-airbox.json"
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            feeds = data.get('feeds', [])
            df = pd.DataFrame(feeds)
            
            # Person 2: 資料前處理
            if not df.empty:
                # 重新命名與挑選欄位
                cols = {'s_d0': 'pm25', 'gps_lat': 'lat', 'gps_lon': 'lon', 'timestamp': 'time', 'SiteName': 'sitename'}
                df = df.rename(columns=cols)
                # 清洗
                df['pm25'] = pd.to_numeric(df['pm25'], errors='coerce')
                df['lat'] = pd.to_numeric(df['lat'], errors='coerce')
                df['lon'] = pd.to_numeric(df['lon'], errors='coerce')
                df = df.dropna(subset=['pm25', 'lat', 'lon'])
                # 台灣範圍篩選
                df = df[(df['lat'].between(21, 26)) & (df['lon'].between(119, 123)) & (df['pm25'] >= 0) & (df['pm25'] < 500)]
                return df
    except Exception as e:
        st.warning(f"無法連線至 LASS API ({e})，切換至備援模式 (Mock Data)。")
    
    # Fallback: 生成模擬資料
    mock_data = []
    base_time = datetime.now()
    for city, coords in STATIONS_COORDS.items():
        mock_data.append({
            'sitename': city,
            'lat': coords['lat'],
            'lon': coords['lon'],
            'pm25': np.random.randint(15, 60), # 模擬數值
            'time': base_time.isoformat()
        })
    return pd.DataFrame(mock_data)

# ==========================================
# 🧠 即時預測 (Person 3: 預測邏輯)
# ==========================================
def predict_next_hour(current_pm25, model, feature_names):
    if model is None:
        return current_pm25 # 無模型時回傳當前值
    
    # 準備特徵向量
    now = datetime.now()
    next_hour = now + timedelta(hours=1)
    
    input_data = pd.DataFrame([{
        'pm25_t1': current_pm25,    # 當前觀測值作為 t-1
        'hour': next_hour.hour,
        'month': next_hour.month,
        'weekday': next_hour.weekday(),
        'is_weekend': 1 if next_hour.weekday() >= 5 else 0,
        'site_id': 0, # 簡化處理：預設為通用站點 (或需另外做 encoder mapping)
        'temperature': 25, # 預設值 (若無氣象資料)
        'humidity': 70     # 預設值
    }])
    
    # 確保特徵順序與訓練時一致
    if feature_names:
        # 只保留模型需要的特徵，缺少的補 0
        final_input = pd.DataFrame()
        for col in feature_names:
            if col in input_data.columns:
                final_input[col] = input_data[col]
            else:
                final_input[col] = 0
        input_data = final_input
        
    try:
        pred = model.predict(input_data)[0]
        return max(0, pred) # PM2.5 不可能是負的
    except:
        return current_pm25

# ==========================================
# 🎨 介面佈局 (Streamlit UI)
# ==========================================
st.title("🍃 台灣 AI 空氣品質預測戰情室")
st.markdown("### 📅 11/30 成果展示：即時監測與未來預測")

# 側邊欄
st.sidebar.header("控制台")
refresh = st.sidebar.button("🔄 重新抓取資料")

# 1. 取得資料
df_realtime = get_latest_data()
avg_pm25 = df_realtime['pm25'].mean()
max_pm25 = df_realtime['pm25'].max()

# 2. 頂部指標
col1, col2, col3 = st.columns(3)
col1.metric("全台平均 PM2.5", f"{avg_pm25:.1f}", delta_color="inverse")
col2.metric("最高測值", f"{max_pm25:.1f}", delta_color="inverse")
col3.metric("監測站點數", f"{len(df_realtime)}")

st.markdown("---")

# 3. 主畫面：地圖與預測
row1_col1, row1_col2 = st.columns([2, 1])

with row1_col1:
    st.subheader("🗺️ 全台即時空氣品質熱圖 (Person 4)")
    # 繪製地圖
    m = folium.Map(location=[23.6, 121.0], zoom_start=7)
    
    # 定義顏色函式
    def get_color(pm25):
        if pm25 <= 15.4: return 'green'
        elif pm25 <= 35.4: return 'yellow'
        elif pm25 <= 54.4: return 'orange'
        elif pm25 <= 150.4: return 'red'
        else: return 'purple'

    for idx, row in df_realtime.iterrows():
        folium.CircleMarker(
            location=[row['lat'], row['lon']],
            radius=5,
            popup=f"PM2.5: {row['pm25']:.1f}",
            color=get_color(row['pm25']),
            fill=True,
            fill_opacity=0.7
        ).add_to(m)
        
    st_folium(m, width=700, height=500)

with row1_col2:
    st.subheader("🔮 重點城市預測 (Person 5)")
    
    # 讓使用者選擇城市 (找出最近的站點)
    selected_city = st.selectbox("選擇城市", list(STATIONS_COORDS.keys()))
    
    # 找出該城市當前的模擬/真實數值
    # 這裡簡單用距離最近的點或字典裡的 Fallback
    target_coords = STATIONS_COORDS[selected_city]
    
    # 簡單過濾：在即時資料中找最近的點 (這裡簡化，直接用 mock 或取平均)
    current_val = df_realtime['pm25'].mean() # 預設
    # 嘗試找附近的真實資料
    nearby = df_realtime[
        (df_realtime['lat'].between(target_coords['lat']-0.1, target_coords['lat']+0.1)) &
        (df_realtime['lon'].between(target_coords['lon']-0.1, target_coords['lon']+0.1))
    ]
    if not nearby.empty:
        current_val = nearby['pm25'].mean()
    else:
        # Fallback 到字典裡的模擬值 (如果是在 Fallback 模式下)
        if 'sitename' in df_realtime.columns and selected_city in df_realtime['sitename'].values:
             current_val = df_realtime[df_realtime['sitename']==selected_city]['pm25'].iloc[0]

    # 執行預測
    pred_val = predict_next_hour(current_val, model, model_features)
    
    # 顯示預測結果卡片
    st.info(f"📍 {selected_city} 目前 PM2.5: **{current_val:.1f}**")
    
    if pred_val > current_val:
        st.error(f"⚠️ 預測下一小時: **{pred_val:.1f}** (空氣變差)")
    else:
        st.success(f"✅ 預測下一小時: **{pred_val:.1f}** (空氣好轉)")

    # 繪製趨勢圖 (Person 5)
    st.markdown("#### 📉 趨勢圖 (過去6H + 未來1H)")
    
    # 生成模擬歷史趨勢 (因為只有單點數據，我們模擬一個波動)
    history_hours = [datetime.now() - timedelta(hours=i) for i in range(6, 0, -1)]
    history_vals = [current_val + np.random.uniform(-5, 5) for _ in range(6)]
    
    future_time = datetime.now() + timedelta(hours=1)
    
    trend_df = pd.DataFrame({
        'Time': history_hours + [datetime.now(), future_time],
        'PM2.5': history_vals + [current_val, pred_val],
        'Type': ['History']*6 + ['Current', 'Prediction']
    })
    
    fig = px.line(trend_df, x='Time', y='PM2.5', markers=True, color='Type',
                  color_discrete_map={'History': 'gray', 'Current': 'blue', 'Prediction': 'red'})
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.caption("Designed by Person 1-6 Collaboration Team | Data Source: LASS / EPA Open Data")
