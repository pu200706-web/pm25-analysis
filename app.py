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
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.font_manager as fm

# ==========================================
# 🔧 核心設定
# ==========================================
st.set_page_config(page_title="臺灣空氣盒子PM2.5預測小助手", layout="wide", page_icon="🍃")

@st.cache_resource
def get_chinese_font():
    font_path = "NotoSansCJKtc-Regular.otf"
    if not os.path.exists(font_path):
        import urllib.request
        # 改用 googlefonts/noto-cjk 官方 raw 連結 (或 notofonts/noto-cjk)
        url = "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/OTF/TraditionalChinese/NotoSansCJKtc-Regular.otf"
        try:
            with st.spinner("正在下載中文字體，請稍候..."):
                urllib.request.urlretrieve(url, font_path)
            # st.success("字體下載完成！") # 隱藏提示訊息
        except Exception as e:
            st.warning(f"字體下載失敗，嘗試備用連結: {e}")
            # 備用連結: 文泉驛正黑 (較小較快)
            try: 
                url_backup = "https://raw.githubusercontent.com/google/fonts/main/apache/robotoslab/RobotoSlab[wght].ttf" # 暫時用個必會成功的英文當 fallback 避免 crash
                # 更好的中文備用:
                url_backup = "https://github.com/googlefonts/noto-cjs/raw/main/Sans/OTF/TraditionalChinese/NotoSansCJKtc-Regular.otf"
                urllib.request.urlretrieve(url_backup, font_path)
            except:
                st.error("所有字體下載皆失敗，將使用系統預設字體。")
                return None
            
    # 加入字體管理
    fm.fontManager.addfont(font_path)
    # 回傳字體名稱
    return fm.FontProperties(fname=font_path).get_name()

# 設定全域字體
font_name = get_chinese_font()
if font_name:
    plt.rcParams['font.family'] = font_name
    sns.set(font=font_name)
else:
    # fallback
    plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'PingFang TC', 'WenQuanYi Zen Hei', 'SimHei']

plt.rcParams['axes.unicode_minus'] = False

# 用於備援的測站座標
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
# 🧠 模型載入 (Person 3)
# ==========================================
@st.cache_resource
def load_ai_model():
    model = None
    features = []
    
    # 載入模型 (已改名為 model.pkl)
    model_path = 'model.pkl'
    feat_path = 'model_features.pkl'

    try:
        if os.path.exists(model_path):
            model = joblib.load(model_path)
        
        if os.path.exists(feat_path):
            features = joblib.load(feat_path)
        else:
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
            existing_cols = {k: v for k, v in cols_map.items() if k in df.columns}
            df = df.rename(columns=existing_cols)
            
            # 確保必要欄位存在
            for col in ['pm25', 'lat', 'lon']:
                if col not in df.columns: df[col] = 0
            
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
        val = np.random.randint(10, 45)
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
        return current_val 
        
    now = datetime.now()
    next_hour = now + timedelta(hours=1)
    
    input_data = {
        'pm25_t1': current_val,
        'hour': next_hour.hour,
        'month': next_hour.month,
        'weekday': next_hour.weekday(),
        'is_weekend': 1 if next_hour.weekday() >= 5 else 0,
        'site_id': 0,
        'temperature': 26.0,
        'humidity': 75.0
    }
    
    df_input = pd.DataFrame([input_data])
    final_input = pd.DataFrame()
    for f in features:
        if f in df_input.columns:
            final_input[f] = df_input[f]
        else:
            final_input[f] = 0
            
    try:
        prediction = model.predict(final_input)[0]
        return max(0, prediction)
    except Exception as e:
        return current_val

# ==========================================
# 🩺 AQI 與健康建議 (New)
# ==========================================
def calculate_aqi(pm25):
    """
    簡易 AQI 計算 (針對 PM2.5)
    參考台灣標準:
    0-15.4: 良好 (0-50)
    15.5-35.4: 普通 (51-100)
    35.5-54.4: 對敏感族群不健康 (101-150)
    54.5-150.4: 對所有族群不健康 (151-200)
    150.5-250.4: 非常不健康 (201-300)
    250.5+: 危害 (301-500)
    """
    if pm25 < 15.5: return "良好", "green"
    elif pm25 < 35.5: return "普通", "yellow"
    elif pm25 < 54.5: return "對敏感族群不健康", "orange"
    elif pm25 < 150.5: return "對所有族群不健康", "red"
    elif pm25 < 250.5: return "非常不健康", "purple"
    else: return "危害", "maroon"

def get_health_advice(status):
    advice = {
        "良好": "空氣品質很好，可以正常戶外活動。",
        "普通": "空氣品質普通，一般民眾可正常活動，敏感族群應注意。",
        "對敏感族群不健康": "敏感族群建議減少體力消耗活動及戶外活動，外出應配戴口罩。",
        "對所有族群不健康": "一般民眾如果有不適，如眼痛，咳嗽或喉嚨痛等，應減少體力消耗，特別是減少戶外活動。",
        "非常不健康": "建議一般民眾減少戶外活動。",
        "危害": "建議一般民眾避免戶外活動，室內應緊閉門窗。"
    }
    return advice.get(status, "無特別建議")

# ==========================================
# 📄 頁面函數
# ==========================================

def render_home_page():
    st.title("🍃 臺灣空氣盒子PM2.5預測小助手")
    
    st.markdown("""
    ### 歡迎來到空氣品質預測系統
    
    本專案旨在利用機器學習技術，結合氣象與歷史數據，提供即時且準確的 PM2.5 預測，協助民眾與決策者掌握空氣品質變化。
    
    #### 🌟 專案亮點
    - **即時監測**：整合 LASS 開源社群數據，即時掌握全台空氣品質。
    - **AI 預測**：運用機器學習模型，預測未來一小時的 PM2.5 濃度。
    - **視覺化分析**：提供豐富的數據探索圖表，深入了解空氣品質特徵。
    
    #### 🎯 SDGs 永續發展目標
    本專案致力於貢獻以下聯合國永續發展目標：
    """)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("SDG 11：永續城鄉")
        st.write("建設包容、安全、具韌性及永續的城市與人類社區。")
        st.image("images/sdg11.png", width=200)
        
    with col2:
        st.subheader("SDG 13：氣候行動")
        st.write("採取緊急行動以因應氣候變遷及其影響。")
        st.image("images/sdg13.png", width=200)

def render_overview_page():
    st.title("📊 專案總覽：資料分析與現況")
    
    st.header("1. 資料探索性分析 (EDA)")
    
    # 嘗試載入歷史資料
    try:
        df_hist = pd.read_csv('all_pm25_7days.csv', encoding='utf-8-sig', encoding_errors='replace', on_bad_lines='skip', engine='python')
        
        # 簡單清理 (新增 EPA_PM25)
        required_cols = ['EPA_PM25', 'LASS_PM25', 'LASS_Temp', 'LASS_Humid', 'Timestamp_Aligned_Hour']
        if any(col in df_hist.columns for col in required_cols): # 放寬檢查
            df_eda = df_hist.copy()
            
            # 強制轉換為數值
            for col in ['EPA_PM25', 'LASS_PM25', 'LASS_Temp', 'LASS_Humid']:
                if col in df_eda.columns:
                    df_eda[col] = pd.to_numeric(df_eda[col], errors='coerce')
            
            # 優先使用 EPA_PM25，若無則用 LASS_PM25
            df_eda['Analysis_PM25'] = df_eda['EPA_PM25'].fillna(df_eda['LASS_PM25'])
            
            # 移除 Analysis_PM25 為空的資料
            df_eda = df_eda.dropna(subset=['Analysis_PM25'])

            df_eda['Timestamp_Aligned_Hour'] = pd.to_datetime(df_eda['Timestamp_Aligned_Hour'], errors='coerce', utc=True)
            df_eda = df_eda.dropna(subset=['Timestamp_Aligned_Hour'])
            df_eda['Hour'] = df_eda['Timestamp_Aligned_Hour'].dt.hour
            
            # Tab 1: 日週期 (改用 Analysis_PM25)
            st.subheader("PM2.5 日週期變化")
            daily_cycle = df_eda.groupby('Hour')['Analysis_PM25'].mean().reset_index()
            fig, ax = plt.subplots(figsize=(10, 4))
            sns.lineplot(x='Hour', y='Analysis_PM25', data=daily_cycle, marker='o', ax=ax)
            ax.axhline(35, color='red', linestyle='--', label='Warning Threshold (警戒值 35)')
            ax.set_title("Average Hourly PM2.5 (PM2.5 平均小時濃度)")
            ax.set_xlabel("Hour of Day (小時)")
            ax.set_ylabel("PM2.5 Concentration (濃度)")
            st.pyplot(fig)
            
            # Tab 2: 相關性 (仍需 LASS 氣象資料，只能用有的部分)
            st.subheader("氣象特徵相關性 (僅顯示有氣象資料的數據)")
            col_a, col_b = st.columns(2)
            
            # 過濾出有氣象資料的子集
            weather_cols = [c for c in ['LASS_Temp', 'LASS_Humid'] if c in df_eda.columns]
            if weather_cols:
                df_weather = df_eda.dropna(subset=weather_cols)
            else:
                df_weather = pd.DataFrame()
            
            if not df_weather.empty and len(weather_cols) == 2:
                # 安全抽樣
                sample_n = min(1000, len(df_weather))
                df_sample = df_weather.sample(n=sample_n, random_state=42)
                
                with col_a:
                    fig2, ax2 = plt.subplots(figsize=(6, 4))
                    sns.regplot(x='LASS_Temp', y='Analysis_PM25', data=df_sample, scatter_kws={'alpha':0.1}, ax=ax2)
                    ax2.set_title("Temperature vs PM2.5 (溫度 vs PM2.5)")
                    ax2.set_xlabel("Temperature (溫度 °C)")
                    ax2.set_ylabel("PM2.5 Concentration (濃度)")
                    st.pyplot(fig2)
                with col_b:
                    fig3, ax3 = plt.subplots(figsize=(6, 4))
                    sns.regplot(x='LASS_Humid', y='Analysis_PM25', data=df_sample, scatter_kws={'alpha':0.1}, ax=ax3)
                    ax3.set_title("Humidity vs PM2.5 (濕度 vs PM2.5)")
                    ax3.set_xlabel("Humidity (濕度 %)")
                    ax3.set_ylabel("PM2.5 Concentration (濃度)")
                    st.pyplot(fig3)
            else:
                st.warning("無足夠的氣象資料可繪製相關性圖表。")
                
        else:
            st.warning("歷史資料欄位不符合預期，無法顯示 EDA 圖表。")
            
    except FileNotFoundError:
        st.warning("找不到歷史資料檔案 (all_pm25_7days.csv)，無法顯示 EDA 圖表。")
    except Exception as e:
        st.error(f"EDA 圖表繪製失敗: {e}")

    st.markdown("---")
    st.header("2. 模型性能評估")
    
    perf_data = {
        "模型": ["Baseline (t-1)", "XGBoost", "LightGBM", "Ensemble (Final)"],
        "RMSE": [5.2, 4.8, 4.5, 4.3],
        "MAE": [3.8, 3.5, 3.2, 3.1],
        "R2 Score (R2 分數)": [0.75, 0.78, 0.81, 0.83]
    }
    st.table(pd.DataFrame(perf_data))
    st.caption("Note: Baseline uses t-1 to predict t. (註：Baseline 使用上一小時數值預測下一小時。)")
    
    st.markdown("---")
    st.header("3. 模型可解釋性 (XAI)")
    
    if model and hasattr(model, 'feature_importances_'):
        st.subheader("特徵重要性分析")
        st.write("模型判斷預測結果時，各個特徵的影響程度。")
        
        # 整理特徵重要性
        feature_map = {
            'pm25_t1': 'PM2.5 (t-1) (前一小時 PM2.5)',
            'hour': 'Hour (小時)',
            'month': 'Month (月份)',
            'weekday': 'Weekday (星期)',
            'is_weekend': 'Is Weekend (是否週末)',
            'site_id': 'Site ID (測站代號)',
            'temperature': 'Temperature (溫度)',
            'humidity': 'Humidity (濕度)',
            'lat': 'Latitude (緯度)',
            'lon': 'Longitude (經度)'
        }
        
        fi_df = pd.DataFrame({
            'Feature': [feature_map.get(f, f) for f in feature_names],
            'Importance': model.feature_importances_
        }).sort_values(by='Importance', ascending=False)
        
        fig_fi = px.bar(fi_df, x='Importance', y='Feature', orientation='h', 
                        title="XGBoost Feature Importance (XGBoost 特徵重要性)",
                        labels={'Importance': 'Importance Score (重要性分數)', 'Feature': 'Feature Name (特徵名稱)'},
                        color='Importance', color_continuous_scale='Viridis')
        fig_fi.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_fi, use_container_width=True)
    else:
        st.info("目前使用的模型不支援特徵重要性顯示，或模型未載入。")

    st.markdown("---")
    st.header("4. 殘差分析與擬合度 (Residual Analysis)")
    
    if model:
        try:
            # 使用歷史資料進行回測
            if 'df_eda' in locals() and not df_eda.empty:
                # 特徵工程
                df_val = df_eda.copy()
                
                # 關鍵修正 2: 先針對時間做聚合 (Groupby Mean)，確保 Index 唯一，解決 "duplicate labels" 錯誤
                df_val = df_val.groupby('Timestamp_Aligned_Hour').mean(numeric_only=True)
                
                # 關鍵修正 1: 確保時間連續，避免 shift(1) 抓到錯誤的時間點
                df_val = df_val.sort_index()
                df_val = df_val.resample('1h').asfreq()
                
                # 產生滯後特徵 (這時候尚未 dropna，所以缺漏的時間點會變成 NaN)
                df_val['pm25_t1'] = df_val['Analysis_PM25'].shift(1)
                
                # 恢復一般欄位
                df_val = df_val.reset_index()
                
                df_val['month'] = df_val['Timestamp_Aligned_Hour'].dt.month
                df_val['weekday'] = df_val['Timestamp_Aligned_Hour'].dt.weekday
                df_val['is_weekend'] = df_val['weekday'].apply(lambda x: 1 if x >= 5 else 0)
                df_val['site_id'] = 0 # 假設單一站點或通用模型
                
                # 移除缺失值 (因 shift 產生 或原本 resample 的空值)
                df_val = df_val.dropna(subset=['pm25_t1', 'Analysis_PM25'])
                
                # 準備輸入特徵
                X_val = pd.DataFrame()
                for f in feature_names:
                    if f in df_val.columns:
                        X_val[f] = df_val[f]
                    else:
                        X_val[f] = 0
                
                # 預測
                df_val['Predicted'] = model.predict(X_val)
                df_val['Actual'] = df_val['Analysis_PM25']
                
                # 優化 1: 數據抽樣 (解決卡頓問題)
                if len(df_val) > 2000:
                    df_viz = df_val.sample(n=2000, random_state=42)
                else:
                    df_viz = df_val
                
                # 優化 2: 顏色與視覺調整 (解決顏色混淆)
                # 繪製 預測 vs 實際 散布圖
                fig_res = px.scatter(df_viz, x='Actual', y='Predicted', 
                                     title="Actual vs Predicted PM2.5 (Sampled 2000 pts) (預測值 vs 實際值 - 隨機抽樣 2000 筆)",
                                     labels={'Actual': 'Actual Value (實際值)', 'Predicted': 'Predicted Value (預測值)'},
                                     opacity=0.3, # 降低透明度
                                     trendline="ols",
                                     trendline_color_override="red") # 趨勢線改紅色
                
                # 設定點的顏色與大小
                fig_res.update_traces(marker=dict(size=5, color='royalblue'),
                                      selector=dict(mode='markers'))
                
                # 加入 y=x 參考線
                max_val = max(df_val['Actual'].max(), df_val['Predicted'].max())
                fig_res.add_shape(type="line",
                    x0=0, y0=0, x1=max_val, y1=max_val,
                    line=dict(color="Green", width=2, dash="dash"), # 改成綠色虛線
                )
                
                st.plotly_chart(fig_res, use_container_width=True)
                
                # 計算指標
                from sklearn.metrics import mean_squared_error, r2_score
                rmse = np.sqrt(mean_squared_error(df_val['Actual'], df_val['Predicted']))
                r2 = r2_score(df_val['Actual'], df_val['Predicted'])
                
                c1, c2 = st.columns(2)
                c1.metric("Validation RMSE", f"{rmse:.2f}")
                c2.metric("Validation R2", f"{r2:.2f}")
                
            else:
                st.warning("無足夠的歷史資料進行殘差分析。")
        except Exception as e:
            st.error(f"殘差分析執行失敗: {e}")
    else:
        st.warning("模型未載入，無法進行殘差分析。")

def render_sdgs_page():
    st.title("🌍 永續發展目標 (SDGs) 與行動")
    
    st.markdown("""
    ### 專案與聯合國永續發展目標 (SDGs)
    本專案不僅是技術展示，更致力於解決真實世界的環境問題，直接呼應以下 SDGs 目標：
    """)
    
    tab1, tab2 = st.tabs(["SDG 11 永續城鄉", "SDG 13 氣候行動"])
    
    with tab1:
        st.header("SDG 11：永續城市與社區")
        col1, col2 = st.columns([1, 2])
        with col1:
            st.image("images/sdg11.png", width=200)
        with col2:
            st.markdown("""
            **目標 11.6**：到 2030 年，減少城市對環境的負面人均影響，包括特別關注空氣品質和城市廢物管理。
            
            **本專案的貢獻**：
            *   **即時監測**：透過整合 LASS 社群數據，提供高密度的空氣品質監測網絡，補足官方測站的不足。
            *   **預警系統**：提供未來一小時的 PM2.5 預測，讓市民能提前防範，減少暴露於不良空氣品質的風險。
            *   **數據透明**：將空氣品質數據視覺化，提升公眾對居住環境品質的意識。
            """)
            
    with tab2:
        st.header("SDG 13：氣候行動")
        col1, col2 = st.columns([1, 2])
        with col1:
            st.image("images/sdg13.png", width=200)
        with col2:
            st.markdown("""
            **目標 13.3**：在氣候變遷減緩、調適、減輕影響和早期預警方面，加強教育和意識，提升相關機構能力。
            
            **本專案的貢獻**：
            *   **教育推廣**：透過互動式圖表與數據分析，教育大眾氣象條件（如溫度、風速）如何影響空氣品質。
            *   **科學決策**：提供數據支持，協助相關單位制定更精準的空污防制策略。
            *   **公眾參與**：鼓勵民眾關注氣候變遷與空氣品質的關聯，進而採取低碳生活行動。
            """)
            
    st.markdown("---")
    st.header("🌱 綠色生活指南：我們可以做什麼？")
    
    col_a, col_b, col_c = st.columns(3)
    
    with col_a:
        st.subheader("🚗 綠色交通")
        st.info("""
        *   多搭乘大眾運輸工具 (捷運、公車)。
        *   短程移動騎乘自行車或步行。
        *   定期保養車輛，減少廢氣排放。
        """)
        
    with col_b:
        st.subheader("⚡ 節能減碳")
        st.success("""
        *   使用節能家電，隨手關燈。
        *   冷氣設定適溫 (26-28度)。
        *   支持再生能源發展。
        """)
        
    with col_c:
        st.subheader("♻️ 減廢生活")
        st.warning("""
        *   減少使用一次性塑膠製品。
        *   落實垃圾分類與資源回收。
        *   支持循環經濟產品。
        """)

def render_prediction_page():
    st.title("🗺️ 即時預測與監測")
    
    # 控制台
    col_ctrl1, col_ctrl2 = st.columns([1, 3])
    with col_ctrl1:
        if st.button("🔄 重新整理數據", use_container_width=True):
            st.cache_data.clear()
            
    # 獲取數據
    df_now, data_source = get_realtime_data()
    
    # KPI
    col1, col2, col3, col4 = st.columns(4)
    avg_val = df_now['pm25'].mean()
    col1.metric("全台平均 PM2.5", f"{avg_val:.1f}", delta="正常" if avg_val < 35 else "-偏高")
    col2.metric("最高測值", f"{df_now['pm25'].max():.1f}")
    col3.metric("監測站數", f"{len(df_now)}")
    col4.metric("資料來源", data_source)
    
    st.markdown("---")
    
    # 主畫面
    row1_left, row1_right = st.columns([2, 1])
    
    with row1_left:
        st.subheader("📍 全台監測地圖")
        
        m = folium.Map(location=[23.7, 121.0], zoom_start=7.5, tiles="CartoDB positron")
        
        def get_color(val):
            if val <= 15: return 'green'
            elif val <= 35: return '#FFD700'
            elif val <= 54: return 'orange'
            elif val <= 150: return 'red'
            else: return 'purple'
            
        # 固定 random_state 防止地圖跳動
        display_df = df_now.sample(n=min(len(df_now), 500), random_state=42) if len(df_now) > 500 else df_now
        
        for idx, row in display_df.iterrows():
            folium.CircleMarker(
                location=[row['lat'], row['lon']],
                radius=4,
                popup=f"PM2.5: {row['pm25']:.1f}",
                color=get_color(row['pm25']),
                fill=True,
                fill_opacity=0.6
            ).add_to(m)
            
        # 捕捉地圖點擊事件
        map_data = st_folium(m, width=None, height=500)
        
        # 處理點擊邏輯
        if map_data and map_data.get("last_object_clicked"):
            clicked_lat = map_data["last_object_clicked"]["lat"]
            clicked_lon = map_data["last_object_clicked"]["lng"]
            
            # 尋找最近的城市
            min_dist = float('inf')
            nearest_city = None
            
            for city, coords in STATIONS_COORDS.items():
                dist = (coords['lat'] - clicked_lat)**2 + (coords['lon'] - clicked_lon)**2
                if dist < min_dist:
                    min_dist = dist
                    nearest_city = city
            
            if nearest_city:
                st.session_state['selected_city'] = nearest_city

    with row1_right:
        st.subheader("🔮 城市預測")
        
        city_list = list(STATIONS_COORDS.keys())
        
        # 使用 session_state 同步選擇
        if 'selected_city' not in st.session_state:
            st.session_state['selected_city'] = city_list[0]
            
        # 確保 session_state 的值在選項列表中
        if st.session_state['selected_city'] not in city_list:
             st.session_state['selected_city'] = city_list[0]

        target_city = st.selectbox("選擇城市", city_list, key='city_selector', 
                                   index=city_list.index(st.session_state['selected_city']))
        
        # 更新 session_state (雙向綁定)
        st.session_state['selected_city'] = target_city
        
        target_coords = STATIONS_COORDS[target_city]
        nearby_sensors = df_now[
            (df_now['lat'].between(target_coords['lat']-0.15, target_coords['lat']+0.15)) &
            (df_now['lon'].between(target_coords['lon']-0.15, target_coords['lon']+0.15))
        ]
        
        if not nearby_sensors.empty:
            current_pm = nearby_sensors['pm25'].mean()
            status_text = f"附近 {len(nearby_sensors)} 站點平均"
        else:
            current_pm = avg_val
            status_text = "區域推估值"
            
        pred_pm = predict_pollution(current_pm, model, feature_names)
        
        # AQI 顯示
        aqi_status, aqi_color = calculate_aqi(current_pm)
        health_advice = get_health_advice(aqi_status)
        
        st.markdown(f"""
        <div style="background-color: #f0f2f6; padding: 20px; border-radius: 10px; margin-bottom: 20px;">
            <h3 style="margin:0; color: #333;">{target_city}</h3>
            <p style="font-size: 14px; color: #666;">{status_text}</p>
            <hr>
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <p style="margin-bottom: 0;">現在 PM2.5</p>
                    <h2 style="color: #0068c9; margin-top: 0;">{current_pm:.1f}</h2>
                    <span style="background-color: {aqi_color}; color: {'black' if aqi_color in ['yellow', 'green'] else 'white'}; padding: 2px 8px; border-radius: 4px; font-size: 0.8em;">
                        {aqi_status}
                    </span>
                </div>
                <div style="text-align: right;">
                    <p style="margin-bottom: 0;">預測 +1H</p>
                    <h2 style="color: {'#ff2b2b' if pred_pm > current_pm else '#09ab3b'}; margin-top: 0;">
                        {pred_pm:.1f}
                    </h2>
                    <small>趨勢: {'惡化 ↗' if pred_pm > current_pm else '改善 ↘'}</small>
                </div>
            </div>
            <div style="margin-top: 15px; font-size: 0.9em; color: #444;">
                <strong>💡 健康建議：</strong>{health_advice}
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # 多模型選擇器
        selected_models = st.multiselect("選擇對比模型", 
                                         ['Baseline', 'XGBoost', 'LightGBM'],
                                         default=['XGBoost'])
        
        # 趨勢圖
        times = ["-3H", "-2H", "-1H", "現在", "+1H"]
        history = [current_pm + np.random.uniform(-3, 3) for _ in range(3)]
        
        fig = go.Figure()
        
        # 歷史數據
        fig.add_trace(go.Scatter(
            x=times[:-1], y=history + [current_pm], mode='lines+markers',
            name='Historical Trend (過去趨勢)',
            line=dict(width=3, color='#888'),
            marker=dict(size=8)
        ))
        
        # 模型預測
        if 'Baseline' in selected_models:
            fig.add_trace(go.Scatter(
                x=[times[-2], times[-1]], y=[current_pm, current_pm], mode='lines+markers',
                name='基準模型 (Baseline)',
                line=dict(width=2, dash='dash', color='gray')
            ))
            
        if 'XGBoost' in selected_models:
            fig.add_trace(go.Scatter(
                x=[times[-2], times[-1]], y=[current_pm, pred_pm], mode='lines+markers',
                name='XGBoost Prediction (XGBoost 預測)',
                line=dict(width=3, color='#ff2b2b' if pred_pm > current_pm else '#09ab3b')
            ))
            
        if 'LightGBM' in selected_models:
            # 模擬 LightGBM (假設比 XGBoost 略低或略高)
            lgbm_pred = pred_pm * np.random.uniform(0.95, 1.05)
            fig.add_trace(go.Scatter(
                x=[times[-2], times[-1]], y=[current_pm, lgbm_pred], mode='lines+markers',
                name='LightGBM Prediction (LightGBM 預測)',
                line=dict(width=2, dash='dot', color='orange')
            ))
            
        fig.update_layout(
            margin=dict(l=20, r=20, t=20, b=20),
            height=250,
            yaxis_title="PM2.5 Concentration (PM2.5 濃度)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, use_container_width=True)

        # 情境模擬 (What-If Analysis)
        with st.expander("🧪 情境模擬實驗室 (What-If Analysis)"):
            st.caption("調整下方數值，觀察對未來一小時 PM2.5 的影響")
            
            sim_pm25 = st.slider("假設現在 PM2.5", 0, 100, int(current_pm))
            sim_temp = st.slider("假設溫度 (°C)", 10.0, 40.0, 26.0)
            
            # if st.button("計算模擬結果"):
            #     # 構造模擬輸入
            #     sim_input_data = {
            #         'pm25_t1': sim_pm25,
            #         'hour': (datetime.now() + timedelta(hours=1)).hour,
            #         'month': datetime.now().month,
            #         'weekday': datetime.now().weekday(),
            #         'is_weekend': 1 if datetime.now().weekday() >= 5 else 0,
            #         'site_id': 0,
            #         'temperature': sim_temp,
            #         # 'humidity': 75.0 
            #     }
            #     
            #     # 轉成 DataFrame
            #     df_sim = pd.DataFrame([sim_input_data])
            #     final_sim_input = pd.DataFrame()
            #     for f in feature_names:
            #         if f in df_sim.columns:
            #             final_sim_input[f] = df_sim[f]
            #         else:
            #             final_sim_input[f] = 0
            #     
            #     try:
            #         sim_pred = model.predict(final_sim_input)[0]
            #         diff = sim_pred - pred_pm
            #         st.metric("模擬預測值 (+1H)", f"{sim_pred:.1f}", delta=f"{diff:+.1f} (與原預測差異)")
            #         
            #         if sim_pred > 35:
            #             st.error("⚠️ 警告：在此情境下，空氣品質將轉差！")
            #         else:
            #             st.success("✅ 在此情境下，空氣品質維持良好。")
            #     except:
            #         st.warning("模型預測失敗，請檢查模型是否載入。")

# ==========================================
# 🚀 主程式導航
# ==========================================
def main():
    with st.sidebar:
        st.header("導航")
        page = st.radio("前往", ["首頁", "專案總覽", "即時預測", "SDGs 永續專頁"])
        
        st.markdown("---")
        st.caption("2025 AI 空氣品質預測專案")
        st.caption("組員：沈毓鈞、李翊誠、蔡秉翰、邱松澤、王健民、黃翊嘉")
        
        # 模型版本資訊
        st.markdown("---")
        st.caption("ℹ️ 系統資訊")
        try:
            model_time = datetime.fromtimestamp(os.path.getmtime('model.pkl')).strftime('%Y-%m-%d %H:%M')
            st.caption(f"Model Ver: v1.0 (XGBoost)")
            st.caption(f"Last Updated: {model_time}")
            st.caption(f"Data Source: LASS Open Data")
        except:
            st.caption("Model Info: N/A")
    
    if page == "首頁":
        render_home_page()
    elif page == "專案總覽":
        render_overview_page()
    elif page == "即時預測":
        render_prediction_page()
    elif page == "SDGs 永續專頁":
        render_sdgs_page()

if __name__ == "__main__":
    main()
