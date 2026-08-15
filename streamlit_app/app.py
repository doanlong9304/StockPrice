import streamlit as st
import pandas as pd
import numpy as np
import joblib # Để tải mô hình và scaler
from datetime import datetime, timedelta
import matplotlib.pyplot as plt # Để vẽ biểu đồ

# --- HÀM TẠO ĐẶC TRƯNG CHO DỰ BÁO LẶP (QUAN TRỌNG NHẤT) ---
def create_features_for_iterative_prediction(df_history_segment_for_feature_calc, 
                                             feature_names_ordered_list, 
                                             target_date_for_time_features):
    """
    Tạo các đặc trưng cho MỘT ngày dự báo (target_date_for_time_features),
    dựa trên df_history_segment_for_feature_calc (dữ liệu lịch sử KẾT THÚC vào ngày TRƯỚC target_date_for_time_features).
    Hàm này sẽ lấy dữ liệu của ngày cuối cùng trong df_history_segment_for_feature_calc làm cơ sở 
    để tạo các đặc trưng (lag, chỉ báo) cho việc dự báo target_date_for_time_features.
    """
    df_calc = df_history_segment_for_feature_calc.copy() # Làm việc trên bản sao

    # --- A. TÍNH TOÁN CÁC CỘT CƠ SỞ VÀ CHỈ BÁO TRÊN TOÀN BỘ df_calc ---
    if 'Close' in df_calc.columns:
        df_calc.loc[:, 'Daily_Return_Calc'] = df_calc['Close'].pct_change()
    else:
        st.error("Thiếu cột 'Close' để tính Daily_Return trong create_features.")
        return pd.DataFrame() # Trả về rỗng nếu lỗi nghiêm trọng

    # Tính các chỉ báo kỹ thuật
    # Đảm bảo đủ dữ liệu cho rolling windows
    min_window_needed = 50 # Ví dụ, nếu SMA lớn nhất là 50
    if len(df_calc) >= min_window_needed:
        df_calc.loc[:, 'SMA_10_Calc'] = df_calc['Close'].rolling(window=10, min_periods=1).mean()
        df_calc.loc[:, 'SMA_20_Calc'] = df_calc['Close'].rolling(window=20, min_periods=1).mean()
        df_calc.loc[:, 'SMA_50_Calc'] = df_calc['Close'].rolling(window=50, min_periods=1).mean()
        df_calc.loc[:, 'EMA_10_Calc'] = df_calc['Close'].ewm(span=10, adjust=False, min_periods=1).mean()
        df_calc.loc[:, 'EMA_20_Calc'] = df_calc['Close'].ewm(span=20, adjust=False, min_periods=1).mean()

        def calculate_rsi_app(series, period=14):
            if not isinstance(series, pd.Series) or len(series.dropna()) < period + 1 :
                return pd.Series(np.nan, index=series.index)
            delta = series.diff(1)
            gain = (delta.where(delta > 0, 0.0)).rolling(window=period, min_periods=1).mean()
            loss = (-delta.where(delta < 0, 0.0)).rolling(window=period, min_periods=1).mean()
            rs = gain / loss
            rs[loss == 0] = np.where(gain[loss == 0] > 0, np.inf, 0)
            rsi = 100 - (100 / (1 + rs))
            rsi[np.isinf(rs) & (rs > 0)] = 100; rsi[rs == 0] = 50
            return rsi
        df_calc.loc[:, 'RSI_14_Calc'] = calculate_rsi_app(df_calc['Close'], period=14)

        ema12 = df_calc['Close'].ewm(span=12, adjust=False, min_periods=1).mean()
        ema26 = df_calc['Close'].ewm(span=26, adjust=False, min_periods=1).mean()
        df_calc.loc[:, 'MACD_Calc'] = ema12 - ema26
        df_calc.loc[:, 'MACD_Signal_Calc'] = df_calc['MACD_Calc'].ewm(span=9, adjust=False, min_periods=1).mean()
        
        if 'SMA_20_Calc' in df_calc.columns:
            std20 = df_calc['Close'].rolling(window=20, min_periods=1).std()
            df_calc.loc[:, 'Bollinger_Upper_Calc'] = df_calc['SMA_20_Calc'] + (std20 * 2)
            df_calc.loc[:, 'Bollinger_Lower_Calc'] = df_calc['SMA_20_Calc'] - (std20 * 2)
    else: # Nếu không đủ dữ liệu, gán NaN cho tất cả chỉ báo
        indicator_cols_calc = ['SMA_10_Calc', 'SMA_20_Calc', 'SMA_50_Calc', 'EMA_10_Calc', 'EMA_20_Calc', 
                               'RSI_14_Calc', 'MACD_Calc', 'MACD_Signal_Calc', 'Bollinger_Upper_Calc', 'Bollinger_Lower_Calc']
        for col in indicator_cols_calc: df_calc[col] = np.nan


    # --- B. TẠO DATAFRAME 1 DÒNG CHO NGÀY DỰ BÁO (target_date_for_time_features) ---
    # Dòng này sẽ chứa các đặc trưng của ngày T để dự báo cho T+1
    # Do đó, các giá trị "gốc" (Open, High, Low, Close, Volume, Last, Daily_Return) là của ngày T (ngày cuối trong df_calc)
    # Các đặc trưng "Lag" cũng là của ngày T (ví dụ Close_Lag1 của T là Close của T-1)
    # Các đặc trưng "thời gian" (DayOfWeek, etc.) là của ngày T+1 (target_date_for_time_features)
    
    features_for_pred_dict = {}
    last_actual_data_row = df_calc.iloc[-1] # Dữ liệu của ngày T (ngày cuối cùng có trong segment)

    # 1. Đặc trưng thời gian cho ngày T+1 (target_date_for_time_features)
    features_for_pred_dict['DayOfWeek'] = target_date_for_time_features.dayofweek
    features_for_pred_dict['Month'] = target_date_for_time_features.month
    features_for_pred_dict['Quarter'] = target_date_for_time_features.quarter
    features_for_pred_dict['Year'] = target_date_for_time_features.year

    # 2. Đặc trưng trễ (Lấy từ df_calc, chúng là các giá trị của T, T-1, T-2,...)
    # Ví dụ: Close_Lag1 cho ngày T+1 (ngày đang được tạo features) là Close của ngày T
    cols_to_lag_app = ['Close', 'Volume', 'Daily_Return', 'Open', 'High', 'Low']
    n_lags_app = 5
    for col_name_lag in cols_to_lag_app:
        actual_col_for_lag = 'Daily_Return_Calc' if col_name_lag == 'Daily_Return' else col_name_lag
        if actual_col_for_lag in df_calc.columns:
            for i in range(1, n_lags_app + 1):
                if len(df_calc) >= i: # Đảm bảo có đủ dòng để lấy lag
                    # Lag i cho ngày T+1 là giá trị của (ngày T) - (i-1) ngày
                    features_for_pred_dict[f'{col_name_lag}_Lag{i}'] = df_calc[actual_col_for_lag].iloc[-i]
                else:
                    features_for_pred_dict[f'{col_name_lag}_Lag{i}'] = np.nan
        else:
             for i in range(1, n_lags_app + 1):
                features_for_pred_dict[f'{col_name_lag}_Lag{i}'] = np.nan

    # 3. Các chỉ báo kỹ thuật (lấy giá trị của ngày T từ df_calc)
    features_for_pred_dict['SMA_10'] = last_actual_data_row.get('SMA_10_Calc', np.nan)
    features_for_pred_dict['SMA_20'] = last_actual_data_row.get('SMA_20_Calc', np.nan)
    features_for_pred_dict['SMA_50'] = last_actual_data_row.get('SMA_50_Calc', np.nan)
    features_for_pred_dict['EMA_10'] = last_actual_data_row.get('EMA_10_Calc', np.nan)
    features_for_pred_dict['EMA_20'] = last_actual_data_row.get('EMA_20_Calc', np.nan)
    features_for_pred_dict['RSI_14'] = last_actual_data_row.get('RSI_14_Calc', np.nan)
    features_for_pred_dict['MACD'] = last_actual_data_row.get('MACD_Calc', np.nan)
    features_for_pred_dict['MACD_Signal'] = last_actual_data_row.get('MACD_Signal_Calc', np.nan)
    features_for_pred_dict['Bollinger_Upper'] = last_actual_data_row.get('Bollinger_Upper_Calc', np.nan)
    features_for_pred_dict['Bollinger_Lower'] = last_actual_data_row.get('Bollinger_Lower_Calc', np.nan)

    # 4. Các đặc trưng gốc không trễ (lấy giá trị của ngày T)
    original_cols_needed = ['Open', 'High', 'Low', 'Close', 'Prev Close', 'VWAP', 
                             'Volume', 'Turnover', 'Deliverable Volume', '%Deliverble', 'Last', 'Daily_Return']
    for col in original_cols_needed:
        col_source = 'Daily_Return_Calc' if col == 'Daily_Return' else col
        features_for_pred_dict[col] = last_actual_data_row.get(col_source, np.nan)
        if pd.isna(features_for_pred_dict[col]):
             st.sidebar.warning(f"Đặc trưng gốc '{col}' bị thiếu/NaN cho ngày {last_actual_data_row.name.strftime('%Y-%m-%d')}, dùng để tạo feature cho {target_date_for_time_features.strftime('%Y-%m-%d')}.")


    # Tạo DataFrame một dòng
    features_df_one_row = pd.DataFrame([features_for_pred_dict])
    
    # Đảm bảo tất cả các cột trong feature_names_ordered_list đều có, nếu thiếu thì điền NaN
    for col_f in feature_names_ordered_list:
        if col_f not in features_df_one_row.columns:
            features_df_one_row[col_f] = np.nan
            st.sidebar.warning(f"Đặc trưng '{col_f}' không được tạo tự động, gán NaN.")
            
    # Sắp xếp lại cột và điền NaN (nếu còn)
    try:
        features_df_one_row = features_df_one_row[feature_names_ordered_list]
    except KeyError as e:
        st.error(f"Lỗi Key Error khi sắp xếp cột: {e}. Cột mong đợi: {feature_names_ordered_list}. Cột có: {features_df_one_row.columns.tolist()}")
        return pd.DataFrame()
    
    if features_df_one_row.isnull().any().any():
        nan_cols_final = features_df_one_row.columns[features_df_one_row.isnull().any()].tolist()
        st.warning(f"Một số đặc trưng có giá trị NaN: {nan_cols_final} cho ngày dự báo {target_date_for_time_features.strftime('%Y-%m-%d')}. Sẽ điền bằng 0.")
        features_df_one_row.fillna(0, inplace=True) # Điền 0 cho các NaN còn lại
        
    return features_df_one_row


# --- TẢI MÔ HÌNH, SCALER, VÀ TÊN ĐẶC TRƯNG ---
@st.cache_resource
def load_resources_app():
    try:
        model = joblib.load('svr_tuned_model.joblib')
        feature_scaler = joblib.load('feature_scaler.joblib')
        with open('feature_names.txt', 'r') as f:
            feature_names = [line.strip() for line in f.readlines()]
        st.session_state['resources_loaded_ok'] = True # Đặt cờ khi tải thành công
        return model, feature_scaler, feature_names
    except Exception as e:
        st.error(f"LỖI TẢI TÀI NGUYÊN: {e}. Đảm bảo các file `svr_tuned_model.joblib`, `feature_scaler.joblib`, `feature_names.txt` ở cùng thư mục với `app.py`.")
        st.session_state['resources_loaded_ok'] = False
        return None, None, None

# Chỉ tải một lần trừ khi có lỗi
if 'resources_loaded_ok' not in st.session_state or not st.session_state['resources_loaded_ok']:
    model_loaded, scaler_loaded, feature_names_list = load_resources_app()
    if model_loaded and scaler_loaded and feature_names_list: # Lưu vào session state nếu tải thành công
        st.session_state['model_loaded'] = model_loaded
        st.session_state['scaler_loaded'] = scaler_loaded
        st.session_state['feature_names_list'] = feature_names_list
else: # Lấy từ session state nếu đã tải
    model_loaded = st.session_state.get('model_loaded')
    scaler_loaded = st.session_state.get('scaler_loaded')
    feature_names_list = st.session_state.get('feature_names_list')


# --- GIAO DIỆN STREAMLIT ---
st.title("📈 Hệ thống Hỗ trợ Quyết định: Dự báo Giá Đóng Cửa Cổ phiếu Axis Bank")
st.markdown("Mô hình sử dụng: **SVR (Tuned)**")

if model_loaded and scaler_loaded and feature_names_list:
    st.sidebar.header("Tải Dữ liệu Lịch sử")
    st.sidebar.markdown("Cung cấp file `AXISBANK.csv` chứa dữ liệu lịch sử đến ngày gần nhất.")
    uploaded_file_app = st.sidebar.file_uploader("Tải file CSV của bạn", type="csv", key="data_uploader_main")

    df_for_prediction_input = None
    if uploaded_file_app is not None:
        try:
            df_for_prediction_input = pd.read_csv(uploaded_file_app)
            st.sidebar.success(f"Đã tải: {uploaded_file_app.name}")
        except Exception as e:
            st.sidebar.error(f"Lỗi đọc file: {e}")
    else:
        st.sidebar.info("Chưa có file nào được tải lên.")

    num_days_to_forecast = st.sidebar.number_input("Số ngày muốn dự báo tới:", min_value=1, max_value=30, value=1, step=1, key="num_days_forecast")

    if st.button(f"Thực hiện Dự báo cho {num_days_to_forecast} Ngày Tiếp theo", key="predict_button_main"):
        if df_for_prediction_input is None:
            st.warning("Vui lòng tải lên file dữ liệu lịch sử AXISBANK.csv.")
        else:
            with st.spinner(f"Đang dự báo cho {num_days_to_forecast} ngày..."):
                df_historical_processed = df_for_prediction_input.copy()

                required_cols_input = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume'] # Các cột tối thiểu cần có
                if not all(col in df_historical_processed.columns for col in required_cols_input):
                    st.error(f"File dữ liệu tải lên thiếu một hoặc nhiều cột cần thiết: {required_cols_input}")
                else:
                    try:
                        df_historical_processed['Date'] = pd.to_datetime(df_historical_processed['Date'])
                        df_historical_processed = df_historical_processed.set_index('Date').sort_index()
                        
                        N_DAYS_HISTORY_FOR_FEATURES = 60 # Số ngày lịch sử tối thiểu để tạo features
                        if len(df_historical_processed) < N_DAYS_HISTORY_FOR_FEATURES:
                            st.error(f"Dữ liệu lịch sử không đủ. Cần ít nhất {N_DAYS_HISTORY_FOR_FEATURES} ngày. Hiện có: {len(df_historical_processed)} ngày.")
                        else:
                            current_data_for_iteration = df_historical_processed.copy()
                            all_predictions_list = []
                            all_prediction_dates_list = []
                            
                            last_known_date_in_history = current_data_for_iteration.index[-1]

                            for i in range(num_days_to_forecast):
                                # Xác định ngày tiếp theo cần dự báo (là ngày làm việc)
                                if not all_prediction_dates_list: # Lần đầu
                                    next_target_date = last_known_date_in_history + pd.offsets.BDay(1)
                                else: # Các lần sau
                                    next_target_date = all_prediction_dates_list[-1] + pd.offsets.BDay(1)
                                
                                # Lấy segment dữ liệu lịch sử (bao gồm cả các dự báo trước đó)
                                # để tạo feature cho next_target_date
                                segment = current_data_for_iteration.iloc[-N_DAYS_HISTORY_FOR_FEATURES:]
                                
                                features_for_this_step_df = create_features_for_iterative_prediction(
                                    segment, 
                                    feature_names_list, 
                                    next_target_date # Ngày T+1 mà features đang được tạo cho
                                )

                                if features_for_this_step_df.empty or features_for_this_step_df.isnull().values.any():
                                    st.error(f"Không thể tạo đặc trưng hợp lệ cho ngày {next_target_date.strftime('%Y-%m-%d')}. Dừng dự báo lặp.")
                                    nan_cols = features_for_this_step_df.columns[features_for_this_step_df.isnull().any()].tolist()
                                    st.info(f"Các cột có NaN: {nan_cols}")
                                    st.dataframe(features_for_this_step_df) # In ra để debug
                                    break 
                                
                                features_scaled_this_step = scaler_loaded.transform(features_for_this_step_df)
                                prediction_value = model_loaded.predict(features_scaled_this_step)[0]
                                
                                all_predictions_list.append(prediction_value)
                                all_prediction_dates_list.append(next_target_date)

                                # Cập nhật current_data_for_iteration với giá trị dự báo này
                                new_row_data_iter = {}
                                new_row_data_iter['Open'] = prediction_value # Giả định
                                new_row_data_iter['High'] = prediction_value # Giả định
                                new_row_data_iter['Low'] = prediction_value  # Giả định
                                new_row_data_iter['Close'] = prediction_value
                                if 'Volume' in current_data_for_iteration.columns:
                                    new_row_data_iter['Volume'] = current_data_for_iteration['Volume'].iloc[-1] # Giữ nguyên Volume
                                else: new_row_data_iter['Volume'] = 0
                                # Các cột khác sẽ được ffill

                                new_row_df_iter = pd.DataFrame([new_row_data_iter], index=[next_target_date])
                                current_data_for_iteration = pd.concat([current_data_for_iteration, new_row_df_iter])
                                # Điền các cột còn thiếu bằng ffill
                                # CHÚ Ý: Cần đảm bảo tất cả các cột mà create_features_for_iterative_prediction cần
                                # đều có mặt hoặc được tạo ra một cách hợp lý.
                                for col_original in df_historical_processed.columns:
                                    if col_original not in current_data_for_iteration.columns:
                                        current_data_for_iteration[col_original] = np.nan # Thêm cột nếu thiếu
                                current_data_for_iteration = current_data_for_iteration.ffill()


                            if all_predictions_list: # Nếu có dự báo
                                st.subheader(f"Kết quả Dự báo cho {len(all_predictions_list)} Ngày Tiếp theo:")
                                predictions_df_display_multi = pd.DataFrame({
                                    'Ngày Dự báo': [d.strftime('%Y-%m-%d') for d in all_prediction_dates_list],
                                    'Giá Đóng Cửa Dự báo': [f"{p:.2f}" for p in all_predictions_list]
                                })
                                st.table(predictions_df_display_multi)

                                st.subheader("Biểu đồ Lịch sử Giá và Chuỗi Dự báo")
                                history_to_plot_multi_app = df_historical_processed['Close'].iloc[-60:]
                                plt.figure(figsize=(12, 6))
                                plt.plot(history_to_plot_multi_app.index, history_to_plot_multi_app.values, label='Lịch sử giá Close', marker='.', linestyle='-')
                                forecast_series_multi_app = pd.Series(all_predictions_list, index=pd.to_datetime(all_prediction_dates_list))
                                plt.plot(forecast_series_multi_app.index, forecast_series_multi_app.values, label=f'{len(all_predictions_list)}-Day Forecast', marker='*', color='red', linestyle='--')
                                plt.title(f"Lịch sử Giá và Dự báo {len(all_predictions_list)} Ngày Tiếp theo")
                                plt.xlabel("Ngày"); plt.ylabel("Giá Đóng Cửa"); plt.legend(); plt.grid(True); plt.xticks(rotation=45); plt.tight_layout()
                                st.pyplot(plt)

                    except Exception as e_main_multi_app:
                        st.error(f"Đã có lỗi xảy ra trong quá trình dự báo nhiều ngày: {e_main_multi_app}")
                        import traceback
                        st.error(f"Traceback: {traceback.format_exc()}")
else:
    st.error("Không thể tải mô hình hoặc các tài nguyên cần thiết cho ứng dụng.")

st.sidebar.markdown("---")
st.sidebar.markdown("Phát triển bởi: Nguyễn Văn Dương")
st.sidebar.markdown("GVHD: TS. Trần Ngọc Thăng")