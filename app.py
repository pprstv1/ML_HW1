import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# Загрузка модели и данных
@st.cache_data
def load_model():
    with open('models/best_model.pkl', 'rb') as f:
        model_data = pickle.load(f)
    return model_data

@st.cache_data
def load_eda_data():
    with open('models/eda_data.pkl', 'rb') as f:
        eda_data = pickle.load(f)
    return eda_data

# Сервис
st.title('Предсказание стоимости автомобилей')
st.markdown('---')

try:
    model_data = load_model()
    eda_data = load_eda_data()
except FileNotFoundError as e:
    st.error(f'Ошибка загрузки файлов: {e}.')
    st.stop()

model = model_data['model']
scaler = model_data['scaler']
encoder = model_data['encoder']
cat_features = model_data['cat_features']
num_features = model_data['num_features']
df_train = eda_data['df_train']
df_test = eda_data['df_test']
corr_matrix = eda_data['corr_matrix']

# Боковая панель навигации
page = st.sidebar.selectbox(
    'Разделы',
    ['Главная', 'EDA графики', 'Предсказание', 'Веса модели']
)

if page == 'Главная':
    st.header('Информация о модели')
    st.write(f"**Тип модели:** Ridge Regression")
    st.write(f"**Метрика R2 на тесте:** {model_data.get('test_r2_ridge', 'N/A'):.4f}")
    
    st.header('Описание')
    st.write("""
    Это приложение позволяет:
    - Просматривать основные информативные графики/гистограммы в рамках EDA
    - На вход запрашивать csv-файл с признаками объектов или запрашивать признаки объекта в окошках для ввода, и применять на поступивших объектах модель
    - Визуализировать веса обученной модели
    """)

elif page == 'EDA графики':
    st.header('Графики EDA')
    
    numeric_cols = df_train.select_dtypes(include=[np.number]).columns
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        'Распределения df_train', 
        'Распределения df_test', 
        'Тепловая карта df_train', 
        'Распределение selling_price',
        'Разброс по категориям'
    ])
    
    with tab1:
        st.subheader('Распределения df_train')
        fig = sns.pairplot(df_train[numeric_cols])
        st.pyplot(fig.fig)
    
    with tab2:
        st.subheader('Распределения df_test')
        fig = sns.pairplot(df_test[numeric_cols])
        st.pyplot(fig.fig)
    
    with tab3:
        st.subheader('Тепловая карта df_train')
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f', ax=ax)
        ax.set_title('Тепловая карта df_train')
        plt.tight_layout()
        st.pyplot(fig)
        
        st.write('Корреляция с целевой переменной:')
        corr_target = corr_matrix['selling_price'].sort_values(ascending=False)
        st.dataframe(corr_target)
    
    with tab4:
        st.subheader('Распределение selling_price')
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(df_train['selling_price'], bins=50, alpha=0.7)
        ax.set_title('Распределение selling_price')
        ax.set_xlabel('selling_price')
        ax.set_ylabel('count')
        ax.set_xscale('linear')
        plt.tight_layout()
        st.pyplot(fig)
    
    with tab5:
        st.subheader('Разброс по категориям')
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        sns.boxplot(data=df_train, x='fuel', y='selling_price', ax=axes[0,0])
        sns.boxplot(data=df_train, x='transmission', y='selling_price', ax=axes[0,1])
        sns.boxplot(data=df_train, x='seller_type', y='selling_price', ax=axes[1,0])
        sns.boxplot(data=df_train, x='owner', y='selling_price', ax=axes[1,1])
        plt.tight_layout()
        st.pyplot(fig)

elif page == 'Предсказание':
    st.header('Предсказание стоимости автомобиля')
    
    input_method = st.radio(
        'Выберите способ ввода данных',
        ['Ручной ввод', 'Загрузка CSV файла']
    )
    
    if input_method == 'Ручной ввод':
        st.subheader('Введите параметры автомобиля')
        
        col1, col2 = st.columns(2)
        
        with col1:
            year = st.number_input('Год выпуска', min_value=1990, max_value=2024, value=2020, step=1)
            km_driven = st.number_input('Пробег (км)', min_value=0, value=50000, step=1000)
            mileage = st.number_input('Расход топлива (kmpl)', min_value=0.0, value=20.0, step=0.1)
            engine = st.number_input('Объем двигателя (CC)', min_value=0, value=1500, step=100)
            max_power = st.number_input('Мощность (bhp)', min_value=0.0, value=100.0, step=1.0)
        
        with col2:
            fuel = st.selectbox('Тип топлива', ['Petrol', 'Diesel', 'CNG', 'LPG', 'Electric'])
            seller_type = st.selectbox('Тип продавца', ['Individual', 'Dealer', 'Trustmark Dealer'])
            transmission = st.selectbox('Трансмиссия', ['Manual', 'Automatic'])
            owner = st.selectbox('Владелец', ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner', 'Test Drive Car'])
            seats = st.selectbox('Количество мест', [2, 4, 5, 6, 7, 8, 9, 10, 14])
        
        if st.button('Предсказать стоимость'):
            input_data = pd.DataFrame({
                'year': [year],
                'km_driven': [km_driven],
                'mileage': [mileage],
                'engine': [engine],
                'max_power': [max_power],
                'fuel': [fuel],
                'seller_type': [seller_type],
                'transmission': [transmission],
                'owner': [owner],
                'seats': [seats]
            })
            
            # Предобработка
            num_data = input_data[num_features]
            cat_data = input_data[cat_features].astype(str)
            
            # Кодировка
            cat_encoded = encoder.transform(cat_data)
            cat_df = pd.DataFrame(cat_encoded, columns=encoder.get_feature_names_out(cat_features))

            X_input = pd.concat([num_data.reset_index(drop=True), cat_df.reset_index(drop=True)], axis=1)
            
            # Scaler
            X_input_scaled = scaler.transform(X_input)
            
            # Предсказание
            prediction = model.predict(X_input_scaled)[0]
            
            st.success(f'**Предсказанная стоимость: {prediction:,.0f}**')
    
    else:
        st.subheader('Загрузка CSV файла')
        uploaded_file = st.file_uploader("Выберите CSV файл", type=['csv'])
        
        if uploaded_file is not None:
            try:
                df_upload = pd.read_csv(uploaded_file)
                st.write('Загруженные данные:')
                st.dataframe(df_upload.head())
                
                # Проверка столбцов
                required_cols = num_features + cat_features
                missing_cols = [col for col in required_cols if col not in df_upload.columns]
                
                if missing_cols:
                    st.error(f'Отсутствуют столбцы: {missing_cols}')
                else:
                    if st.button('Предсказать'):
                        # Предобработка
                        num_data = df_upload[num_features]
                        cat_data = df_upload[cat_features].astype(str)
                        
                        # Кодировка
                        cat_encoded = encoder.transform(cat_data)
                        cat_df = pd.DataFrame(cat_encoded, columns=encoder.get_feature_names_out(cat_features))

                        X_input = pd.concat([num_data.reset_index(drop=True), cat_df.reset_index(drop=True)], axis=1)
                        
                        # Scaler
                        X_input_scaled = scaler.transform(X_input)
                        
                        # Предсказание
                        predictions = model.predict(X_input_scaled)
                        df_upload['predicted_price'] = predictions
                        
                        st.success('Успешно!')
                        st.dataframe(df_upload[required_cols + ['predicted_price']])
                        
                        # Статистика
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric('Средняя цена', f'{predictions.mean():,.0f}')
                        with col2:
                            st.metric('Мин. цена', f'{predictions.min():,.0f}')
                        with col3:
                            st.metric('Макс. цена', f'{predictions.max():,.0f}')
            
            except Exception as e:
                st.error(f'Ошибка: {e}')

elif page == 'Веса модели':
    st.header('Веса обученной модели')

    coef = model.coef_
    feature_names_all = num_features + list(encoder.get_feature_names_out(cat_features))

    coef_df = pd.DataFrame({
        'Признак': feature_names_all,
        'Коэффициент': coef,
        '|Коэффициент|': np.abs(coef)
    }).sort_values('|Коэффициент|', ascending=False)


    fig, ax = plt.subplots(figsize=(12, 8))
    colors = ['green' if x > 0 else 'red' for x in coef_df['Коэффициент']]
    y_pos = range(len(coef_df))
    ax.barh(y_pos, coef_df['Коэффициент'], color=colors)
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(coef_df['Признак'], fontsize=9)
    ax.set_xlabel('Значение коэффициента')
    ax.set_title('Веса обученной модели')
    ax.invert_yaxis()
    plt.tight_layout()
    st.pyplot(fig)

    st.dataframe(coef_df, use_container_width=True)