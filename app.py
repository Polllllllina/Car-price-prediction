import pickle
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

folder = Path(__file__).resolve().parent
num_cols = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'torque', 'seats', 'max_torque_rpm']
cat_cols = ['name', 'fuel', 'seller_type', 'transmission', 'owner']

st.set_page_config(page_title='Стоимость автомобилей', page_icon='🐱', layout='wide')

@st.cache_resource
def load_model():
    with open(folder / 'model.pickle', 'rb') as file:
        return pickle.load(file)

@st.cache_data
def load_data():
    return pd.read_csv(folder / 'eda.csv')


def prepare_data(df):
    missing = [col for col in num_cols + cat_cols if col not in df.columns]
    if missing:
        raise ValueError('Не хватает столбцов: ' + ', '.join(missing))

    df = df[num_cols + cat_cols].copy()
    if df.empty:
        raise ValueError('Нет данных для прогноза')

    for col in cat_cols:
        df[col] = df[col].astype('string').str.strip()
        if df[col].isna().any() or df[col].eq('').any():
            raise ValueError(f'Заполните столбец {col}')

    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors='raise')
        if not np.isfinite(df[col]).all() or (df[col] < 0).any():
            raise ValueError(f'Некорректные значения в {col}')

    for col in ['year', 'engine', 'seats']:
        if (df[col] <= 0).any() or (df[col] % 1 != 0).any():
            raise ValueError(f'{col} должен быть положительным целым числом')
        df[col] = df[col].astype(int)

    df['model_family'] = df['name'].str.split().str[:2].str.join(' ')
    df['name'] = df['name'].str.split().str[0]
    engine_liters = df['engine'].clip(lower=1) / 1000
    df['power_per_liter'] = df['max_power'] / engine_liters
    df['torque_per_liter'] = df['torque'] / engine_liters
    df['year_squared'] = (df['year'] - 2000) ** 2
    df['power_squared'] = df['max_power'] ** 2
    df['year_power'] = (df['year'] - 2000) * df['max_power']
    df['many_owners'] = df['owner'].isin(['Third Owner', 'Fourth & Above Owner']).astype(int)
    df['dealer_few_owners'] = (df['owner'].isin(['First Owner', 'Second Owner']) & df['seller_type'].isin(['Dealer', 'Trustmark Dealer'])).astype(int)

    return df[list(model.feature_names_in_)]


def show_plot(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


st.title('🐱🚗 Предсказание стоимости автомобиля')
model = load_model()
viborka = load_data()
st.write('Модель: Ridge Regression, Experiment 2')
st.write('R2 на тесте: 0.9041 | Бизнес-метрика: 37% | Кастомная ошибка: 0.3974')

st.sidebar.title('🐾 Меню')
page = st.sidebar.radio('Раздел', ['📊 EDA', '🚘 Предсказание цены', '⚙️ Коэффициенты модели'])
st.sidebar.caption('Котик поможет оценить вашу машину 🐈')

if page == '📊 EDA':
    st.header('📊 Анализ данных')
    st.write('Количество объектов:', len(viborka))
    st.dataframe(viborka.head())

    priznak = st.selectbox('Распределение признака', ['selling_price'] + num_cols)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(viborka[priznak], bins=30, ax=ax)
    show_plot(fig)

    priznak2 = st.selectbox('Зависимость цены от признака', num_cols, index=4)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.scatterplot(data=viborka, x=priznak2, y='selling_price', alpha=0.4, ax=ax)
    show_plot(fig)

    category = st.selectbox('Категориальный признак', cat_cols[1:])
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=viborka, x='selling_price', y=category, ax=ax)
    show_plot(fig)

    method = st.radio('Корреляция', ['pearson', 'spearman'])
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(viborka[num_cols + ['selling_price']].corr(method=method), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
    show_plot(fig)

elif page == '🚘 Предсказание цены':
    st.header('🚘 Предсказание стоимости')
    variant = st.radio('Как вводить данные?', ['🐾 Вручную', '📁 CSV'])

    if variant == '🐾 Вручную':
        medians = viborka[num_cols].median()
        with st.form('car'):
            car = {}
            car['name'] = st.text_input('Полное название автомобиля', value=str(viborka['name'].iloc[0]))
            car['year'] = st.number_input('Год выпуска', 1900, 2100, int(medians['year']))
            car['km_driven'] = st.number_input('Пробег, км', min_value=0, value=int(medians['km_driven']))
            car['mileage'] = st.number_input('Экономичность, км/л или км/кг', min_value=0.0, value=float(medians['mileage']))
            car['engine'] = st.number_input('Объём двигателя, см³', min_value=1, value=int(medians['engine']))
            car['max_power'] = st.number_input('Мощность, bhp', min_value=0.0, value=float(medians['max_power']))
            car['torque'] = st.number_input('Крутящий момент, Н·м', min_value=0.0, value=float(medians['torque']))
            car['max_torque_rpm'] = st.number_input('Обороты максимального момента, об/мин', min_value=0.0, value=float(medians['max_torque_rpm']))
            car['seats'] = st.selectbox('Количество мест', sorted(viborka['seats'].astype(int).unique().tolist()))
            for col in cat_cols[1:]:
                car[col] = st.selectbox(col, sorted(viborka[col].dropna().unique().tolist()))
            submitted = st.form_submit_button('🚗 Предсказать цену')

        if submitted:
            try:
                cena = model.predict(prepare_data(pd.DataFrame([car])))[0]
                st.success(f'😺 Предсказанная стоимость: {cena:,.0f}')
                if cena < 0:
                    st.warning('Модель дала отрицательную цену, прогноз ненадёжен')
            except Exception as error:
                st.error(str(error))

    else:
        st.write('CSV должен содержать очищенные признаки без единиц измерения. Полное название автомобиля указывается в name, крутящий момент в Н·м.')
        st.write(', '.join(cat_cols + num_cols))
        if (folder / 'example.csv').exists():
            st.download_button('📥 Скачать пример CSV', (folder / 'example.csv').read_bytes(), 'example.csv', 'text/csv')
        file = st.file_uploader('Загрузите CSV', type='csv')
        if file is not None:
            try:
                data = pd.read_csv(file)
                data['predicted_price'] = model.predict(prepare_data(data))
                st.dataframe(data)
                if (data['predicted_price'] < 0).any():
                    st.warning('Есть отрицательные прогнозы')
                st.download_button('📥 Скачать результат', data.to_csv(index=False).encode('utf-8'), 'predictions.csv', 'text/csv')
            except Exception as error:
                st.error(str(error))
    st.caption('Цены указаны в денежных единицах исходных данных. Прогноз является приблизительным.')

else:
    st.header('⚙️ Коэффициенты обученной модели')
    names = model.named_steps['preprocessor'].get_feature_names_out()
    coef = model.named_steps['ridge'].coef_.ravel()
    vesa = pd.DataFrame({'feature': names, 'coef': coef})
    vesa['abs_coef'] = vesa['coef'].abs()
    vesa = vesa.sort_values('abs_coef', ascending=False)
    n = st.slider('Количество признаков', 1, len(vesa), min(20, len(vesa)))
    top = vesa.head(n).sort_values('coef')

    fig, ax = plt.subplots(figsize=(9, max(4, n * 0.35)))
    ax.barh(top['feature'], top['coef'], color=np.where(top['coef'] >= 0, 'steelblue', 'salmon'))
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Коэффициент')
    show_plot(fig)
    st.dataframe(vesa[['feature', 'coef']])
    st.write('Коэффициенты соответствуют признакам после кодирования и стандартизации.')
