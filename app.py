import streamlit as st
import pandas as pd
import requests
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

st.title("🌤️ Прогноз опадів (Open-Meteo & ML)")
st.write("Міні-сервіс для прогнозування погоди за допомогою машинного навчання. Варіант А.")

# --- БЛОК 1: ЗАВАНТАЖЕННЯ ДАНИХ ---
st.header("1. Завантаження даних")
st.write("Отримуємо дані з відкритого джерела Open-Meteo через HTTP-запит.")

col1, col2 = st.columns(2)
with col1:
    lat = st.number_input("Широта (напр. Київ)", value=50.45)
with col2:
    lon = st.number_input("Довгота (напр. Київ)", value=30.52)

start_date = st.date_input("Дата початку", value=datetime.today() - timedelta(days=100))
end_date = st.date_input("Дата кінця", value=datetime.today() - timedelta(days=5))

if st.button("Отримати дані з Open-Meteo"):
    # Формуємо лінк для запиту
    url = f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={start_date}&end_date={end_date}&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,rain_sum,windspeed_10m_max&timezone=auto"

    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        daily_data = data.get("daily", {})

        # Перетворюємо в таблицю pandas
        df = pd.DataFrame({
            "date": daily_data.get("time"),
            "temp_max": daily_data.get("temperature_2m_max"),
            "temp_min": daily_data.get("temperature_2m_min"),
            "precipitation_sum": daily_data.get("precipitation_sum"),
            "rain_sum": daily_data.get("rain_sum"),
            "wind_speed": daily_data.get("windspeed_10m_max")
        })

        # Чистимо від пустих рядків і зберігаємо
        df = df.dropna()
        df.to_csv("weather_daily.csv", index=False)

        st.success("Дані успішно завантажено та збережено у weather_daily.csv!")

        # Малюємо графік для краси
        st.write("📈 **Графік максимальних температур:**")
        st.line_chart(df.set_index("date")["temp_max"])

    else:
        st.error("Помилка підключення до API.")

# --- БЛОК 2: НАВЧАННЯ ТА МЕТРИКИ ---
st.header("2. Навчання моделі")

if st.button("Навчити модель"):
    try:
        df = pd.read_csv("weather_daily.csv")

        # Формуємо цільову змінну: якщо опадів > 0, то це клас 1
        df['target'] = (df['precipitation_sum'] > 0).astype(int)

        # X - ознаки, y - цільова змінна
        X = df[['temp_max', 'temp_min', 'wind_speed']]
        y = df['target']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Використовуємо випадковий ліс
        model = RandomForestClassifier(random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        st.success("Модель успішно навчено!")
        st.metric(label="Точність моделі (Accuracy)", value=f"{acc:.2f}")

        with st.expander("Детальні метрики класифікації"):
            st.text(classification_report(y_test, y_pred))

    except FileNotFoundError:
        st.warning("Файл з даними не знайдено. Спочатку завантажте дані!")

# --- БЛОК 3: ПРОГНОЗ ОПАДІВ ---
st.header("3. Зробити прогноз")
st.write("Введіть показники погоди для наступного дня:")

col3, col4, col5 = st.columns(3)
with col3:
    new_temp_max = st.number_input("Макс. температура (°C)", value=15.0)
with col4:
    new_temp_min = st.number_input("Мін. температура (°C)", value=5.0)
with col5:
    new_wind = st.number_input("Швидкість вітру (км/год)", value=10.0)

if st.button("Зробити прогноз"):
    try:
        df = pd.read_csv("weather_daily.csv")
        df['target'] = (df['precipitation_sum'] > 0).astype(int)
        X = df[['temp_max', 'temp_min', 'wind_speed']]
        y = df['target']

        # Навчаємо на всьому датасеті для кращого прогнозу
        model = RandomForestClassifier(random_state=42)
        model.fit(X, y)

        input_data = pd.DataFrame([[new_temp_max, new_temp_min, new_wind]],
                                  columns=['temp_max', 'temp_min', 'wind_speed'])
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        if prediction == 1:
            st.error(f"Очікуються опади 🌧️ (Ймовірність: {probability:.0%})")
        else:
            st.success(f"Опадів не очікується ☀️ (Ймовірність: {probability:.0%})")

    except FileNotFoundError:
        st.warning("Спочатку завантажте дані (Крок 1)!")