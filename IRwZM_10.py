
import os
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ============================================
# Konfiguracja
# ============================================

st.set_page_config(
    page_title="Monitor zdrowia + ML",
    layout="centered"
)

st.title("Monitor zdrowia + analiza ML")

CSV_PATH = "health_measurements.csv"


if not os.path.exists(CSV_PATH):

    df_init = pd.DataFrame(columns=[

        "timestamp",
        "user_id",
        "age",
        "bmi",
        "glucose",
        "systolic_bp",
        "diastolic_bp"

    ])

    df_init.to_csv(CSV_PATH, index=False)

df = pd.read_csv(CSV_PATH)


with st.form("health_form"):

    st.subheader("Nowy pomiar")

    user_id = st.selectbox(
        "Użytkownik",
        ["user_1", "user_2", "user_3"]
    )

    age = st.number_input(
        "Wiek",
        18,
        100,
        40
    )

    bmi = st.number_input(
        "BMI",
        10.0,
        60.0,
        24.0
    )

    glucose = st.number_input(
        "Glukoza",
        50,
        300,
        100
    )

    systolic_bp = st.number_input(
        "SBP",
        70,
        260,
        120
    )

    diastolic_bp = st.number_input(
        "DBP",
        40,
        150,
        80
    )

    submitted = st.form_submit_button(
        "Zapisz pomiar"
    )

if submitted:

    row = {

        "timestamp": datetime.now(),

        "user_id": user_id,

        "age": age,

        "bmi": bmi,

        "glucose": glucose,

        "systolic_bp": systolic_bp,

        "diastolic_bp": diastolic_bp
    }

    df = pd.concat(
        [df, pd.DataFrame([row])],
        ignore_index=True
    )

    df.to_csv(CSV_PATH, index=False)

    st.success("Pomiar zapisany")

st.subheader("Historia pomiarów")

selected_user = st.selectbox(
    "Wybierz użytkownika",
    df["user_id"].dropna().unique()
)

df["timestamp"] = pd.to_datetime(df["timestamp"])

min_date = df["timestamp"].min().date()
max_date = df["timestamp"].max().date()

date_range = st.date_input(
    "Zakres dat",
    [min_date, max_date]
)

df_filtered = df[
    (df["user_id"] == selected_user)
]

if len(date_range) == 2:

    start_date, end_date = date_range

    df_filtered = df_filtered[

        (
            df_filtered["timestamp"].dt.date
            >= start_date
        )

        &

        (
            df_filtered["timestamp"].dt.date
            <= end_date
        )
    ]

st.write(df_filtered)

st.subheader("Statystyki")

if len(df_filtered) > 0:

    st.write(

        df_filtered[[
            "age",
            "bmi",
            "glucose",
            "systolic_bp",
            "diastolic_bp"
        ]].describe()

    )

st.subheader("Trend ciśnienia")

if len(df_filtered) > 0:

    fig, ax = plt.subplots()

    ax.plot(

        df_filtered["timestamp"],
        df_filtered["systolic_bp"],
        label="SBP"
    )

    ax.plot(

        df_filtered["timestamp"],
        df_filtered["diastolic_bp"],
        label="DBP"
    )

    ax.legend()

    plt.xticks(rotation=45)

    st.pyplot(fig)

st.subheader("Model ML")

if len(df_filtered) >= 20:

    df_ml = df_filtered.copy()

    df_ml["risk"] = (

        (
            df_ml["systolic_bp"] >= 140
        )

        |

        (
            df_ml["diastolic_bp"] >= 90
        )

    ).astype(int)

    X = df_ml[[

        "age",
        "bmi",
        "glucose",
        "systolic_bp",
        "diastolic_bp"

    ]]

    y = df_ml["risk"]

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,
        test_size=0.25,
        random_state=42

    )

    clf = Pipeline(steps=[

        (
            "imp",
            SimpleImputer(strategy="median")
        ),

        (
            "sc",
            StandardScaler()
        ),

        (
            "model",
            LogisticRegression(max_iter=2000)
        )
    ])

    clf.fit(X_train, y_train)

    pred = clf.predict(X_test)

    acc = accuracy_score(y_test, pred)

    st.write("Accuracy:", round(acc, 3))

    X_one = pd.DataFrame([{

        "age": age,

        "bmi": bmi,

        "glucose": glucose,

        "systolic_bp": systolic_bp,

        "diastolic_bp": diastolic_bp

    }])

    proba = clf.predict_proba(X_one)[0,1]

    pred_one = int(proba >= 0.5)

    st.subheader("Predykcja")

    st.write(
        "Prawdopodobieństwo ryzyka:",
        round(proba, 3)
    )

    if pred_one == 1:

        st.warning(
            "Podwyższone ryzyko zdrowotne"
        )

    else:

        st.success(
            "Parametry w normie"
        )

else:

    st.info(
        "Za mało danych do treningu modelu (minimum 20 rekordów)"
    )