# app.py
"""
Streamlit BMI, Health, Nutrition & Mood Analytics Dashboard
----------------------------------------------------------
Features:
 - BMI calculator + category + health tips + gauge/progress
 - Nutrition tracker with mock nutrition API (local food database fallback)
 - Mood detection using simple keywords + TextBlob sentiment
 - Dashboard with historical BMI trends, calorie breakdowns, and mood distribution
 - Data persisted as CSV files in the app folder
 - Sidebar navigation for Home, BMI, Nutrition, Mood, Analytics

Author: Generated for user
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
from datetime import datetime, date, timedelta
from textblob import TextBlob
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------
# Configuration & Constants
# ---------------------------

st.set_page_config(page_title="Health & Mood Dashboard", layout="wide", page_icon="💖")

# File paths for persistence
DATA_DIR = "data_store"
BMI_FILE = os.path.join(DATA_DIR, "bmi_entries.csv")
MEALS_FILE = os.path.join(DATA_DIR, "meals.csv")
MOOD_FILE = os.path.join(DATA_DIR, "moods.csv")

# Recommended daily values (simple defaults; in real app could customize by age/sex/activity)
RECOMMENDED = {
    "calories": 2000,
    "protein_g": 50,
    "carbs_g": 275,
    "fat_g": 70
}

# Minimal mock nutrition database (per typical serving)
MOCK_FOOD_DB = {
    "egg": {"calories": 78, "protein_g": 6.0, "carbs_g": 0.6, "fat_g": 5.0, "sugar_g": 0.0},
    "toast": {"calories": 75, "protein_g": 3.0, "carbs_g": 13.0, "fat_g": 1.0, "sugar_g": 1.5},
    "orange juice": {"calories": 112, "protein_g": 1.7, "carbs_g": 26.0, "fat_g": 0.5, "sugar_g": 21.0},
    "apple": {"calories": 95, "protein_g": 0.5, "carbs_g": 25.0, "fat_g": 0.3, "sugar_g": 19.0},
    "banana": {"calories": 105, "protein_g": 1.3, "carbs_g": 27.0, "fat_g": 0.3, "sugar_g": 14.0},
    "chicken breast": {"calories": 165, "protein_g": 31.0, "carbs_g": 0.0, "fat_g": 3.6, "sugar_g": 0.0},
    "rice": {"calories": 206, "protein_g": 4.3, "carbs_g": 45.0, "fat_g": 0.4, "sugar_g": 0.1},
    "salad": {"calories": 33, "protein_g": 2.0, "carbs_g": 6.0, "fat_g": 0.5, "sugar_g": 2.5},
    "milk": {"calories": 122, "protein_g": 8.0, "carbs_g": 12.0, "fat_g": 5.0, "sugar_g": 12.0},
    "oatmeal": {"calories": 158, "protein_g": 6.0, "carbs_g": 27.0, "fat_g": 3.2, "sugar_g": 1.0},
    "yogurt": {"calories": 59, "protein_g": 10.0, "carbs_g": 3.6, "fat_g": 0.4, "sugar_g": 3.6},
    "cheese": {"calories": 113, "protein_g": 7.0, "carbs_g": 0.4, "fat_g": 9.3, "sugar_g": 0.1},
    "pizza slice": {"calories": 285, "protein_g": 12.0, "carbs_g": 36.0, "fat_g": 10.0, "sugar_g": 3.5},
    "coffee": {"calories": 2, "protein_g": 0.3, "carbs_g": 0.0, "fat_g": 0.0, "sugar_g": 0.0}
}

MOOD_KEYWORDS = {
    "happy": ["happy", "glad", "joy", "excited", "cheerful", "good"],
    "sad": ["sad", "depressed", "down", "unhappy", "blue"],
    "angry": ["angry", "mad", "furious", "irritated"],
    "stressed": ["stressed", "anxious", "anxiety", "worried", "tense"],
    "tired": ["tired", "exhausted", "sleepy", "fatigued"],
    "calm": ["calm", "relaxed", "peaceful"]
}

MOOD_TIPS = {
    "happy": "Nice! Keep doing what works for you. Share the joy — call a friend or celebrate!",
    "sad": "It's okay to feel sad. Try a comforting activity, talk to someone, or do a small self-care step.",
    "angry": "Take a few deep breaths, step away for a short walk, and try grounding techniques.",
    "stressed": "Short breaks, deep breathing, or a 10-minute walk can reduce stress. Consider journalling.",
    "tired": "Rest is important — try a short nap, hydrate, and avoid heavy screens before bed.",
    "calm": "Great — maintain this by gentle movement, stretching, or mindful breathing."
}

# ---------------------------
# Utility functions
# ---------------------------

def ensure_data_dir():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

def load_or_create_csv(path, columns):
    """Load CSV if exists, otherwise create an empty DataFrame with columns and save."""
    ensure_data_dir()
    if os.path.exists(path):
        try:
            df = pd.read_csv(path, parse_dates=["timestamp"] if "timestamp" in columns else None)
            return df
        except Exception:
            # fallback to empty df if corrupt
            df = pd.DataFrame(columns=columns)
            df.to_csv(path, index=False)
            return df
    else:
        df = pd.DataFrame(columns=columns)
        df.to_csv(path, index=False)
        return df

def save_df(df, path):
    ensure_data_dir()
    df.to_csv(path, index=False)

def calculate_bmi(weight_kg, height_cm):
    if height_cm <= 0:
        return None
    height_m = height_cm / 100.0
    bmi = weight_kg / (height_m ** 2)
    return round(bmi, 1)

def bmi_category_and_tips(bmi):
    if bmi is None:
        return "Unknown", "Provide height and weight to compute BMI."
    if bmi < 18.5:
        return "Underweight", "Consider nutrient-dense foods and a check with a healthcare provider."
    elif 18.5 <= bmi < 25:
        return "Normal weight", "Keep up balanced nutrition and regular activity to maintain weight."
    elif 25 <= bmi < 30:
        return "Overweight", "Focus on a balanced calorie deficit, increase activity and consult a provider if needed."
    else:
        return "Obese", "Consider medical advice, structured diet and lifestyle changes."

def parse_food_items(description):
    """
    Very simple parser: splits by commas and attempts to match keywords in the MOCK_FOOD_DB.
    Returns aggregated nutrition dict.
    """
    tokens = [t.strip().lower() for t in description.split(",") if t.strip()]
    agg = {"calories": 0, "protein_g": 0, "carbs_g": 0, "fat_g": 0, "sugar_g": 0}
    unmatched = []
    for token in tokens:
        matched = False
        # attempt to find multi-word keys (e.g., "orange juice") exactly or partial
        for key in MOCK_FOOD_DB.keys():
            if key in token:
                info = MOCK_FOOD_DB[key]
                # try to find number of servings in token (e.g., "2 eggs")
                servings = 1
                parts = token.split()
                for p in parts:
                    if p.isdigit():
                        servings = int(p)
                        break
                    # allow forms like '2x' or '2x eggs'
                    if p.endswith("x") and p[:-1].isdigit():
                        servings = int(p[:-1])
                        break
                # apply servings
                for k in agg:
                    agg[k] += info[k] * servings
                matched = True
                break
        if not matched:
            # fallback: if token contains a word in db
            found = False
            for key in MOCK_FOOD_DB.keys():
                if any(word == key or word in token.split() for word in token.split()):
                    info = MOCK_FOOD_DB[key]
                    for k in agg:
                        agg[k] += info[k]
                    found = True
                    break
            if not found:
                unmatched.append(token)
    # round values
    for k in agg:
        agg[k] = round(agg[k], 1)
    return agg, unmatched

def mock_fetch_nutrition(description):
    """
    Mock nutrition retrieval. If description is guessable by MOCK_FOOD_DB, returns aggregated nutrition.
    Otherwise provides a conservative estimate by length.
    """
    description = description.strip()
    if not description:
        return {"calories": 0, "protein_g": 0, "carbs_g": 0, "fat_g": 0, "sugar_g": 0}, []
    agg, unmatched = parse_food_items(description)
    # If agg is all zeros (no match), return simple heuristic:
    if sum(value for value in agg.values()) == 0:
        words = description.split()
        # heuristic: 100 calories per 3 words
        calories = min(1200, 100 * max(1, len(words) // 3))
        agg = {"calories": calories, "protein_g": round(calories * 0.06, 1),
               "carbs_g": round(calories * 0.5 / 4, 1), "fat_g": round(calories * 0.3 / 9, 1),
               "sugar_g": round(calories * 0.1 / 4, 1)}
    return agg, unmatched

def classify_mood(text):
    """Return mood label and an explanation and tip. Uses keywords and TextBlob polarity."""
    txt = text.lower()
    # 1) keyword matching
    for mood, kw_list in MOOD_KEYWORDS.items():
        for kw in kw_list:
            if kw in txt:
                tip = MOOD_TIPS.get(mood, "")
                return mood, f"Keyword matched: '{kw}'", tip
    # 2) sentiment fallback
    tb = TextBlob(text)
    polarity = tb.sentiment.polarity
    if polarity > 0.3:
        return "happy", f"Positive sentiment (polarity={polarity:.2f})", MOOD_TIPS["happy"]
    elif polarity < -0.2:
        return "sad", f"Negative sentiment (polarity={polarity:.2f})", MOOD_TIPS["sad"]
    else:
        return "calm", f"Neutral sentiment (polarity={polarity:.2f})", MOOD_TIPS["calm"]

# ---------------------------
# Data loading
# ---------------------------

def load_all_data():
    # columns: timestamp, date, age, gender, height_cm, weight_kg, bmi
    bmi_cols = ["timestamp", "date", "age", "gender", "height_cm", "weight_kg", "bmi"]
    meals_cols = ["timestamp", "date", "meal_time", "meal_type", "description", "calories", "protein_g", "carbs_g", "fat_g", "sugar_g"]
    moods_cols = ["timestamp", "date", "mood_text", "mood_label", "explanation", "tip"]
    bmi_df = load_or_create_csv(BMI_FILE, bmi_cols)
    meals_df = load_or_create_csv(MEALS_FILE, meals_cols)
    moods_df = load_or_create_csv(MOOD_FILE, moods_cols)
    # ensure timestamp parsed
    for df in [bmi_df, meals_df, moods_df]:
        if "timestamp" in df.columns:
            try:
                df["timestamp"] = pd.to_datetime(df["timestamp"])
            except Exception:
                pass
    return bmi_df, meals_df, moods_df

# ---------------------------
# UI Components for pages
# ---------------------------

def home_page():
    st.title("💖 Health, Nutrition & Mood Dashboard")
    st.markdown(
        """
        Welcome! This dashboard lets you:
        - Calculate BMI and track progress over time.
        - Log meals and view daily nutrition summaries.
        - Detect mood from short text and receive small wellness tips.
        - View analytics combining BMI, nutrition and mood.
        
        Use the sidebar to navigate between pages.
        """
    )
    st.info("Data is stored locally in CSV files in the `data_store` folder. You can delete them to reset data.")
    # quick snapshot
    bmi_df, meals_df, moods_df = load_all_data()
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("BMI entries", len(bmi_df))
    with c2:
        st.metric("Meals logged", len(meals_df))
    with c3:
        st.metric("Mood entries", len(moods_df))

def bmi_page():
    st.header("BMI & Health Calculator")
    st.write("Enter your details and save a BMI entry for tracking.")
    with st.form("bmi_form", clear_on_submit=False):
        col1, col2, col3 = st.columns([1, 1, 1])
        with col1:
            age = st.number_input("Age (years)", min_value=1, max_value=130, value=30)
            gender = st.selectbox("Gender", ["Prefer not to say", "Male", "Female", "Other"])
        with col2:
            height_cm = st.number_input("Height (cm)", min_value=50.0, max_value=250.0, value=170.0, step=0.5)
        with col3:
            weight_kg = st.number_input("Weight (kg)", min_value=20.0, max_value=400.0, value=70.0, step=0.1)
        submitted = st.form_submit_button("Calculate & Save BMI")
    if submitted:
        bmi = calculate_bmi(weight_kg, height_cm)
        category, tips = bmi_category_and_tips(bmi)
        st.success(f"Your BMI: {bmi} — {category}")
        st.write(tips)
        # gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=bmi,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "BMI"},
            delta={'reference': 22, 'increasing': {'color': "red"}},
            gauge={
                'axis': {'range': [10, 40]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [10, 18.4], 'color': "lightblue"},
                    {'range': [18.5, 24.9], 'color': "lightgreen"},
                    {'range': [25, 29.9], 'color': "orange"},
                    {'range': [30, 40], 'color': "red"},
                ],
                'threshold': {'line': {'color': "black", 'width': 4}, 'thickness': 0.75, 'value': bmi}
            }))

        st.plotly_chart(fig, use_container_width=True)
        # save to csv
        bmi_df, meals_df, moods_df = load_all_data()
        new = {
            "timestamp": pd.Timestamp.now(),
            "date": date.today().isoformat(),
            "age": age,
            "gender": gender,
            "height_cm": height_cm,
            "weight_kg": weight_kg,
            "bmi": bmi
        }
        bmi_df = pd.concat([bmi_df, pd.DataFrame([new])], ignore_index=True)
        save_df(bmi_df, BMI_FILE)
        st.info("BMI entry saved locally.")

    # show recent entries / trend
    bmi_df, meals_df, moods_df = load_all_data()
    if len(bmi_df) > 0:
        st.subheader("BMI History (last 30 entries)")
        df_show = bmi_df.copy()
        df_show["timestamp"] = pd.to_datetime(df_show["timestamp"])
        df_show = df_show.sort_values("timestamp").tail(30)
        fig2 = px.line(df_show, x="timestamp", y="bmi", markers=True, title="BMI over time")
        st.plotly_chart(fig2, use_container_width=True)
        st.dataframe(df_show[["timestamp", "age", "gender", "height_cm", "weight_kg", "bmi"]].reset_index(drop=True))
    else:
        st.info("No BMI entries yet. Add one above.")

def nutrition_page():
    st.header("Nutrition Tracker")
    st.write("Log your meals and get a daily nutrition summary.")
    with st.form("meal_form", clear_on_submit=True):
        meal_date = st.date_input("Date", value=date.today())
        meal_time = st.time_input("Time", value=datetime.now().time())
        meal_type = st.selectbox("Meal type", ["Breakfast", "Lunch", "Dinner", "Snack", "Other"])
        description = st.text_input("Meal description (e.g., '2 eggs, toast, orange juice')", placeholder="Describe what you ate")
        st.write("You can use common words like 'egg', 'rice', 'chicken' — the app has a small built-in database.")
        meal_submit = st.form_submit_button("Log Meal")
    if meal_submit:
        agg, unmatched = mock_fetch_nutrition(description)
        st.write("Estimated nutrition for this meal:")
        st.metric("Calories", f"{agg['calories']} kcal")
        cols = st.columns(4)
        cols[0].metric("Protein (g)", agg["protein_g"])
        cols[1].metric("Carbs (g)", agg["carbs_g"])
        cols[2].metric("Fat (g)", agg["fat_g"])
        cols[3].metric("Sugar (g)", agg["sugar_g"])
        if unmatched:
            st.warning(f"Could not match some parts of your description: {', '.join(unmatched)} — estimated values used.")
        # save meal
        meals_df = load_or_create_csv(MEALS_FILE, ["timestamp", "date", "meal_time", "meal_type", "description", "calories", "protein_g", "carbs_g", "fat_g", "sugar_g"])
        new = {
            "timestamp": pd.Timestamp.now(),
            "date": meal_date.isoformat(),
            "meal_time": meal_time.strftime("%H:%M:%S"),
            "meal_type": meal_type,
            "description": description,
            "calories": agg["calories"],
            "protein_g": agg["protein_g"],
            "carbs_g": agg["carbs_g"],
            "fat_g": agg["fat_g"],
            "sugar_g": agg["sugar_g"]
        }
        meals_df = pd.concat([meals_df, pd.DataFrame([new])], ignore_index=True)
        save_df(meals_df, MEALS_FILE)
        st.success("Meal logged.")

    # daily summary
    st.subheader("Daily Nutrition Summary")
    meals_df = load_or_create_csv(MEALS_FILE, ["timestamp", "date", "meal_time", "meal_type", "description", "calories", "protein_g", "carbs_g", "fat_g", "sugar_g"])
    if len(meals_df) == 0:
        st.info("No meals logged yet.")
        return
    # select date
    unique_dates = sorted(meals_df["date"].unique(), reverse=True)
    selected_date = st.selectbox("Select date to view summary", unique_dates, index=0 if unique_dates else 0)
    day_df = meals_df[meals_df["date"] == selected_date]
    if len(day_df) == 0:
        st.info("No meals for this date.")
        return
    totals = {
        "calories": day_df["calories"].astype(float).sum(),
        "protein_g": day_df["protein_g"].astype(float).sum(),
        "carbs_g": day_df["carbs_g"].astype(float).sum(),
        "fat_g": day_df["fat_g"].astype(float).sum()
    }
    st.metric("Total Calories", f"{totals['calories']:.1f} kcal",
              delta=f"{totals['calories']-RECOMMENDED['calories']:.0f} kcal vs recommended")
    c1, c2, c3 = st.columns(3)
    c1.metric("Protein (g)", f"{totals['protein_g']:.1f}", delta=f"{totals['protein_g']-RECOMMENDED['protein_g']:.1f}")
    c2.metric("Carbs (g)", f"{totals['carbs_g']:.1f}", delta=f"{totals['carbs_g']-RECOMMENDED['carbs_g']:.1f}")
    c3.metric("Fat (g)", f"{totals['fat_g']:.1f}", delta=f"{totals['fat_g']-RECOMMENDED['fat_g']:.1f}")

    # charts: meal-wise calories and macro pie
    st.subheader("Breakdown")
    fig_bar = px.bar(day_df, x="meal_type", y="calories", hover_data=["description", "meal_time"], title="Calories by meal")
    st.plotly_chart(fig_bar, use_container_width=True)
    macro_df = pd.DataFrame({
        "macro": ["Protein (g)", "Carbs (g)", "Fat (g)"],
        "grams": [totals["protein_g"], totals["carbs_g"], totals["fat_g"]]
    })
    fig_pie = px.pie(macro_df, names="macro", values="grams", title="Macro distribution (grams)")
    st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("**Meals logged that day:**")
    st.dataframe(day_df[["meal_time", "meal_type", "description", "calories", "protein_g", "carbs_g", "fat_g"]].reset_index(drop=True))

def mood_page():
    st.header("Mood Analyzer")
    st.write("Enter a short description of how you feel. The app will detect a mood label and provide small tips.")
    with st.form("mood_form", clear_on_submit=True):
        mood_date = st.date_input("Date", value=date.today())
        mood_text = st.text_area("How are you feeling? (short phrase or sentence)", placeholder="I feel tired and stressed...")
        mood_submit = st.form_submit_button("Analyze Mood")
    if mood_submit:
        if not mood_text.strip():
            st.error("Please enter some text describing your mood.")
        else:
            label, explanation, tip = classify_mood(mood_text)
            st.markdown(f"**Detected mood:** 🟣 **{label.capitalize()}**")
            st.write(explanation)
            st.info(tip)
            # save mood
            moods_df = load_or_create_csv(MOOD_FILE, ["timestamp", "date", "mood_text", "mood_label", "explanation", "tip"])
            new = {
                "timestamp": pd.Timestamp.now(),
                "date": mood_date.isoformat(),
                "mood_text": mood_text,
                "mood_label": label,
                "explanation": explanation,
                "tip": tip
            }
            moods_df = pd.concat([moods_df, pd.DataFrame([new])], ignore_index=True)
            save_df(moods_df, MOOD_FILE)
            st.success("Mood entry saved.")
    # quick mood history
    moods_df = load_or_create_csv(MOOD_FILE, ["timestamp", "date", "mood_text", "mood_label", "explanation", "tip"])
    if len(moods_df) > 0:
        st.subheader("Recent mood entries")
        show = moods_df.sort_values("timestamp", ascending=False).head(10)
        st.dataframe(show[["timestamp", "date", "mood_text", "mood_label", "explanation"]].reset_index(drop=True))

def analytics_page():
    st.header("Analytics Dashboard")
    st.write("Combine BMI, nutrition and mood data over a date range.")
    bmi_df, meals_df, moods_df = load_all_data()
    if len(bmi_df) == 0 and len(meals_df) == 0 and len(moods_df) == 0:
        st.info("No data yet. Log BMI, meals or mood entries to populate analytics.")
        return

    # date range control - derive available min/max from any dataset that has dates
    dates = []
    for df in [bmi_df, meals_df, moods_df]:
        if len(df) > 0 and "date" in df.columns:
            try:
                dates.extend(pd.to_datetime(df["date"]).dt.date.tolist())
            except Exception:
                pass
    if not dates:
        st.info("No date info available.")
        return
    mind = min(dates)
    maxd = max(dates)
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start date", value=mind, min_value=mind, max_value=maxd)
    with col2:
        end_date = st.date_input("End date", value=maxd, min_value=mind, max_value=maxd)
    if start_date > end_date:
        st.error("Start date cannot be after end date.")
        return

    # BMI trends
    st.subheader("BMI Trends")
    if len(bmi_df) > 0:
        try:
            bmi_df["date_parsed"] = pd.to_datetime(bmi_df["date"]).dt.date
            mask = (bmi_df["date_parsed"] >= start_date) & (bmi_df["date_parsed"] <= end_date)
            df_b = bmi_df[mask].sort_values("date_parsed")
            if len(df_b) > 0:
                fig = px.line(df_b, x="date_parsed", y="bmi", markers=True, title="BMI over selected range")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No BMI entries in the selected date range.")
        except Exception:
            st.warning("Unable to parse BMI date column for plotting.")
    else:
        st.info("No BMI entries yet.")

    # Calories over time
    st.subheader("Calories & Nutrition Over Time")
    if len(meals_df) > 0:
        try:
            meals_df["date_parsed"] = pd.to_datetime(meals_df["date"]).dt.date
            mask = (meals_df["date_parsed"] >= start_date) & (meals_df["date_parsed"] <= end_date)
            df_m = meals_df[mask]
            if len(df_m) > 0:
                # aggregated by date
                agg = df_m.groupby("date_parsed").agg({
                    "calories": "sum",
                    "protein_g": "sum",
                    "carbs_g": "sum",
                    "fat_g": "sum"
                }).reset_index()
                fig_cal = px.bar(agg, x="date_parsed", y="calories", title="Daily Calories")
                st.plotly_chart(fig_cal, use_container_width=True)
                # stacked area for macros
                agg_melt = agg.melt(id_vars="date_parsed", value_vars=["protein_g", "carbs_g", "fat_g"], var_name="macro", value_name="grams")
                fig_area = px.area(agg_melt, x="date_parsed", y="grams", color="macro", title="Macros over time (grams)")
                st.plotly_chart(fig_area, use_container_width=True)
            else:
                st.info("No meal entries in the selected date range.")
        except Exception as e:
            st.warning("Error preparing nutrition charts: " + str(e))
    else:
        st.info("No meal entries yet.")

    # Mood distribution
    st.subheader("Mood Distribution")
    if len(moods_df) > 0:
        try:
            moods_df["date_parsed"] = pd.to_datetime(moods_df["date"]).dt.date
            mask = (moods_df["date_parsed"] >= start_date) & (moods_df["date_parsed"] <= end_date)
            df_md = moods_df[mask]
            if len(df_md) > 0:
                dist = df_md["mood_label"].value_counts().reset_index()
                dist.columns = ["mood", "count"]
                fig_p = px.pie(dist, names="mood", values="count", title="Mood distribution")
                st.plotly_chart(fig_p, use_container_width=True)
                st.dataframe(df_md[["timestamp", "date", "mood_text", "mood_label"]].reset_index(drop=True))
            else:
                st.info("No mood entries in the selected date range.")
        except Exception as e:
            st.warning("Error preparing mood charts: " + str(e))
    else:
        st.info("No mood entries yet.")

    # Quick correlations (simple)
    st.subheader("Quick Observations")
    obs = []
    # Example: average calories on days with 'stressed' vs not
    try:
        if len(meals_df) > 0 and len(moods_df) > 0:
            meals_df["date_parsed"] = pd.to_datetime(meals_df["date"]).dt.date
            moods_df["date_parsed"] = pd.to_datetime(moods_df["date"]).dt.date
            merged = pd.merge(meals_df.groupby("date_parsed").agg({"calories": "sum"}).reset_index(), moods_df[["date_parsed", "mood_label"]], on="date_parsed", how="left")
            # drop NaN mood rows
            merged = merged.dropna(subset=["mood_label"])
            if len(merged) > 0:
                avg_by_mood = merged.groupby("mood_label")["calories"].mean().round(1).sort_values(ascending=False)
                obs.append("Average calories by mood (sample):")
                obs.extend([f"- {m}: {v} kcal" for m, v in avg_by_mood.items()])
    except Exception:
        pass
    if obs:
        for o in obs:
            st.write(o)
    else:
        st.write("Not enough combined data for observations yet. Log meals and moods on the same dates to see simple correlations.")

# ---------------------------
# Main app routing
# ---------------------------

def main():
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Home", "BMI Calculator", "Nutrition Tracker", "Mood Analyzer", "Analytics Dashboard", "Reset / Export"])

    if page == "Home":
        home_page()
    elif page == "BMI Calculator":
        bmi_page()
    elif page == "Nutrition Tracker":
        nutrition_page()
    elif page == "Mood Analyzer":
        mood_page()
    elif page == "Analytics Dashboard":
        analytics_page()
    elif page == "Reset / Export":
        st.header("Reset or Export Data")
        st.write("You can export stored CSV files or delete them (reset).")
        st.write("Stored files:", os.path.abspath(DATA_DIR))
        files = {
            "BMI entries": BMI_FILE,
            "Meals": MEALS_FILE,
            "Moods": MOOD_FILE
        }
        for name, path in files.items():
            if os.path.exists(path):
                st.write(f"- {name}: {path} (rows: {len(pd.read_csv(path))})")
                with open(path, "rb") as f:
                    st.download_button(label=f"Download {name} CSV", data=f, file_name=os.path.basename(path))
            else:
                st.write(f"- {name}: Not present")
        if st.button("Delete all data (Reset)"):
            # delete files
            for path in files.values():
                try:
                    if os.path.exists(path):
                        os.remove(path)
                except Exception:
                    pass
            st.success("Data deleted. Reload app to recreate empty files.")

if __name__ == "__main__":
    main()
