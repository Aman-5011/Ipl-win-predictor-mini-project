import streamlit as st
import pandas as pd
import pickle

pipe = pickle.load(open('pipe.pkl', 'rb'))

df = pd.read_csv("matches.csv")

teams = sorted(df['team1'].unique())
cities = sorted(df['city'].dropna().unique())
seasons = sorted(df['season'].unique())

st.title("🏏 IPL Match Winner Predictor")

season = st.selectbox("Season", seasons)

city = st.selectbox("City", cities)

team1 = st.selectbox("Team 1", teams)

remaining_teams = [t for t in teams if t != team1]
team2 = st.selectbox("Team 2", remaining_teams)

toss_winner = st.selectbox("Toss Winner", [team1, team2])

toss_decision = st.selectbox("Toss Decision", ["bat", "field"])

filtered_venues = sorted(df[df['city'] == city]['venue'].unique())
venue = st.selectbox("Venue", filtered_venues)

dl_applied = st.selectbox("DL Applied?", [0, 1])


if st.button("Predict Winner"):

    test_input = pd.DataFrame([{
        'season': season,
        'city': city,
        'team1': team1,
        'team2': team2,
        'toss_winner': toss_winner,
        'toss_decision': toss_decision,
        'dl_applied': dl_applied,
        'venue': venue
    }])

    prediction = pipe.predict(test_input)[0]
    probability = pipe.predict_proba(test_input)[0]

    if prediction == 1:
        winner = team1
        win_prob = probability[1]
    else:
        winner = team2
        win_prob = probability[0]

    st.success(f"🏆 Predicted Winner: {winner}")
    st.info(f"📊 Winning Probability: {round(win_prob*100, 2)}%")

    # 🔍 Search match in dataset
    actual_match = df[
        (df['season'] == season) &
        (df['city'] == city) &
        (df['team1'] == team1) &
        (df['team2'] == team2) &
        (df['venue'] == venue) &
        (df['toss_winner'] == toss_winner) &
        (df['toss_decision'] == toss_decision)
    ]

    if not actual_match.empty:
        actual_winner = actual_match['winner'].values[0]
        st.write("📌 Actual Winner:", actual_winner)

        if actual_winner == winner:
            st.success("✅ Model Prediction was Correct!")
        else:
            st.error("❌ Model Prediction was Incorrect!")
    else:
        st.warning("⚠ This exact match not found in dataset.")