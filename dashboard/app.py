import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import preprocessor
import helper

# Page config for Premium Aesthetic
st.set_page_config(page_title="Olympic Medal Analysis", page_icon="🥇", layout="wide")

# Custom CSS for Premium Design
st.markdown("""
<style>
    .main {
        background-color: #F9FAFB;
        color: #111827;
        font-family: 'Inter', sans-serif;
    }
    .kpi-card {
        background: linear-gradient(135deg, #FFFFFF, #F3F4F6);
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        text-align: center;
        border: 1px solid #E5E7EB;
        transition: transform 0.2s;
    }
    .kpi-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 15px rgba(0, 0, 0, 0.1);
    }
    .kpi-value {
        font-size: 2.5rem;
        font-weight: 700;
        background: -webkit-linear-gradient(#2563EB, #1D4ED8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .kpi-label {
        font-size: 1rem;
        font-weight: 500;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    h1, h2, h3 {
        color: #1F2937;
    }
</style>
""", unsafe_allow_html=True)

# Load data
@st.cache_data
def load_data():
    return preprocessor.load_and_preprocess_data()

df, medals_df = load_data()

if df.empty or medals_df.empty:
    st.error("Data not found! Please ensure 'athlete_events.csv' and 'noc_regions.csv' are in the 'data' folder.")
    st.stop()

# Sidebar
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/5/5c/Olympic_rings_without_rims.svg", width=150)
st.sidebar.title("Olympic Analysis Navigation")

page = st.sidebar.radio(
    "Select Page", 
    ["Home", "Medal Trends", "Sports Analysis", "Country Comparison", "Prediction"]
)

# Filters (only show if not on Home/Prediction page to avoid clutter, or selectively)
if page in ["Medal Trends", "Sports Analysis", "Country Comparison"]:
    st.sidebar.markdown("### Filters")
    years = ['All'] + sorted(medals_df['Year'].unique().tolist(), reverse=True)
    countries = ['All'] + sorted(medals_df['region'].dropna().unique().tolist())
    sports = ['All'] + sorted(medals_df['Sport'].unique().tolist())
    medals = ['All', 'Gold', 'Silver', 'Bronze']

    selected_year = st.sidebar.selectbox("Select Year", years)
    selected_country = st.sidebar.selectbox("Select Country", countries)
    selected_sport = st.sidebar.selectbox("Select Sport", sports)
    selected_medal = st.sidebar.selectbox("Select Medal Type", medals)

    filtered_df = helper.get_filtered_data(medals_df, selected_year, selected_country, selected_sport, selected_medal)
else:
    filtered_df = medals_df

if page == "Home":
    st.title("🥇 Olympic Medal Analysis Dashboard")
    st.markdown("Welcome to the **Olympic Medal Analysis Dashboard**. This premium application explores historical Olympic datasets from 1896 to 2016, identifying top-performing nations, emerging sports dominances, and historical trends.")
    
    total_medals, gold_medals, countries_participated, sports_included = helper.get_kpis(medals_df)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="kpi-card"><div class="kpi-value">{total_medals:,}</div><div class="kpi-label">Total Medals</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="kpi-card"><div class="kpi-value">{gold_medals:,}</div><div class="kpi-label">Gold Medals</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="kpi-card"><div class="kpi-value">{countries_participated}</div><div class="kpi-label">Countries</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="kpi-card"><div class="kpi-value">{sports_included}</div><div class="kpi-label">Sports</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Global Medal Leaderboard")
    medal_tally = helper.get_medal_tally(medals_df).head(20)
    st.dataframe(medal_tally, use_container_width=True)

elif page == "Medal Trends":
    st.title("📈 Medal Trends")
    st.markdown("Analyze how the distribution of medals has evolved over time.")
    
    trend_data = helper.get_medal_trend(filtered_df)
    fig = px.line(trend_data, x="Year", y="Medals", markers=True, 
                  title="Total Medals Awarded Over Time",
                  template="plotly_white",
                  line_shape="spline",
                  color_discrete_sequence=["#3B82F6"])
    fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
    
elif page == "Sports Analysis":
    st.title("🏊‍♂️ Sports Analysis")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Top Sports by Medal Count")
        top_sports = helper.get_top_sports(filtered_df)
        fig1 = px.bar(top_sports, x='count', y='Sport', orientation='h',
                      title="Most Medaled Sports", template="plotly_white",
                      color='count', color_continuous_scale="blues")
        fig1.update_layout(yaxis={'categoryorder':'total ascending'}, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig1, use_container_width=True)
        
    with col2:
        st.subheader("Sport Dominance Heatmap")
        heatmap_df = helper.get_sport_dominance(medals_df) # Using global for better heatmap
        fig2 = px.imshow(heatmap_df, text_auto=True, aspect="auto",
                         title="Country vs Sport Dominance",
                         template="plotly_white", color_continuous_scale="Viridis")
        fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, use_container_width=True)

elif page == "Country Comparison":
    st.title("⚔️ Country Comparison")
    
    countries_list = sorted(medals_df['region'].dropna().unique().tolist())
    col1, col2 = st.columns(2)
    with col1:
        country1 = st.selectbox("Select Country 1", countries_list, index=countries_list.index("USA") if "USA" in countries_list else 0)
    with col2:
        country2 = st.selectbox("Select Country 2", countries_list, index=countries_list.index("China") if "China" in countries_list else 1)
        
    comparison_df = helper.get_country_comparison(medals_df, country1, country2)
    
    fig = px.line(comparison_df, x="Year", y="Medals", color="region", markers=True,
                  title=f"Medal Trend Comparison: {country1} vs {country2}",
                  template="plotly_white", line_shape="spline",
                  color_discrete_sequence=["#EF4444", "#3B82F6"])
    fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)

elif page == "Prediction":
    st.title("🔮 Future Medal Prediction")
    st.markdown("Predict the total medals a country might win based on historical features. *(Model must be trained via the Jupyter Notebook first)*")
    
    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'rf_model.pkl')
    
    try:
        model = joblib.load(model_path)
        st.success("Machine Learning Model Loaded Successfully!")
        
        st.markdown("### Enter Prediction Features")
        col1, col2, col3 = st.columns(3)
        with col1:
            athletes_count = st.number_input("Athletes Count", min_value=1, max_value=1000, value=100)
        with col2:
            sports_participated = st.number_input("Sports Participated", min_value=1, max_value=50, value=20)
        with col3:
            previous_medals = st.number_input("Previous Medals Won", min_value=0, max_value=300, value=50)
            
        if st.button("Predict Medals", type="primary"):
            input_features = pd.DataFrame({
                'Athletes_Count': [athletes_count],
                'Sports_Participated': [sports_participated],
                'Previous_Medals': [previous_medals]
            })
            prediction = model.predict(input_features)[0]
            st.markdown(f"### Predicted Total Medals: **{int(round(prediction))}** 🥇")
            
    except FileNotFoundError:
        st.warning("Model not found! Please run the Jupyter notebook `olympics_analysis.ipynb` first to train and save the Machine Learning model.")
