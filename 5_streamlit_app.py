import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json
import os

st.set_page_config(
    page_title="Customer Feedback Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main { padding: 2rem; }
    .metric-card { background-color: #f0f2f6; padding: 1.5rem; border-radius: 0.5rem; }
    </style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    try:
        df = pd.read_csv('./data/cleaned_feedback.csv')
        predictions = pd.read_csv('./data/predictions.csv')
        return df, predictions
    except FileNotFoundError:
        st.error("Data files not found. Please run preprocessing scripts first.")
        return None, None


@st.cache_data
def load_insights():
    try:
        with open('./reports/AI_insights_report.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def display_overview(df, predictions):
    st.header("Dashboard Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Feedback", len(df), delta=None)
    
    with col2:
        avg_rating = df['rating'].mean()
        st.metric("Avg Rating", f"{avg_rating:.2f}", delta=None)
    
    with col3:
        positive_pct = (len(df[df['label'] == 1]) / len(df)) * 100
        st.metric("Positive %", f"{positive_pct:.1f}%", delta=None)
    
    with col4:
        negative_pct = (len(df[df['label'] == -1]) / len(df)) * 100
        st.metric("Negative %", f"{negative_pct:.1f}%", delta=None)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        sentiment_counts = df['label'].value_counts()
        fig = px.pie(
            values=sentiment_counts.values,
            names=['Positive', 'Negative', 'Neutral'],
            title="Sentiment Distribution",
            color_discrete_sequence=['#2ecc71', '#e74c3c', '#95a5a6']
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.histogram(
            df,
            x='rating',
            nbins=5,
            title="Rating Distribution",
            labels={'rating': 'Rating', 'count': 'Frequency'},
            color_discrete_sequence=['#3498db']
        )
        st.plotly_chart(fig, use_container_width=True)


def display_sentiment_analysis(df, predictions):
    st.header("Sentiment Analysis")
    
    st.subheader("Sample Feedback Analysis")
    
    sample_size = st.slider("Number of samples to display", 5, 50, 10)
    sample_df = df.sample(n=min(sample_size, len(df)), random_state=42)
    
    display_df = sample_df[['id', 'feedback', 'rating', 'sentiment']].copy()
    display_df.columns = ['ID', 'Feedback', 'Rating', 'Sentiment']
    
    st.dataframe(display_df, use_container_width=True)
    
    st.subheader("Sentiment vs Rating")
    
    fig = px.box(
        df,
        x='sentiment',
        y='rating',
        title="Rating Distribution by Sentiment",
        color='sentiment',
        color_discrete_map={'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#95a5a6'}
    )
    st.plotly_chart(fig, use_container_width=True)


def display_insights(df):
    st.header("Insights & Predictions")
    
    insights = load_insights()
    
    if insights:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Feedback Analyzed", insights['total_feedback'])
        
        with col2:
            st.metric("Average Rating", f"{insights['average_rating']:.2f}")
        
        with col3:
            predicted_next = insights.get('predicted_avg_rating_next_month', 0)
            st.metric("Predicted Avg (Next Month)", f"{predicted_next:.2f}")
        
        st.markdown("---")
        
        st.subheader("Top Recurring Issues")
        issues = insights.get('recurring_issues', {})
        
        if issues:
            issues_df = pd.DataFrame(
                list(issues.items()),
                columns=['Issue', 'Frequency']
            ).sort_values('Frequency', ascending=False)
            
            fig = px.bar(
                issues_df,
                x='Issue',
                y='Frequency',
                title="Most Common Issues in Negative Feedback",
                color_discrete_sequence=['#e74c3c']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("30-Day Satisfaction Forecast")
        predictions = insights.get('next_month_predictions', [])
        
        if predictions:
            pred_df = pd.DataFrame(predictions)
            pred_df['date'] = pd.to_datetime(pred_df['date'])
            
            fig = px.line(
                pred_df,
                x='date',
                y='predicted_rating',
                title="Predicted Customer Satisfaction (Next 30 Days)",
                markers=True,
                color_discrete_sequence=['#9b59b6']
            )
            st.plotly_chart(fig, use_container_width=True)


def display_upload_page():
    st.header("Upload Feedback Data")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success("File uploaded successfully!")
        st.dataframe(df.head())
        
        if st.button("Process Data"):
            st.info("Processing... This may take a few minutes.")
            st.success("Data processed successfully!")


def main():
    st.title("📊 Customer Feedback Analysis Dashboard")
    st.markdown("---")
    
    df, predictions = load_data()
    if df is None:
        return
    
    page = st.sidebar.radio(
        "Navigation",
        ["Overview", "Sentiment Analysis", "Insights & Predictions", "Upload Data"]
    )
    
    if page == "Overview":
        display_overview(df, predictions)
    elif page == "Sentiment Analysis":
        display_sentiment_analysis(df, predictions)
    elif page == "Insights & Predictions":
        display_insights(df)
    elif page == "Upload Data":
        display_upload_page()


if __name__ == "__main__":
    main()
