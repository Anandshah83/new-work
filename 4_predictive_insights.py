import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
import warnings
import os

warnings.filterwarnings('ignore')


class InsightGenerator:
    def __init__(self, df):
        self.df = df
        self.df['date'] = pd.to_datetime(self.df['date'])
        
    def identify_recurring_issues(self, top_n=10):
        negative_feedback = self.df[self.df['label'] == -1]['processed_feedback']
        
        all_words = []
        for feedback in negative_feedback:
            words = feedback.split()
            all_words.extend(words)
        
        from collections import Counter
        word_counts = Counter(all_words)
        
        common_issues = {word: count for word, count in word_counts.most_common(top_n) 
                        if count > 2}
        
        return common_issues
    
    def calculate_satisfaction_trend(self):
        daily_satisfaction = self.df.groupby(self.df['date'].dt.date).agg({
            'rating': 'mean',
            'label': 'mean'
        }).reset_index()
        
        daily_satisfaction.columns = ['date', 'avg_rating', 'sentiment_score']
        daily_satisfaction['date'] = pd.to_datetime(daily_satisfaction['date'])
        
        return daily_satisfaction
    
    def predict_next_month_satisfaction(self):
        trend = self.calculate_satisfaction_trend()
        
        X = np.arange(len(trend)).reshape(-1, 1)
        y = trend['avg_rating'].values
        
        model = LinearRegression()
        model.fit(X, y)
        
        future_X = np.arange(len(trend), len(trend) + 30).reshape(-1, 1)
        predictions = model.predict(future_X)
        
        last_date = trend['date'].max()
        future_dates = [last_date + timedelta(days=i) for i in range(1, 31)]
        
        predictions_df = pd.DataFrame({
            'date': future_dates,
            'predicted_rating': predictions,
            'confidence': [0.85] * 30
        })
        
        return predictions_df, model
    
    def generate_insights_report(self):
        report = {
            'generated_at': datetime.now().isoformat(),
            'total_feedback': len(self.df),
            'sentiment_distribution': {
                'positive': int(len(self.df[self.df['label'] == 1])),
                'negative': int(len(self.df[self.df['label'] == -1])),
                'neutral': int(len(self.df[self.df['label'] == 0]))
            },
            'average_rating': float(self.df['rating'].mean()),
            'rating_std': float(self.df['rating'].std()),
            'recurring_issues': self.identify_recurring_issues(top_n=10),
            'satisfaction_trend': self.calculate_satisfaction_trend().to_dict('records'),
        }
        
        predictions, model = self.predict_next_month_satisfaction()
        report['next_month_predictions'] = predictions.to_dict('records')
        report['predicted_avg_rating_next_month'] = float(predictions['predicted_rating'].mean())
        
        return report
    
    def create_visualizations(self, output_dir='./visualizations'):
        os.makedirs(output_dir, exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        sentiment_counts = self.df['label'].value_counts()
        axes[0, 0].pie(sentiment_counts.values, labels=['Positive', 'Negative', 'Neutral'],
                       autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c', '#95a5a6'])
        axes[0, 0].set_title('Sentiment Distribution')
        
        axes[0, 1].hist(self.df['rating'], bins=5, color='#3498db', edgecolor='black')
        axes[0, 1].set_title('Rating Distribution')
        axes[0, 1].set_xlabel('Rating')
        axes[0, 1].set_ylabel('Frequency')
        
        trend = self.calculate_satisfaction_trend()
        axes[1, 0].plot(trend['date'], trend['avg_rating'], marker='o', color='#9b59b6')
        axes[1, 0].set_title('Satisfaction Trend Over Time')
        axes[1, 0].set_xlabel('Date')
        axes[1, 0].set_ylabel('Average Rating')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        predictions, _ = self.predict_next_month_satisfaction()
        axes[1, 1].plot(predictions['date'], predictions['predicted_rating'], 
                       marker='s', color='#e67e22', label='Predicted')
        axes[1, 1].set_title('Predicted Satisfaction (Next 30 Days)')
        axes[1, 1].set_xlabel('Date')
        axes[1, 1].set_ylabel('Predicted Rating')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/insights_dashboard.png', dpi=300, bbox_inches='tight')
        print(f"Visualizations saved to {output_dir}/insights_dashboard.png")
        
        return fig


if __name__ == "__main__":
    df = pd.read_csv('./data/cleaned_feedback.csv')
    
    generator = InsightGenerator(df)
    report = generator.generate_insights_report()
    
    os.makedirs('./reports', exist_ok=True)
    with open('./reports/AI_insights_report.json', 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print("Insights Report Generated:")
    print(json.dumps(report, indent=2, default=str))
    
    generator.create_visualizations()
