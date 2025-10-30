import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import json
from datetime import datetime, timedelta
import os

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)


class DataPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def generate_feedback_data(self, num_records=1200):
        positive_samples = [
            "Great product! Highly recommend it.",
            "Excellent customer service and fast delivery.",
            "Amazing quality, exceeded my expectations.",
            "Love this! Will definitely buy again.",
            "Perfect! Exactly what I needed.",
            "Outstanding experience from start to finish.",
            "Best purchase ever made!",
            "Fantastic quality and great price.",
            "Impressed with the attention to detail.",
            "Wonderful product, very satisfied!"
        ]
        
        negative_samples = [
            "Terrible quality, very disappointed.",
            "Poor customer service, never again.",
            "Product broke after one week.",
            "Waste of money, not worth it.",
            "Horrible experience, very frustrated.",
            "Defective product, no support.",
            "Worst purchase ever.",
            "Completely useless, total scam.",
            "Extremely disappointed with quality.",
            "Unacceptable service and product."
        ]
        
        neutral_samples = [
            "It's okay, nothing special.",
            "Average product, does what it says.",
            "Decent quality for the price.",
            "Not bad, but could be better.",
            "Standard product, standard service.",
            "It works as described.",
            "Acceptable, nothing remarkable.",
            "Fine, no complaints.",
            "Meets expectations.",
            "Reasonable product."
        ]
        
        feedback_records = []
        base_date = datetime.now() - timedelta(days=365)
        
        for i in range(num_records):
            sentiment_type = np.random.choice(['positive', 'negative', 'neutral'], p=[0.4, 0.35, 0.25])
            
            if sentiment_type == 'positive':
                feedback_text = np.random.choice(positive_samples)
                sentiment_label = 1
            elif sentiment_type == 'negative':
                feedback_text = np.random.choice(negative_samples)
                sentiment_label = -1
            else:
                feedback_text = np.random.choice(neutral_samples)
                sentiment_label = 0
            
            if np.random.random() > 0.7:
                feedback_text += " " + np.random.choice(["!!!", "...", "???", "😊", "@#$%"])
            
            feedback_records.append({
                'id': i + 1,
                'feedback': feedback_text,
                'sentiment': sentiment_type,
                'label': sentiment_label,
                'date': base_date + timedelta(days=np.random.randint(0, 365)),
                'rating': np.random.randint(1, 6),
                'customer_id': f"CUST_{np.random.randint(1000, 9999)}"
            })
        
        return pd.DataFrame(feedback_records)
    
    def clean_text(self, text):
        text = text.lower()
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def tokenize_and_lemmatize(self, text):
        tokens = word_tokenize(text)
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens 
                 if token not in self.stop_words and len(token) > 2]
        return ' '.join(tokens)
    
    def preprocess_dataframe(self, df):
        print("Starting data preprocessing...")
        
        initial_count = len(df)
        df = df.drop_duplicates(subset=['feedback'], keep='first')
        print(f"Removed {initial_count - len(df)} duplicate records")
        
        df = df.dropna(subset=['feedback'])
        
        df['cleaned_feedback'] = df['feedback'].apply(self.clean_text)
        df['processed_feedback'] = df['cleaned_feedback'].apply(self.tokenize_and_lemmatize)
        
        df = df[df['processed_feedback'].str.len() > 0]
        
        print(f"Final dataset size: {len(df)} records")
        
        return df
    
    def save_datasets(self, df, output_dir='./data'):
        os.makedirs(output_dir, exist_ok=True)
        
        df.to_csv(f'{output_dir}/cleaned_feedback.csv', index=False)
        print(f"Saved CSV: {output_dir}/cleaned_feedback.csv")
        
        df.to_json(f'{output_dir}/cleaned_feedback.json', orient='records', indent=2)
        print(f"Saved JSON: {output_dir}/cleaned_feedback.json")
        
        dataset_statistics = {
            'total_records': len(df),
            'positive': len(df[df['label'] == 1]),
            'negative': len(df[df['label'] == -1]),
            'neutral': len(df[df['label'] == 0]),
            'date_range': f"{df['date'].min()} to {df['date'].max()}",
            'avg_rating': float(df['rating'].mean())
        }
        
        with open(f'{output_dir}/dataset_stats.json', 'w') as f:
            json.dump(dataset_statistics, f, indent=2, default=str)
        
        return dataset_statistics


if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    
    print("Generating customer feedback data...")
    df = preprocessor.generate_feedback_data(num_records=1200)
    
    df_cleaned = preprocessor.preprocess_dataframe(df)
    
    stats = preprocessor.save_datasets(df_cleaned)
    
    print("\nDataset Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
