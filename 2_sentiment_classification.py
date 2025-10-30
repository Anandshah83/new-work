import pandas as pd
import numpy as np
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, TextClassificationPipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pickle
import json
from tqdm import tqdm
import os


class SentimentClassifier:
    def __init__(self, model_name='distilbert-base-uncased-finetuned-sst-2-english'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        self.model = DistilBertForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.pipeline = TextClassificationPipeline(
            model=self.model,
            tokenizer=self.tokenizer,
            device=0 if torch.cuda.is_available() else -1
        )
        self.label_map = {0: 'negative', 1: 'positive'}
        
    def predict_sentiment(self, text):
        result = self.pipeline(text, truncation=True)[0]
        label = result['label'].lower()
        score = result['score']
        
        if label == 'positive':
            return 1, score
        else:
            return -1, score
    
    def batch_predict(self, texts, batch_size=32):
        predictions = []
        scores = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Predicting sentiments"):
            batch = texts[i:i+batch_size]
            for text in batch:
                pred, score = self.predict_sentiment(text)
                predictions.append(pred)
                scores.append(score)
        
        return predictions, scores
    
    def evaluate_model(self, df):
        print("Evaluating model performance...")
        
        predictions, scores = self.batch_predict(df['cleaned_feedback'].tolist())
        
        y_true = df['label'].tolist()
        
        accuracy = accuracy_score(y_true, predictions)
        precision = precision_score(y_true, predictions, average='weighted', zero_division=0)
        recall = recall_score(y_true, predictions, average='weighted', zero_division=0)
        f1 = f1_score(y_true, predictions, average='weighted', zero_division=0)
        
        metrics = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'confusion_matrix': confusion_matrix(y_true, predictions).tolist()
        }
        
        print("\nModel Performance Metrics:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        
        return metrics, predictions, scores
    
    def save_model(self, filepath='./models/sentiment_model.pkl'):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'model': self.model,
            'tokenizer': self.tokenizer,
            'label_map': self.label_map
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filepath}")


if __name__ == "__main__":
    df = pd.read_csv('./data/cleaned_feedback.csv')
    
    classifier = SentimentClassifier()
    
    metrics, predictions, scores = classifier.evaluate_model(df)
    
    os.makedirs('./models', exist_ok=True)
    with open('./models/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    classifier.save_model()
    
    df['predicted_sentiment'] = predictions
    df['confidence_score'] = scores
    df.to_csv('./data/predictions.csv', index=False)
    print("Predictions saved to ./data/predictions.csv")
