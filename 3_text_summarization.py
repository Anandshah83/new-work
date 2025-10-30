import pandas as pd
import numpy as np
import torch
from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.tokenize import sent_tokenize

nltk.download('punkt', quiet=True)


class TextSummarizer:
    def __init__(self):
        self.abstractive_pipeline = pipeline(
            "summarization",
            model="facebook/bart-large-cnn",
            device=0 if torch.cuda.is_available() else -1
        )
        
    def extractive_summarization(self, text, num_sentences=3):
        sentences = sent_tokenize(text)
        
        if len(sentences) <= num_sentences:
            return text
        
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(sentences)
        
        doc_vector = tfidf_matrix.mean(axis=0)
        similarities = cosine_similarity(tfidf_matrix, doc_vector).flatten()
        
        top_indices = similarities.argsort()[-num_sentences:][::-1]
        top_indices = sorted(top_indices)
        
        summary = ' '.join([sentences[i] for i in top_indices])
        return summary
    
    def abstractive_summarization(self, text, max_length=100, min_length=30):
        try:
            words = text.split()
            if len(words) > 1024:
                text = ' '.join(words[:1024])
            
            summary = self.abstractive_pipeline(text, max_length=max_length, min_length=min_length)
            return summary[0]['summary_text']
        except Exception as e:
            print(f"Error in abstractive summarization: {e}")
            return self.extractive_summarization(text)
    
    def generate_dual_summaries(self, text):
        extractive = self.extractive_summarization(text, num_sentences=2)
        abstractive = self.abstractive_summarization(text)
        
        return {
            'original': text,
            'extractive_summary': extractive,
            'abstractive_summary': abstractive
        }
    
    def process_feedback_batch(self, df, sample_size=100):
        results = []
        
        sample_df = df.sample(n=min(sample_size, len(df)), random_state=42)
        
        for idx, row in sample_df.iterrows():
            summaries = self.generate_dual_summaries(row['cleaned_feedback'])
            summaries['id'] = row['id']
            summaries['original_sentiment'] = row['sentiment']
            results.append(summaries)
        
        return pd.DataFrame(results)


if __name__ == "__main__":
    df = pd.read_csv('./data/cleaned_feedback.csv')
    
    summarizer = TextSummarizer()
    
    print("Generating summaries for sample feedback...")
    summaries_df = summarizer.process_feedback_batch(df, sample_size=50)
    
    summaries_df.to_csv('./data/summaries.csv', index=False)
    print("Summaries saved to ./data/summaries.csv")
    
    print("\n=== Summarization Examples ===")
    for idx, row in summaries_df.head(3).iterrows():
        print(f"\nOriginal: {row['original'][:100]}...")
        print(f"Extractive: {row['extractive_summary']}")
        print(f"Abstractive: {row['abstractive_summary']}")
