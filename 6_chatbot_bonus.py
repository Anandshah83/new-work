import json
import pandas as pd
from transformers import pipeline
import torch


class FeedbackChatbot:
    def __init__(self, df, insights_report):
        self.df = df
        self.insights = insights_report
        
        self.qa_pipeline = pipeline(
            "question-answering",
            model="deepset/roberta-base-squad2",
            device=0 if torch.cuda.is_available() else -1
        )
        
        self.generation_pipeline = pipeline(
            "text-generation",
            model="gpt2",
            device=0 if torch.cuda.is_available() else -1
        )
    
    def get_context(self):
        context = f"""
        Customer Feedback Analysis Summary:
        - Total feedback records: {self.insights['total_feedback']}
        - Average rating: {self.insights['average_rating']:.2f}
        - Positive feedback: {self.insights['sentiment_distribution']['positive']}
        - Negative feedback: {self.insights['sentiment_distribution']['negative']}
        - Neutral feedback: {self.insights['sentiment_distribution']['neutral']}
        
        Top Issues: {', '.join(list(self.insights['recurring_issues'].keys())[:5])}
        
        Predicted satisfaction for next month: {self.insights.get('predicted_avg_rating_next_month', 'N/A')}
        """
        return context
    
    def answer_question(self, question):
        context = self.get_context()
        
        try:
            result = self.qa_pipeline(question=question, context=context)
            return result['answer']
        except Exception as e:
            return f"I couldn't find a specific answer, but here's what I know: {context}"
    
    def suggest_improvements(self):
        issues = self.insights.get('recurring_issues', {})
        
        suggestions = []
        
        if issues:
            top_issues = list(issues.keys())[:3]
            suggestions.append(f"Address top complaints: {', '.join(top_issues)}")
        
        if self.insights['average_rating'] < 3.5:
            suggestions.append("Focus on improving overall product quality")
        
        negative_pct = (self.insights['sentiment_distribution']['negative'] / 
                       self.insights['total_feedback']) * 100
        
        if negative_pct > 30:
            suggestions.append("Implement customer service improvements")
        
        return suggestions
    
    def interactive_chat(self):
        print("=" * 60)
        print("Customer Feedback Analysis Chatbot")
        print("=" * 60)
        print("\nHello! I can help you understand your customer feedback.")
        print("Ask me questions about sentiment, ratings, issues, or predictions.")
        print("Type 'suggestions' for improvement recommendations.")
        print("Type 'quit' to exit.\n")
        
        while True:
            user_input = input("You: ").strip()
            
            if user_input.lower() == 'quit':
                print("Goodbye!")
                break
            
            if user_input.lower() == 'suggestions':
                suggestions = self.suggest_improvements()
                print("\nRecommendations:")
                for i, suggestion in enumerate(suggestions, 1):
                    print(f"  {i}. {suggestion}")
                print()
            elif user_input:
                response = self.answer_question(user_input)
                print(f"Chatbot: {response}\n")


if __name__ == "__main__":
    df = pd.read_csv('./data/cleaned_feedback.csv')
    
    with open('./reports/AI_insights_report.json', 'r') as f:
        insights = json.load(f)
    
    chatbot = FeedbackChatbot(df, insights)
    chatbot.interactive_chat()
