"""
Social Media Sentiment Analysis on Parliamentary Bills
This script performs comprehensive analysis on social media sentiments regarding parliamentary bills.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

def load_data(filepath='social_media_sentiments.csv'):
    """Load the social media sentiment dataset."""
    df = pd.read_csv(filepath)
    df['post_date'] = pd.to_datetime(df['post_date'])
    return df

def basic_statistics(df):
    """Display basic statistics about the dataset."""
    print("="*60)
    print("DATASET OVERVIEW")
    print("="*60)
    print(f"\nTotal Posts: {len(df)}")
    print(f"Date Range: {df['post_date'].min()} to {df['post_date'].max()}")
    print(f"\nPlatform Distribution:")
    print(df['platform'].value_counts())
    print(f"\nUnique Bills: {df['bill_name'].nunique()}")
    print(f"Unique Users: {df['user_id'].nunique()}")
    
    print("\n" + "="*60)
    print("SENTIMENT DISTRIBUTION")
    print("="*60)
    sentiment_counts = df['sentiment'].value_counts()
    print(sentiment_counts)
    print(f"\nSentiment Percentages:")
    print(df['sentiment'].value_counts(normalize=True) * 100)
    
    print("\n" + "="*60)
    print("ENGAGEMENT STATISTICS")
    print("="*60)
    print(f"\nAverage Likes: {df['likes'].mean():.2f}")
    print(f"Average Shares: {df['shares'].mean():.2f}")
    print(f"Average Comments: {df['comments'].mean():.2f}")
    print(f"Average Retweets: {df['retweets'].mean():.2f}")
    print(f"Average Engagement Rate: {df['engagement_rate'].mean():.2f}%")
    
    return df

def sentiment_by_topic(df):
    """Analyze sentiment distribution by bill topic."""
    print("\n" + "="*60)
    print("SENTIMENT BY BILL TOPIC")
    print("="*60)
    
    sentiment_topic = pd.crosstab(df['bill_topic'], df['sentiment'], normalize='index') * 100
    print("\nSentiment Percentage by Topic:")
    print(sentiment_topic.round(2))
    
    return sentiment_topic

def engagement_by_sentiment(df):
    """Analyze engagement metrics by sentiment."""
    print("\n" + "="*60)
    print("ENGAGEMENT BY SENTIMENT")
    print("="*60)
    
    engagement_cols = ['likes', 'shares', 'comments', 'retweets', 'engagement_rate']
    
    for col in engagement_cols:
        print(f"\nAverage {col.upper()} by Sentiment:")
        print(df.groupby('sentiment')[col].mean().round(2))

def top_engaging_bills(df, top_n=10):
    """Identify the most engaging bills."""
    print("\n" + "="*60)
    print(f"TOP {top_n} MOST ENGAGING BILLS")
    print("="*60)
    
    # Calculate total engagement
    df['total_engagement'] = df['likes'] + df['shares'] + df['comments'] + df['retweets']
    
    top_bills = df.groupby('bill_name').agg({
        'total_engagement': 'sum',
        'likes': 'sum',
        'engagement_rate': 'mean',
        'sentiment': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'neutral'
    }).sort_values('total_engagement', ascending=False).head(top_n)
    
    print(top_bills)
    return top_bills

def sentiment_score_analysis(df):
    """Analyze sentiment scores."""
    print("\n" + "="*60)
    print("SENTIMENT SCORE ANALYSIS")
    print("="*60)
    
    print(f"\nOverall Sentiment Score Statistics:")
    print(df['sentiment_score'].describe())
    
    print(f"\nSentiment Score by Category:")
    print(df.groupby('sentiment')['sentiment_score'].describe())

def platform_comparison(df):
    """Compare metrics across platforms."""
    print("\n" + "="*60)
    print("PLATFORM COMPARISON")
    print("="*60)
    
    platform_stats = df.groupby('platform').agg({
        'likes': 'mean',
        'shares': 'mean',
        'comments': 'mean',
        'engagement_rate': 'mean',
        'sentiment_score': 'mean'
    }).round(2)
    
    print("\nAverage Metrics by Platform:")
    print(platform_stats)
    
    print("\nSentiment Distribution by Platform:")
    print(pd.crosstab(df['platform'], df['sentiment'], normalize='index') * 100)

def most_common_words(df, sentiment=None, top_n=20):
    """Extract most common words from posts."""
    from collections import Counter
    import re
    
    if sentiment:
        posts = df[df['sentiment'] == sentiment]['post_content']
        print(f"\n{'='*60}")
        print(f"TOP {top_n} WORDS IN {sentiment.upper()} POSTS")
        print(f"{'='*60}")
    else:
        posts = df['post_content']
        print(f"\n{'='*60}")
        print(f"TOP {top_n} WORDS IN ALL POSTS")
        print(f"{'='*60}")
    
    # Combine all posts and extract words
    all_text = ' '.join(posts.str.lower())
    
    # Remove special characters and common words
    words = re.findall(r'\b[a-z]{4,}\b', all_text)
    
    # Common stopwords to exclude
    stopwords = {'this', 'that', 'with', 'from', 'will', 'more', 'bill', 'parliament', 
                 'bills', 'about', 'your', 'have', 'been', 'their', 'what', 'they'}
    
    filtered_words = [w for w in words if w not in stopwords]
    
    word_counts = Counter(filtered_words)
    
    for word, count in word_counts.most_common(top_n):
        print(f"{word}: {count}")

def temporal_analysis(df):
    """Analyze sentiment trends over time."""
    print("\n" + "="*60)
    print("TEMPORAL ANALYSIS")
    print("="*60)
    
    daily_sentiment = df.groupby([df['post_date'].dt.date, 'sentiment']).size().unstack(fill_value=0)
    print("\nDaily Sentiment Counts (First 10 days):")
    print(daily_sentiment.head(10))
    
    print("\nAverage Engagement Rate Over Time:")
    daily_engagement = df.groupby(df['post_date'].dt.date)['engagement_rate'].mean()
    print(daily_engagement.head(10))

def main():
    """Main analysis function."""
    print("\n" + "#"*60)
    print("# SOCIAL MEDIA SENTIMENT ANALYSIS ON PARLIAMENTARY BILLS")
    print("#"*60)
    
    # Load data
    df = load_data()
    
    # Run analyses
    basic_statistics(df)
    sentiment_by_topic(df)
    engagement_by_sentiment(df)
    top_engaging_bills(df)
    sentiment_score_analysis(df)
    platform_comparison(df)
    temporal_analysis(df)
    
    # Word analysis
    most_common_words(df, sentiment='positive')
    most_common_words(df, sentiment='negative')
    most_common_words(df, sentiment='neutral')
    
    print("\n" + "#"*60)
    print("# ANALYSIS COMPLETE")
    print("#"*60)
    print("\nRun visualizations.py to generate charts and graphs.")

if __name__ == "__main__":
    main()
