"""
Visualization Script for Social Media Sentiment Analysis
Generates comprehensive visualizations for the sentiment analysis project.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
sns.set_palette("husl")

def load_data(filepath='social_media_sentiments.csv'):
    """Load the social media sentiment dataset."""
    df = pd.read_csv(filepath)
    df['post_date'] = pd.to_datetime(df['post_date'])
    df['total_engagement'] = df['likes'] + df['shares'] + df['comments'] + df['retweets']
    return df

def plot_sentiment_distribution(df):
    """Plot overall sentiment distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Count plot
    sentiment_counts = df['sentiment'].value_counts()
    colors = {'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#95a5a6'}
    ax1 = axes[0]
    sentiment_counts.plot(kind='bar', ax=ax1, color=[colors[s] for s in sentiment_counts.index])
    ax1.set_title('Sentiment Distribution (Count)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Sentiment', fontsize=12)
    ax1.set_ylabel('Number of Posts', fontsize=12)
    ax1.tick_params(axis='x', rotation=0)
    
    # Pie chart
    ax2 = axes[1]
    ax2.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%',
            colors=[colors[s] for s in sentiment_counts.index], startangle=90)
    ax2.set_title('Sentiment Distribution (Percentage)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('sentiment_distribution.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: sentiment_distribution.png")
    plt.close()

def plot_sentiment_by_topic(df):
    """Plot sentiment distribution by bill topic."""
    sentiment_topic = pd.crosstab(df['bill_topic'], df['sentiment'])
    
    fig, ax = plt.subplots(figsize=(14, 8))
    sentiment_topic.plot(kind='barh', stacked=False, ax=ax, 
                         color={'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#95a5a6'})
    ax.set_title('Sentiment Distribution by Bill Topic', fontsize=16, fontweight='bold')
    ax.set_xlabel('Number of Posts', fontsize=12)
    ax.set_ylabel('Bill Topic', fontsize=12)
    ax.legend(title='Sentiment', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('sentiment_by_topic.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: sentiment_by_topic.png")
    plt.close()

def plot_engagement_metrics(df):
    """Plot engagement metrics by sentiment."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    metrics = ['likes', 'shares', 'comments', 'engagement_rate']
    titles = ['Average Likes by Sentiment', 'Average Shares by Sentiment', 
              'Average Comments by Sentiment', 'Average Engagement Rate by Sentiment']
    
    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[idx // 2, idx % 2]
        sentiment_engagement = df.groupby('sentiment')[metric].mean().sort_values(ascending=False)
        colors = [{'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#95a5a6'}[s] 
                  for s in sentiment_engagement.index]
        sentiment_engagement.plot(kind='bar', ax=ax, color=colors)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Sentiment', fontsize=10)
        ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=10)
        ax.tick_params(axis='x', rotation=0)
    
    plt.tight_layout()
    plt.savefig('engagement_by_sentiment.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: engagement_by_sentiment.png")
    plt.close()

def plot_top_bills(df, top_n=10):
    """Plot top engaging bills."""
    top_bills = df.groupby('bill_name')['total_engagement'].sum().sort_values(ascending=False).head(top_n)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    top_bills.plot(kind='barh', ax=ax, color='#3498db')
    ax.set_title(f'Top {top_n} Bills by Total Engagement', fontsize=16, fontweight='bold')
    ax.set_xlabel('Total Engagement (Likes + Shares + Comments + Retweets)', fontsize=12)
    ax.set_ylabel('Bill Name', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('top_engaging_bills.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: top_engaging_bills.png")
    plt.close()

def plot_sentiment_score_distribution(df):
    """Plot sentiment score distributions."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Overall distribution
    ax1 = axes[0]
    ax1.hist(df['sentiment_score'], bins=30, color='#3498db', edgecolor='black', alpha=0.7)
    ax1.set_title('Overall Sentiment Score Distribution', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Sentiment Score', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Neutral (0)')
    ax1.legend()
    
    # Box plot by category
    ax2 = axes[1]
    df.boxplot(column='sentiment_score', by='sentiment', ax=ax2, 
               patch_artist=True, grid=False)
    ax2.set_title('Sentiment Score by Category', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Sentiment Category', fontsize=12)
    ax2.set_ylabel('Sentiment Score', fontsize=12)
    plt.suptitle('')  # Remove default title
    
    plt.tight_layout()
    plt.savefig('sentiment_score_distribution.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: sentiment_score_distribution.png")
    plt.close()

def plot_platform_comparison(df):
    """Compare metrics across platforms."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Engagement by platform
    ax1 = axes[0]
    platform_engagement = df.groupby('platform')[['likes', 'shares', 'comments']].mean()
    platform_engagement.plot(kind='bar', ax=ax1)
    ax1.set_title('Average Engagement Metrics by Platform', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Platform', fontsize=12)
    ax1.set_ylabel('Average Count', fontsize=12)
    ax1.tick_params(axis='x', rotation=0)
    ax1.legend(title='Metric')
    
    # Sentiment by platform
    ax2 = axes[1]
    platform_sentiment = pd.crosstab(df['platform'], df['sentiment'], normalize='index') * 100
    platform_sentiment.plot(kind='bar', ax=ax2, 
                           color={'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#95a5a6'})
    ax2.set_title('Sentiment Distribution by Platform (%)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Platform', fontsize=12)
    ax2.set_ylabel('Percentage', fontsize=12)
    ax2.tick_params(axis='x', rotation=0)
    ax2.legend(title='Sentiment')
    
    plt.tight_layout()
    plt.savefig('platform_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: platform_comparison.png")
    plt.close()

def plot_temporal_trends(df):
    """Plot sentiment trends over time."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # Daily sentiment counts
    ax1 = axes[0]
    daily_sentiment = df.groupby([df['post_date'].dt.date, 'sentiment']).size().unstack(fill_value=0)
    daily_sentiment.plot(ax=ax1, marker='o', 
                        color={'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#95a5a6'})
    ax1.set_title('Daily Sentiment Trends', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Date', fontsize=12)
    ax1.set_ylabel('Number of Posts', fontsize=12)
    ax1.legend(title='Sentiment')
    ax1.grid(True, alpha=0.3)
    
    # Daily engagement rate
    ax2 = axes[1]
    daily_engagement = df.groupby(df['post_date'].dt.date)['engagement_rate'].mean()
    daily_engagement.plot(ax=ax2, marker='o', color='#9b59b6', linewidth=2)
    ax2.set_title('Average Engagement Rate Over Time', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Date', fontsize=12)
    ax2.set_ylabel('Engagement Rate (%)', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('temporal_trends.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: temporal_trends.png")
    plt.close()

def plot_correlation_heatmap(df):
    """Plot correlation heatmap of engagement metrics."""
    engagement_cols = ['likes', 'shares', 'comments', 'retweets', 'engagement_rate', 'sentiment_score']
    correlation = df[engagement_cols].corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title('Correlation Matrix: Engagement Metrics & Sentiment', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: correlation_heatmap.png")
    plt.close()

def plot_scatter_sentiment_engagement(df):
    """Scatter plot of sentiment score vs engagement rate."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = {'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#95a5a6'}
    for sentiment in df['sentiment'].unique():
        data = df[df['sentiment'] == sentiment]
        ax.scatter(data['sentiment_score'], data['engagement_rate'], 
                  c=colors[sentiment], label=sentiment, alpha=0.6, s=100)
    
    ax.set_title('Sentiment Score vs Engagement Rate', fontsize=16, fontweight='bold')
    ax.set_xlabel('Sentiment Score', fontsize=12)
    ax.set_ylabel('Engagement Rate (%)', fontsize=12)
    ax.legend(title='Sentiment')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('sentiment_vs_engagement.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: sentiment_vs_engagement.png")
    plt.close()

def plot_topic_engagement_heatmap(df):
    """Heatmap of average engagement by topic and sentiment."""
    topic_sentiment_engagement = df.pivot_table(
        values='engagement_rate', 
        index='bill_topic', 
        columns='sentiment', 
        aggfunc='mean'
    )
    
    fig, ax = plt.subplots(figsize=(10, 10))
    sns.heatmap(topic_sentiment_engagement, annot=True, fmt='.1f', cmap='YlOrRd',
                linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title('Average Engagement Rate by Topic and Sentiment', fontsize=14, fontweight='bold')
    ax.set_xlabel('Sentiment', fontsize=12)
    ax.set_ylabel('Bill Topic', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('topic_sentiment_heatmap.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: topic_sentiment_heatmap.png")
    plt.close()

def create_dashboard(df):
    """Create a comprehensive dashboard."""
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Sentiment Distribution (Pie)
    ax1 = fig.add_subplot(gs[0, 0])
    sentiment_counts = df['sentiment'].value_counts()
    colors_map = {'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#95a5a6'}
    ax1.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%',
            colors=[colors_map[s] for s in sentiment_counts.index], startangle=90)
    ax1.set_title('Sentiment Distribution', fontweight='bold')
    
    # 2. Platform Distribution
    ax2 = fig.add_subplot(gs[0, 1])
    platform_counts = df['platform'].value_counts()
    ax2.bar(platform_counts.index, platform_counts.values, color=['#3498db', '#e67e22'])
    ax2.set_title('Posts by Platform', fontweight='bold')
    ax2.set_ylabel('Count')
    
    # 3. Average Engagement by Sentiment
    ax3 = fig.add_subplot(gs[0, 2])
    sentiment_engagement = df.groupby('sentiment')['engagement_rate'].mean().sort_values(ascending=False)
    colors = [colors_map[s] for s in sentiment_engagement.index]
    ax3.bar(sentiment_engagement.index, sentiment_engagement.values, color=colors)
    ax3.set_title('Avg Engagement Rate by Sentiment', fontweight='bold')
    ax3.set_ylabel('Engagement Rate (%)')
    
    # 4. Top 5 Topics by Post Count
    ax4 = fig.add_subplot(gs[1, 0])
    top_topics = df['bill_topic'].value_counts().head(5)
    ax4.barh(top_topics.index, top_topics.values, color='#9b59b6')
    ax4.set_title('Top 5 Bill Topics', fontweight='bold')
    ax4.set_xlabel('Number of Posts')
    
    # 5. Sentiment Score Distribution
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.hist(df['sentiment_score'], bins=20, color='#1abc9c', edgecolor='black', alpha=0.7)
    ax5.axvline(x=0, color='red', linestyle='--', linewidth=2)
    ax5.set_title('Sentiment Score Distribution', fontweight='bold')
    ax5.set_xlabel('Sentiment Score')
    ax5.set_ylabel('Frequency')
    
    # 6. Engagement Metrics Comparison
    ax6 = fig.add_subplot(gs[1, 2])
    avg_metrics = df[['likes', 'shares', 'comments']].mean()
    ax6.bar(avg_metrics.index, avg_metrics.values, color=['#e74c3c', '#3498db', '#2ecc71'])
    ax6.set_title('Average Engagement Metrics', fontweight='bold')
    ax6.set_ylabel('Average Count')
    
    # 7. Daily Sentiment Trend
    ax7 = fig.add_subplot(gs[2, :2])
    daily_sentiment = df.groupby([df['post_date'].dt.date, 'sentiment']).size().unstack(fill_value=0)
    for sentiment in ['positive', 'negative', 'neutral']:
        if sentiment in daily_sentiment.columns:
            ax7.plot(daily_sentiment.index, daily_sentiment[sentiment], 
                    marker='o', label=sentiment, color=colors_map[sentiment])
    ax7.set_title('Daily Sentiment Trends', fontweight='bold')
    ax7.set_xlabel('Date')
    ax7.set_ylabel('Number of Posts')
    ax7.legend()
    ax7.grid(True, alpha=0.3)
    plt.setp(ax7.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # 8. Top 5 Engaging Bills
    ax8 = fig.add_subplot(gs[2, 2])
    top_bills = df.groupby('bill_name')['total_engagement'].sum().sort_values(ascending=False).head(5)
    ax8.barh(range(len(top_bills)), top_bills.values, color='#f39c12')
    ax8.set_yticks(range(len(top_bills)))
    ax8.set_yticklabels([name[:20] + '...' if len(name) > 20 else name for name in top_bills.index], fontsize=8)
    ax8.set_title('Top 5 Engaging Bills', fontweight='bold')
    ax8.set_xlabel('Total Engagement')
    
    fig.suptitle('Social Media Sentiment Analysis Dashboard', fontsize=18, fontweight='bold', y=0.995)
    
    plt.savefig('dashboard.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: dashboard.png")
    plt.close()

def main():
    """Main visualization function."""
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60 + "\n")
    
    # Load data
    df = load_data()
    
    # Generate all visualizations
    plot_sentiment_distribution(df)
    plot_sentiment_by_topic(df)
    plot_engagement_metrics(df)
    plot_top_bills(df)
    plot_sentiment_score_distribution(df)
    plot_platform_comparison(df)
    plot_temporal_trends(df)
    plot_correlation_heatmap(df)
    plot_scatter_sentiment_engagement(df)
    plot_topic_engagement_heatmap(df)
    create_dashboard(df)
    
    print("\n" + "="*60)
    print("ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
    print("="*60)
    print("\nGenerated files:")
    print("  1. sentiment_distribution.png")
    print("  2. sentiment_by_topic.png")
    print("  3. engagement_by_sentiment.png")
    print("  4. top_engaging_bills.png")
    print("  5. sentiment_score_distribution.png")
    print("  6. platform_comparison.png")
    print("  7. temporal_trends.png")
    print("  8. correlation_heatmap.png")
    print("  9. sentiment_vs_engagement.png")
    print(" 10. topic_sentiment_heatmap.png")
    print(" 11. dashboard.png")

if __name__ == "__main__":
    main()
