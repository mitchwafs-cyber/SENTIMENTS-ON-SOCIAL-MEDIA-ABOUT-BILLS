"""
Interactive Dashboard Generator for Social Media Sentiment Analysis
Creates a standalone HTML dashboard that can be opened in any browser
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from datetime import datetime

def load_data(filepath='social_media_sentiments.csv'):
    """Load the social media sentiment dataset."""
    df = pd.read_csv(filepath)
    df['post_date'] = pd.to_datetime(df['post_date'])
    df['total_engagement'] = df['likes'] + df['shares'] + df['comments'] + df['retweets']
    return df

def create_interactive_dashboard(df):
    """Create an interactive HTML dashboard."""
    
    # Color scheme
    colors = {
        'positive': '#2ecc71',
        'negative': '#e74c3c',
        'neutral': '#95a5a6',
        'primary': '#3498db',
        'secondary': '#9b59b6'
    }
    
    # Create subplots
    fig = make_subplots(
        rows=4, cols=3,
        subplot_titles=(
            'Sentiment Distribution', 
            'Posts by Platform', 
            'Engagement Rate by Sentiment',
            'Top 10 Bill Topics', 
            'Sentiment Score Distribution', 
            'Daily Post Volume',
            'Top 10 Most Engaging Bills', 
            'Platform Engagement Comparison',
            'Sentiment Trends Over Time',
            'Engagement Metrics Breakdown',
            'Sentiment by Topic Heatmap',
            'Sentiment Score vs Engagement'
        ),
        specs=[
            [{'type': 'pie'}, {'type': 'bar'}, {'type': 'bar'}],
            [{'type': 'bar'}, {'type': 'histogram'}, {'type': 'scatter'}],
            [{'type': 'bar', 'colspan': 2}, None, {'type': 'bar'}],
            [{'type': 'scatter'}, {'type': 'heatmap', 'colspan': 2}, None]
        ],
        row_heights=[0.25, 0.25, 0.25, 0.25],
        vertical_spacing=0.12,
        horizontal_spacing=0.1
    )
    
    # 1. Sentiment Distribution (Pie Chart)
    sentiment_counts = df['sentiment'].value_counts()
    fig.add_trace(
        go.Pie(
            labels=sentiment_counts.index,
            values=sentiment_counts.values,
            marker=dict(colors=[colors[s] for s in sentiment_counts.index]),
            textinfo='label+percent',
            hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>'
        ),
        row=1, col=1
    )
    
    # 2. Posts by Platform
    platform_counts = df['platform'].value_counts()
    fig.add_trace(
        go.Bar(
            x=platform_counts.index,
            y=platform_counts.values,
            marker_color=[colors['primary'], colors['secondary']],
            text=platform_counts.values,
            textposition='outside',
            hovertemplate='<b>%{x}</b><br>Posts: %{y}<extra></extra>'
        ),
        row=1, col=2
    )
    
    # 3. Engagement Rate by Sentiment
    sentiment_engagement = df.groupby('sentiment')['engagement_rate'].mean().sort_values(ascending=False)
    fig.add_trace(
        go.Bar(
            x=sentiment_engagement.index,
            y=sentiment_engagement.values,
            marker_color=[colors[s] for s in sentiment_engagement.index],
            text=[f'{v:.1f}%' for v in sentiment_engagement.values],
            textposition='outside',
            hovertemplate='<b>%{x}</b><br>Avg Engagement: %{y:.2f}%<extra></extra>'
        ),
        row=1, col=3
    )
    
    # 4. Top 10 Bill Topics
    top_topics = df['bill_topic'].value_counts().head(10)
    fig.add_trace(
        go.Bar(
            y=top_topics.index[::-1],
            x=top_topics.values[::-1],
            orientation='h',
            marker_color=colors['secondary'],
            text=top_topics.values[::-1],
            textposition='outside',
            hovertemplate='<b>%{y}</b><br>Posts: %{x}<extra></extra>'
        ),
        row=2, col=1
    )
    
    # 5. Sentiment Score Distribution
    fig.add_trace(
        go.Histogram(
            x=df['sentiment_score'],
            nbinsx=30,
            marker_color=colors['primary'],
            hovertemplate='Score Range: %{x}<br>Count: %{y}<extra></extra>'
        ),
        row=2, col=2
    )
    
    # 6. Daily Post Volume
    daily_posts = df.groupby(df['post_date'].dt.date).size()
    fig.add_trace(
        go.Scatter(
            x=daily_posts.index,
            y=daily_posts.values,
            mode='lines+markers',
            marker=dict(size=8, color=colors['primary']),
            line=dict(width=2, color=colors['primary']),
            fill='tozeroy',
            hovertemplate='<b>%{x}</b><br>Posts: %{y}<extra></extra>'
        ),
        row=2, col=3
    )
    
    # 7. Top 10 Most Engaging Bills
    top_bills = df.groupby('bill_name')['total_engagement'].sum().sort_values(ascending=True).tail(10)
    fig.add_trace(
        go.Bar(
            y=top_bills.index,
            x=top_bills.values,
            orientation='h',
            marker_color=colors['primary'],
            text=top_bills.values,
            textposition='outside',
            hovertemplate='<b>%{y}</b><br>Total Engagement: %{x}<extra></extra>'
        ),
        row=3, col=1
    )
    
    # 8. Platform Engagement Comparison
    platform_metrics = df.groupby('platform')[['likes', 'shares', 'comments']].mean()
    for metric in ['likes', 'shares', 'comments']:
        fig.add_trace(
            go.Bar(
                x=platform_metrics.index,
                y=platform_metrics[metric],
                name=metric.capitalize(),
                hovertemplate='<b>%{x}</b><br>' + metric.capitalize() + ': %{y:.0f}<extra></extra>'
            ),
            row=3, col=3
        )
    
    # 9. Sentiment Trends Over Time
    daily_sentiment = df.groupby([df['post_date'].dt.date, 'sentiment']).size().unstack(fill_value=0)
    for sentiment in ['positive', 'negative', 'neutral']:
        if sentiment in daily_sentiment.columns:
            fig.add_trace(
                go.Scatter(
                    x=daily_sentiment.index,
                    y=daily_sentiment[sentiment],
                    mode='lines+markers',
                    name=sentiment.capitalize(),
                    marker=dict(size=6, color=colors[sentiment]),
                    line=dict(width=2, color=colors[sentiment]),
                    hovertemplate='<b>%{x}</b><br>Posts: %{y}<extra></extra>'
                ),
                row=4, col=1
            )
    
    # 10. Sentiment by Topic Heatmap
    topic_sentiment = pd.crosstab(df['bill_topic'], df['sentiment'])
    fig.add_trace(
        go.Heatmap(
            z=topic_sentiment.values,
            x=topic_sentiment.columns,
            y=topic_sentiment.index,
            colorscale='YlOrRd',
            hovertemplate='<b>%{y}</b><br>Sentiment: %{x}<br>Count: %{z}<extra></extra>'
        ),
        row=4, col=2
    )
    
    # Update layout
    fig.update_layout(
        title={
            'text': '<b>Social Media Sentiment Analysis Dashboard</b><br>Parliamentary Bills Sentiment & Engagement Metrics',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 24, 'color': '#2c3e50'}
        },
        height=1800,
        showlegend=True,
        template='plotly_white',
        font=dict(family="Arial, sans-serif", size=11),
        hovermode='closest'
    )
    
    # Update axes labels
    fig.update_xaxes(title_text="Platform", row=1, col=2)
    fig.update_xaxes(title_text="Sentiment", row=1, col=3)
    fig.update_xaxes(title_text="Number of Posts", row=2, col=1)
    fig.update_xaxes(title_text="Sentiment Score", row=2, col=2)
    fig.update_xaxes(title_text="Date", row=2, col=3)
    fig.update_xaxes(title_text="Total Engagement", row=3, col=1)
    fig.update_xaxes(title_text="Platform", row=3, col=3)
    fig.update_xaxes(title_text="Date", row=4, col=1)
    fig.update_xaxes(title_text="Sentiment", row=4, col=2)
    
    fig.update_yaxes(title_text="Count", row=1, col=2)
    fig.update_yaxes(title_text="Engagement Rate (%)", row=1, col=3)
    fig.update_yaxes(title_text="Bill Topic", row=2, col=1)
    fig.update_yaxes(title_text="Frequency", row=2, col=2)
    fig.update_yaxes(title_text="Posts", row=2, col=3)
    fig.update_yaxes(title_text="Bill Name", row=3, col=1)
    fig.update_yaxes(title_text="Average Count", row=3, col=3)
    fig.update_yaxes(title_text="Number of Posts", row=4, col=1)
    fig.update_yaxes(title_text="Bill Topic", row=4, col=2)
    
    return fig

def create_summary_stats(df):
    """Create HTML summary statistics."""
    
    total_posts = len(df)
    date_range = f"{df['post_date'].min().strftime('%Y-%m-%d')} to {df['post_date'].max().strftime('%Y-%m-%d')}"
    unique_bills = df['bill_name'].nunique()
    avg_engagement = df['engagement_rate'].mean()
    
    sentiment_dist = df['sentiment'].value_counts()
    positive_pct = (sentiment_dist.get('positive', 0) / total_posts) * 100
    negative_pct = (sentiment_dist.get('negative', 0) / total_posts) * 100
    neutral_pct = (sentiment_dist.get('neutral', 0) / total_posts) * 100
    
    html = f"""
    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 30px; border-radius: 15px; margin: 20px 0; box-shadow: 0 10px 30px rgba(0,0,0,0.3);">
        <h2 style="color: white; text-align: center; margin-bottom: 30px; font-size: 28px;">📊 Key Metrics Overview</h2>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px;">
            <div style="background: rgba(255,255,255,0.95); padding: 20px; border-radius: 10px; text-align: center; box-shadow: 0 5px 15px rgba(0,0,0,0.2);">
                <div style="font-size: 36px; font-weight: bold; color: #3498db;">{total_posts}</div>
                <div style="color: #7f8c8d; margin-top: 8px;">Total Posts</div>
            </div>
            <div style="background: rgba(255,255,255,0.95); padding: 20px; border-radius: 10px; text-align: center; box-shadow: 0 5px 15px rgba(0,0,0,0.2);">
                <div style="font-size: 36px; font-weight: bold; color: #9b59b6;">{unique_bills}</div>
                <div style="color: #7f8c8d; margin-top: 8px;">Unique Bills</div>
            </div>
            <div style="background: rgba(255,255,255,0.95); padding: 20px; border-radius: 10px; text-align: center; box-shadow: 0 5px 15px rgba(0,0,0,0.2);">
                <div style="font-size: 36px; font-weight: bold; color: #e74c3c;">{avg_engagement:.1f}%</div>
                <div style="color: #7f8c8d; margin-top: 8px;">Avg Engagement</div>
            </div>
            <div style="background: rgba(255,255,255,0.95); padding: 20px; border-radius: 10px; text-align: center; box-shadow: 0 5px 15px rgba(0,0,0,0.2);">
                <div style="font-size: 24px; font-weight: bold; color: #2ecc71;">✓ {positive_pct:.1f}%</div>
                <div style="color: #7f8c8d; margin-top: 8px;">Positive</div>
            </div>
            <div style="background: rgba(255,255,255,0.95); padding: 20px; border-radius: 10px; text-align: center; box-shadow: 0 5px 15px rgba(0,0,0,0.2);">
                <div style="font-size: 24px; font-weight: bold; color: #e74c3c;">✗ {negative_pct:.1f}%</div>
                <div style="color: #7f8c8d; margin-top: 8px;">Negative</div>
            </div>
            <div style="background: rgba(255,255,255,0.95); padding: 20px; border-radius: 10px; text-align: center; box-shadow: 0 5px 15px rgba(0,0,0,0.2);">
                <div style="font-size: 24px; font-weight: bold; color: #95a5a6;">● {neutral_pct:.1f}%</div>
                <div style="color: #7f8c8d; margin-top: 8px;">Neutral</div>
            </div>
        </div>
        <div style="text-align: center; margin-top: 25px; color: white; font-size: 14px;">
            <strong>Date Range:</strong> {date_range}
        </div>
    </div>
    """
    return html

def create_data_table(df, num_rows=20):
    """Create an interactive data table."""
    sample_df = df.head(num_rows)[['post_id', 'username', 'platform', 'post_date', 'bill_name', 
                                     'sentiment', 'likes', 'shares', 'comments', 'engagement_rate']]
    
    fig = go.Figure(data=[go.Table(
        header=dict(
            values=['<b>' + col.replace('_', ' ').title() + '</b>' for col in sample_df.columns],
            fill_color='#3498db',
            align='left',
            font=dict(color='white', size=12)
        ),
        cells=dict(
            values=[sample_df[col] for col in sample_df.columns],
            fill_color=[['#f8f9fa', 'white'] * (len(sample_df) // 2 + 1)],
            align='left',
            font=dict(size=11)
        )
    )])
    
    fig.update_layout(
        title={'text': f'<b>Sample Data (First {num_rows} Posts)</b>', 'x': 0.5, 'xanchor': 'center'},
        height=500,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    
    return fig

def main():
    """Main function to create the dashboard."""
    print("\n" + "="*60)
    print("CREATING INTERACTIVE DASHBOARD")
    print("="*60 + "\n")
    
    # Load data
    print("Loading data...")
    df = load_data()
    
    # Create dashboard
    print("Generating visualizations...")
    dashboard_fig = create_interactive_dashboard(df)
    
    # Create data table
    print("Creating data table...")
    table_fig = create_data_table(df)
    
    # Create summary stats
    print("Generating summary statistics...")
    summary_html = create_summary_stats(df)
    
    # Combine everything into one HTML file
    print("Building final dashboard...")
    
    dashboard_html = dashboard_fig.to_html(include_plotlyjs='cdn', full_html=False)
    table_html = table_fig.to_html(include_plotlyjs=False, full_html=False)
    
    full_html = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Social Media Sentiment Analysis Dashboard</title>
        <style>
            body {{
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                margin: 0;
                padding: 0;
                background: linear-gradient(to bottom, #f5f7fa 0%, #c3cfe2 100%);
                min-height: 100vh;
            }}
            .container {{
                max-width: 1400px;
                margin: 0 auto;
                padding: 20px;
            }}
            .header {{
                text-align: center;
                padding: 40px 20px;
                background: white;
                border-radius: 15px;
                box-shadow: 0 10px 30px rgba(0,0,0,0.1);
                margin-bottom: 30px;
            }}
            .header h1 {{
                color: #2c3e50;
                margin: 0 0 10px 0;
                font-size: 42px;
            }}
            .header p {{
                color: #7f8c8d;
                margin: 0;
                font-size: 16px;
            }}
            .section {{
                background: white;
                border-radius: 15px;
                padding: 30px;
                margin-bottom: 30px;
                box-shadow: 0 10px 30px rgba(0,0,0,0.1);
            }}
            .footer {{
                text-align: center;
                padding: 20px;
                color: #7f8c8d;
                font-size: 14px;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🗳️ Parliamentary Bills Sentiment Analysis</h1>
                <p>Interactive Dashboard - Social Media Engagement & Sentiment Tracking</p>
            </div>
            
            {summary_html}
            
            <div class="section">
                {dashboard_html}
            </div>
            
            <div class="section">
                {table_html}
            </div>
            
            <div class="footer">
                <p>📅 Generated on {datetime.now().strftime('%B %d, %Y at %H:%M:%S')}</p>
                <p>💡 Interactive Dashboard - Hover over charts for details, zoom and pan for exploration</p>
            </div>
        </div>
    </body>
    </html>
    """
    
    # Save to file
    output_file = 'sentiment_dashboard.html'
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(full_html)
    
    print("\n" + "="*60)
    print("✓ DASHBOARD CREATED SUCCESSFULLY!")
    print("="*60)
    print(f"\n📁 File saved as: {output_file}")
    print(f"📊 Open the file in your browser to view the interactive dashboard")
    print(f"\n💡 Features:")
    print("   • Interactive charts (hover, zoom, pan)")
    print("   • Key metrics overview")
    print("   • Sentiment trends and distributions")
    print("   • Engagement analysis")
    print("   • Data sample table")
    print("\n" + "="*60)

if __name__ == "__main__":
    main()
