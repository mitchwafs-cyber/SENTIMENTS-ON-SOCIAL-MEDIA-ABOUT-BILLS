# Social Media Sentiments Analysis on Parliamentary Bills

## Project Overview
This project analyzes public sentiment on social media regarding how bills are passed in parliament, including engagement metrics and sentiment patterns.

## Dataset Description

### File: `social_media_sentiments.csv`

The dataset contains **100 synthetic social media posts** about various parliamentary bills with the following features:

#### Columns:
- **post_id**: Unique identifier for each post (1-100)
- **user_id**: Unique user identifier (U10001-U10100)
- **username**: Social media handle
- **platform**: Social media platform (Twitter, Facebook)
- **post_date**: Date of the post (YYYY-MM-DD)
- **post_time**: Time of the post (HH:MM:SS)
- **bill_name**: Name of the parliamentary bill discussed
- **bill_topic**: Category of the bill (Healthcare, Environment, Education, Technology, Economy, etc.)
- **post_content**: The actual text content of the social media post
- **sentiment**: Classified sentiment (positive, negative, neutral)
- **sentiment_score**: Numerical sentiment score (-1 to +1)
- **likes**: Number of likes received
- **shares**: Number of shares (Facebook) or quote tweets
- **comments**: Number of comments
- **retweets**: Number of retweets (Twitter only, 0 for Facebook)
- **engagement_rate**: Overall engagement rate percentage

### Bill Topics Covered:
1. **Healthcare**: Healthcare Reform, Mental Health, Drug Policy Reform, Food Safety
2. **Environment**: Climate Action, Renewable Energy, Clean Water, Marine Protection
3. **Education**: Education Funding, Student Loan Relief, Research Funding
4. **Technology**: Privacy Protection, Cybersecurity, AI Regulation, Net Neutrality
5. **Employment**: Labor Rights, Workers Safety, Gig Economy
6. **Economy**: Small Business Act, Infrastructure
7. **Social Security**: Pension Reform
8. **Agriculture**: Agriculture Support, Rural Development
9. **Transportation**: Public Transit, Infrastructure
10. **Housing**: Affordable Housing
11. **Immigration**: Immigration Reform
12. **Military**: Veterans Benefits
13. **Culture**: Arts Funding
14. **Civil Rights**: Accessibility
15. **Democracy**: Electoral Reform, Campaign Finance
16. **Justice**: Cannabis Legalization
17. **Family**: Childcare Support

### Sentiment Distribution:
- **Positive**: ~33% (Supportive of bills passed)
- **Negative**: ~33% (Critical of bills passed)
- **Neutral**: ~33% (Informational/news reporting)

### Engagement Metrics:
- Positive posts tend to have higher engagement rates
- Controversial topics (Climate, Immigration, Cannabis) show higher overall engagement
- Platform differences: Twitter shows retweets, Facebook shows shares

## Analysis Ideas

1. **Sentiment Analysis**:
   - Compare sentiment distributions across different bill topics
   - Analyze sentiment trends over time
   - Correlate sentiment scores with engagement metrics

2. **Engagement Analysis**:
   - Which bills generate the most engagement?
   - Platform comparison (Twitter vs Facebook)
   - Relationship between sentiment and engagement

3. **Topic Modeling**:
   - Identify common themes in positive vs negative posts
   - Word clouds for different sentiment categories
   - Keyword extraction by bill topic

4. **Visualization Ideas**:
   - Sentiment distribution by bill topic (bar charts)
   - Engagement metrics over time (line graphs)
   - Scatter plots: sentiment score vs engagement rate
   - Heatmaps: sentiment by topic and platform
   - Word clouds for positive/negative/neutral posts
   - Network graphs showing user engagement patterns

## Getting Started

1. Load the dataset:
```python
import pandas as pd
df = pd.read_csv('social_media_sentiments.csv')
```

2. Run the analysis script:
```python
python sentiment_analysis.py
```

3. Generate visualizations:
```python
python visualizations.py
```

## Requirements
- Python 3.8+
- pandas
- numpy
- matplotlib
- seaborn
- plotly
- wordcloud
- textblob or VADER for sentiment analysis validation
- scikit-learn for ML models

## Future Enhancements
- Real-time sentiment tracking
- Predictive models for engagement
- Influencer identification
- Geographic analysis
- Temporal pattern detection
