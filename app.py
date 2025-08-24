import streamlit as st
import pandas as pd
import feedparser
from urllib.parse import quote
from email.utils import parsedate_to_datetime
from datetime import timezone
from typing import List, Dict, Any
import numpy as np
import time
import re

import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

import plotly.express as px
from sklearn.feature_extraction.text import CountVectorizer
from wordcloud import WordCloud
import matplotlib.pyplot as plt

st.set_page_config(page_title='News Aggregator AI Agent', page_icon='📰', layout='wide', initial_sidebar_state='expanded')

# Ensure VADER is available (in case this script runs outside the setup cell)
try:
    _ = nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon')

SIA = SentimentIntensityAnalyzer()

@st.cache_data(ttl=300)
def fetch_google_news(topics: List[str], per_topic: int = 30) -> pd.DataFrame:
    records: List[Dict[str, Any]] = []
    for topic in topics:
        if not topic:
            continue
        url = f'https://news.google.com/rss/search?q={quote(topic)}&hl=en-US&gl=US&ceid=US:en'
        feed = feedparser.parse(url)
        for entry in feed.entries[:per_topic]:
            # Parse datetime from available fields
            dt = None
            for key in ['published', 'updated']:
                if key in entry:
                    try:
                        dt = parsedate_to_datetime(entry.get(key))
                        if dt and dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        if dt:
                            dt = dt.astimezone(timezone.utc)
                        break
                    except Exception:
                        pass
            source_title = ''
            try:
                if hasattr(entry, 'source') and entry.source and 'title' in entry.source:
                    source_title = entry.source['title']
            except Exception:
                source_title = ''
            summary = ''
            try:
                summary = re.sub('<.*?>', '', entry.get('summary', '') or '')
            except Exception:
                summary = ''
            records.append({
                'topic': topic,
                'title': entry.get('title', '').strip(),
                'link': entry.get('link', '').strip(),
                'published_at': dt,
                'source': source_title,
                'summary': summary
            })
    df = pd.DataFrame.from_records(records)
    if df.empty:
        return df
    # Deduplicate by link
    df = df.sort_values(['published_at'], ascending=[False]).drop_duplicates(subset=['link'], keep='first').reset_index(drop=True)
    # Keep only top 10 most recent overall
    df = df.sort_values('published_at', ascending=False).head(10).reset_index(drop=True)
    return df

def add_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    def label_from_compound(c: float) -> str:
        if c >= 0.05:
            return 'positive'
        if c <= -0.05:
            return 'negative'
        return 'neutral'
    scores = df['title'].fillna('').apply(lambda t: SIA.polarity_scores(t)['compound'])
    df = df.copy()
    df['sentiment_score'] = scores
    df['sentiment'] = df['sentiment_score'].apply(label_from_compound)
    return df

def sentiment_colors() -> dict:
    return {'positive': '#22c55e', 'neutral': '#94a3b8', 'negative': '#ef4444'}

def render_article(row: pd.Series):
    colors = sentiment_colors()
    badge = row.get('sentiment', 'neutral')
    color = colors.get(badge, '#94a3b8')
    date_txt = ''
    try:
        if pd.notnull(row.get('published_at')):
            date_txt = row['published_at'].strftime('%Y-%m-%d %H:%M UTC')
    except Exception:
        date_txt = ''
    st.markdown(f"""
<div style='padding:12px;border:1px solid #e5e7eb;border-radius:10px;margin-bottom:10px;background:#0b0f19;'>
  <div style='display:flex;gap:10px;align-items:center;flex-wrap:wrap;'>
    <span style='background:{color};color:white;font-weight:600;padding:2px 8px;border-radius:999px;text-transform:capitalize;font-size:12px;'>{badge}</span>
    <span style='color:#e5e7eb;font-size:12px;'>{date_txt}</span>
    <span style='color:#9ca3af;font-size:12px;'> {row.get('source','')}</span>
  </div>
  <div style='margin-top:6px;'>
    <a href='{row.get('link','')}' target='_blank' style='color:#60a5fa;text-decoration:none;font-size:16px;font-weight:600;'>{row.get('title','')}</a>
  </div>
</div>
""" , unsafe_allow_html=True)

def make_keyword_chart(df: pd.DataFrame):
    texts = df['title'].fillna('').tolist()
    if not any(texts):
        st.info('No text available for keyword analytics.')
        return
    cv = CountVectorizer(stop_words='english', ngram_range=(1,1), max_df=0.85)
    X = cv.fit_transform(texts)
    freqs = np.asarray(X.sum(axis=0)).ravel()
    vocab = np.array(cv.get_feature_names_out())
    idx = np.argsort(freqs)[::-1][:20]
    top_df = pd.DataFrame({'term': vocab[idx], 'count': freqs[idx]})
    fig = px.bar(top_df, x='term', y='count', title='Top Keywords', text='count', height=320)
    fig.update_layout(margin=dict(l=10,r=10,t=50,b=10))
    st.plotly_chart(fig, use_container_width=True)

def make_sentiment_chart(df: pd.DataFrame):
    if df.empty or 'sentiment' not in df:
        return
    counts = df['sentiment'].value_counts().reindex(['positive','neutral','negative']).fillna(0).astype(int)
    colors = sentiment_colors()
    sdf = pd.DataFrame({'sentiment': counts.index, 'count': counts.values, 'color': [colors[s] for s in counts.index]})
    fig = px.bar(sdf, x='sentiment', y='count', title='Sentiment Distribution', color='sentiment', color_discrete_map=colors, text='count', height=320)
    fig.update_layout(showlegend=False, margin=dict(l=10,r=10,t=50,b=10))
    st.plotly_chart(fig, use_container_width=True)

def make_wordcloud(df: pd.DataFrame):
    text = ' '.join((df['title'].fillna('') + ' ' + df['summary'].fillna('')).tolist())
    if not text.strip():
        st.info('No text available for word cloud.')
        return
    wc = WordCloud(width=800, height=320, background_color='white', colormap='viridis').generate(text)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    st.pyplot(fig, use_container_width=True)

def make_timeline(df: pd.DataFrame):
    if df.empty or 'published_at' not in df:
        return
    tmp = df.copy()
    tmp['date'] = tmp['published_at'].dt.floor('h')
    g = tmp.groupby('date').size().reset_index(name='count')
    fig = px.line(g, x='date', y='count', title='Articles Over Time (UTC)', markers=True, height=320)
    fig.update_layout(margin=dict(l=10,r=10,t=50,b=10))
    st.plotly_chart(fig, use_container_width=True)

def app():
    st.markdown("""
    <style>
    .stApp { background: #0b1020; color: #e5e7eb; }
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    </style>
    """, unsafe_allow_html=True)

    st.title('📰 News Aggregator AI Agent')
    st.caption('Enter up to three topics, retrieve the 10 most recent headlines, get sentiment and visuals, and optionally chat.')

    with st.sidebar:
        st.header('Preferences')
        t1 = st.text_input('Topic 1', placeholder='e.g., AI', value='AI')
        t2 = st.text_input('Topic 2', placeholder='e.g., climate change', value='climate change')
        t3 = st.text_input('Topic 3', placeholder='e.g., Tesla', value='Tesla')
        per_topic = st.slider('Max results per topic (fetch limit)', 5, 50, 30, 5)
        run = st.button('Find News', type='primary')
        st.markdown('—')
        st.write('Tip: Adjust the fetch limit if the feed looks sparse or too noisy.')

    if run:
        topics = [x.strip() for x in [t1, t2, t3] if x.strip()]
        with st.spinner('Fetching news...'):
            df = fetch_google_news(topics, per_topic=per_topic)
            df = add_sentiment(df)
        if df.empty:
            st.warning('No results found. Try different topics.')
        else:
            st.subheader('Top 10 Recent Headlines')
            for _, row in df.iterrows():
                render_article(row)
            st.divider()
            st.subheader('Insights')
            c1, c2 = st.columns([1,1])
            with c1:
                make_sentiment_chart(df)
            with c2:
                make_keyword_chart(df)
            c3, c4 = st.columns([1,1])
            with c3:
                make_wordcloud(df)
            with c4:
                make_timeline(df)
            st.download_button('Download CSV', df.to_csv(index=False).encode('utf-8'), file_name='news_results.csv', mime='text/csv')

    st.divider()
    st.subheader('Quick Chat')
    with st.form('chat_form'):
        q = st.text_input('Ask: e.g., Find news on Intel stock price')
        send = st.form_submit_button('Send')
        if send and q.strip():
            with st.spinner('Searching...'):
                cdf = fetch_google_news([q.strip()], per_topic=10)
                cdf = add_sentiment(cdf)
            if cdf.empty:
                st.info('I could not find recent items for that query. Try rephrasing.')
            else:
                st.write('Here are a few recent links you can check:')
                for link in cdf['link'].dropna().head(3).tolist():
                    st.markdown(f'- {link}')
                st.caption('Hope these help!')

    with st.expander('References and Attribution'):
        st.markdown('- Google News RSS: https://news.google.com')
        st.markdown('- feedparser: https://github.com/kurtmckee/feedparser')
        st.markdown('- NLTK VADER: https://github.com/cjhutto/vaderSentiment')
        st.markdown('- Plotly: https://plotly.com/python/')
        st.markdown('- scikit-learn CountVectorizer: https://scikit-learn.org')
        st.markdown('- WordCloud: https://amueller.github.io/word_cloud/')

    with st.expander('AI Assistance Disclosure'):
        st.markdown('Code authored with assistance from AI tooling. Major prompts: design a news aggregator, build Streamlit app, sentiment with VADER, Colab tunnel URL. Review and testing performed manually.')

if __name__ == '__main__':
    app()
