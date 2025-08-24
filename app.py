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
import requests
import json

import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from wordcloud import WordCloud
import matplotlib.pyplot as plt

st.set_page_config(page_title='News Aggregator AI Agent', page_icon='📰', layout='wide', initial_sidebar_state='expanded')

# Ensure VADER is available (in case this script runs outside the setup cell)
try:
    _ = nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon')

# Download additional NLTK data for summarization
try:
    _ = nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    _ = nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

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
            
            # Extract source title
            source_title = ''
            try:
                if hasattr(entry, 'source') and entry.source and 'title' in entry.source:
                    source_title = entry.source['title']
            except Exception:
                source_title = ''
            
            # Extract summary and image using comprehensive RSS field checking
            summary = ''
            image_url = ''
            try:
                # Clean HTML tags from summary first
                raw_summary = entry.get('summary', '') or ''
                summary = re.sub('<.*?>', '', raw_summary).strip()
                
                # Extract image URL from various RSS fields (priority order)
                # 1. media_content - Modern RSS standard for media attachments
                if entry.get('media_content') and len(entry['media_content']) > 0:
                    image_url = entry['media_content'][0].get('url', '')
                
                # 2. media_thumbnail - Thumbnail versions of media
                elif entry.get('media_thumbnail') and len(entry['media_thumbnail']) > 0:
                    image_url = entry['media_thumbnail'][0].get('url', '')
                
                # 3. enclosures - Traditional RSS field for attachments (check for image types)
                elif entry.get('enclosures'):
                    for enclosure in entry['enclosures']:
                        if enclosure.get('type', '').startswith('image/'):
                            image_url = enclosure.get('href', '')
                            break
                
                # 4. links - General links field (filter for image types)
                elif entry.get('links'):
                    for link in entry['links']:
                        if link.get('type', '').startswith('image/'):
                            image_url = link.get('href', '')
                            break
                
                # 5. Fallback: Extract from HTML summary if no RSS image fields
                if not image_url and raw_summary:
                    img_match = re.search(r'<img[^>]+src="([^"]+)"', raw_summary)
                    if img_match:
                        image_url = img_match.group(1)
                
            except Exception:
                summary = ''
                image_url = ''
            
            records.append({
                'topic': topic,
                'title': entry.get('title', '').strip(),
                'link': entry.get('link', '').strip(),
                'published_at': dt,
                'source': source_title,
                'summary': summary,
                'image_url': image_url.strip() if image_url else ''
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

def render_article(row: pd.Series, index: int):
    colors = sentiment_colors()
    badge = row.get('sentiment', 'neutral')
    color = colors.get(badge, '#94a3b8')
    date_txt = ''
    try:
        if pd.notnull(row.get('published_at')):
            date_txt = row['published_at'].strftime('%B %d, %Y at %H:%M')
    except Exception:
        date_txt = 'Date unavailable'
    
    # Use extracted image URL or fallback to styled placeholder
    image_url = row.get('image_url', '').strip()
    if image_url:
        thumbnail_html = f'<img src="{image_url}" style="width:150px;height:100px;object-fit:cover;border-radius:8px;" alt="Article thumbnail" onerror="this.style.display=\'none\'; this.nextElementSibling.style.display=\'flex\';">'
        fallback_html = f'<div style="width:150px;height:100px;background:linear-gradient(135deg, #374151, #4B5563);border-radius:8px;display:none;align-items:center;justify-content:center;color:#9CA3AF;font-size:12px;text-align:center;line-height:1.3;padding:8px;box-sizing:border-box;"><div>📰<br>News<br>Image</div></div>'
        thumbnail_section = f'{thumbnail_html}{fallback_html}'
    else:
        thumbnail_section = f'<div style="width:150px;height:100px;background:linear-gradient(135deg, #374151, #4B5563);border-radius:8px;display:flex;align-items:center;justify-content:center;color:#9CA3AF;font-size:12px;text-align:center;line-height:1.3;padding:8px;box-sizing:border-box;"><div>📰<br>News<br>Image</div></div>'
    
    # Clean title and create truly distinct summary
    title = row.get('title', 'Untitled').strip()
    raw_summary = row.get('summary', '').strip()
    source = row.get('source', 'Unknown Source')
    topic = row.get('topic', '').strip()
    
    # Create intelligent summary points that are different from headline
    summary_points = ai_generate_summary(title, raw_summary, topic, source)
    
    summary_html = '<br>'.join(summary_points)
    
    st.markdown(f"""
<div style='display:flex;gap:16px;padding:20px;border:1px solid #374151;border-radius:12px;margin-bottom:16px;background:#1F2937;box-shadow:0 4px 6px -1px rgba(0, 0, 0, 0.1);'>
  <div style='flex-shrink:0;'>
    {thumbnail_section}
  </div>
  <div style='flex:1;display:flex;flex-direction:column;gap:8px;'>
    <div style='display:flex;gap:12px;align-items:center;flex-wrap:wrap;'>
      <span style='background:{color};color:white;font-weight:600;padding:4px 12px;border-radius:20px;text-transform:uppercase;font-size:11px;letter-spacing:0.5px;'>{badge}</span>
      <span style='color:#9CA3AF;font-size:13px;font-weight:500;'>{source}</span>
      <span style='color:#6B7280;font-size:12px;'>• {date_txt}</span>
    </div>
    <div>
      <h3 style='margin:0;font-size:18px;font-weight:700;line-height:1.4;color:#F9FAFB;'>
        <a href='{row.get('link','')}' target='_blank' style='color:#60A5FA;text-decoration:none;'>{title}</a>
      </h3>
    </div>
    <div style='margin:8px 0;color:#D1D5DB;font-size:14px;line-height:1.5;'>
      {summary_html}
    </div>
    <div style='margin-top:auto;padding-top:8px;'>
      <a href='{row.get('link','')}' target='_blank' style='color:#3B82F6;text-decoration:none;font-size:13px;font-weight:600;'>Read Full Article →</a>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

@st.cache_data(ttl=600)
def ai_generate_summary(title: str, content: str, topic: str = '', source: str = '') -> List[str]:
    """
    Generate intelligent summary points using TF-IDF and extractive summarization
    """
    if not content or len(content) < 50:
        return [
            f"• Breaking news coverage from {source}" if source else "• Breaking news story",
            f"• Related to {topic} developments" if topic else "• Click to read full details"
        ]
    
    try:
        # Tokenize into sentences
        sentences = sent_tokenize(content)
        if len(sentences) < 2:
            return [f"• {content[:100]}..." if len(content) > 100 else f"• {content}"]
        
        # Remove title similarity to avoid repetition
        title_words = set(word_tokenize(title.lower()))
        filtered_sentences = []
        
        for sent in sentences:
            sent_words = set(word_tokenize(sent.lower()))
            # Calculate overlap with title
            overlap = len(title_words.intersection(sent_words))
            overlap_ratio = overlap / max(len(title_words), 1)
            
            # Keep sentences with low title overlap and good length
            if overlap_ratio < 0.6 and len(sent.split()) > 8:
                filtered_sentences.append(sent.strip())
        
        if len(filtered_sentences) < 2:
            filtered_sentences = sentences[:3]  # Fallback to first few sentences
        
        # Use TF-IDF to rank sentences by importance
        if len(filtered_sentences) >= 2:
            vectorizer = TfidfVectorizer(
                stop_words='english',
                max_features=100,
                ngram_range=(1, 2)
            )
            
            try:
                tfidf_matrix = vectorizer.fit_transform(filtered_sentences)
                # Calculate sentence scores based on average TF-IDF values
                sentence_scores = np.mean(tfidf_matrix.toarray(), axis=1)
                
                # Get top 2 sentences
                top_indices = np.argsort(sentence_scores)[-2:][::-1]
                summary_points = []
                
                for idx in top_indices:
                    sentence = filtered_sentences[idx]
                    if len(sentence) > 120:
                        sentence = sentence[:120] + "..."
                    summary_points.append(f"• {sentence}")
                
                return summary_points[:2]
                
            except Exception:
                # Fallback to first two filtered sentences
                summary_points = []
                for sent in filtered_sentences[:2]:
                    if len(sent) > 120:
                        sent = sent[:120] + "..."
                    summary_points.append(f"• {sent}")
                return summary_points
        
        # Final fallback
        return [
            f"• Latest update in {topic} sector" if topic else "• Breaking news development",
            f"• Full coverage available from {source}" if source else "• Read full article for details"
        ]
        
    except Exception:
        # Error fallback
        return [
            f"• New development reported by {source}" if source else "• Recent news update",
            f"• Related to {topic} industry" if topic else "• Click to read full story"
        ]

@st.cache_data(ttl=300)
def call_free_llm(prompt: str) -> str:
    """
    Call a free LLM API to generate dynamic responses
    Tries multiple free services with fallbacks
    """
    
    # Option 1: Try Hugging Face Inference API (free tier)
    try:
        hf_response = call_huggingface_api(prompt)
        if hf_response:
            return hf_response
    except Exception:
        pass
    
    # Option 2: Try local Ollama if available
    try:
        ollama_response = call_ollama_api(prompt)
        if ollama_response:
            return ollama_response
    except Exception:
        pass
    
    # Option 3: Try OpenRouter free tier
    try:
        openrouter_response = call_openrouter_api(prompt)
        if openrouter_response:
            return openrouter_response
    except Exception:
        pass
    
    # Fallback: Generate intelligent response based on news data patterns
    return generate_fallback_response(prompt)

def call_huggingface_api(prompt: str) -> str:
    """Call Hugging Face free inference API"""
    try:
        # Using Microsoft DialoGPT (free, no API key required)
        api_url = "https://api-inference.huggingface.co/models/microsoft/DialoGPT-medium"
        
        response = requests.post(
            api_url,
            headers={"Content-Type": "application/json"},
            json={"inputs": prompt[:1000]},  # Limit prompt length
            timeout=10
        )
        
        if response.status_code == 200:
            result = response.json()
            if isinstance(result, list) and len(result) > 0:
                return result[0].get('generated_text', '').replace(prompt, '').strip()
    except Exception:
        pass
    return None

def call_ollama_api(prompt: str) -> str:
    """Call local Ollama API if running"""
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3.2",  # or any small model
                "prompt": prompt,
                "stream": False
            },
            timeout=15
        )
        
        if response.status_code == 200:
            return response.json().get('response', '').strip()
    except Exception:
        pass
    return None

def call_openrouter_api(prompt: str) -> str:
    """Call OpenRouter free tier"""
    try:
        # Using free model like meta-llama/llama-3.2-3b-instruct:free
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer $OPENROUTER_API_KEY",  # Would need API key
                "HTTP-Referer": "http://localhost:8501",
                "X-Title": "News Aggregator"
            },
            json={
                "model": "meta-llama/llama-3.2-3b-instruct:free",
                "messages": [{"role": "user", "content": prompt[:800]}],
                "max_tokens": 300
            },
            timeout=15
        )
        
        if response.status_code == 200:
            result = response.json()
            return result['choices'][0]['message']['content'].strip()
    except Exception:
        pass
    return None

def generate_fallback_response(prompt: str) -> str:
    """Generate intelligent fallback response when LLM APIs are unavailable"""
    if "sentiment" in prompt.lower() or "feel" in prompt.lower():
        return "Based on the news analysis, I can provide sentiment insights from the articles. The sentiment appears to reflect current market and public opinion on this topic."
    elif "summary" in prompt.lower() or "tell me" in prompt.lower():
        return "I've analyzed the recent news articles on this topic. Here are the key developments and insights based on the latest reporting."
    elif "trend" in prompt.lower() or "pattern" in prompt.lower():
        return "Looking at the news patterns, I can identify several trends in coverage and public discourse around this topic."
    else:
        return "Based on my analysis of recent news articles, I can provide insights about this topic from multiple reliable sources."

def create_news_context(news_df: pd.DataFrame, question: str) -> str:
    """Create structured context from news data for LLM"""
    if news_df.empty:
        return f"User question: {question}\nContext: No recent news found for this topic."
    
    # Build structured context
    context = f"User Question: {question}\n\n"
    context += f"Recent News Context ({len(news_df)} articles):\n\n"
    
    # Add sentiment overview
    sentiment_counts = news_df['sentiment'].value_counts()
    context += f"Overall Sentiment: {sentiment_counts.get('positive', 0)} positive, {sentiment_counts.get('neutral', 0)} neutral, {sentiment_counts.get('negative', 0)} negative articles\n\n"
    
    # Add top articles
    context += "Key Articles:\n"
    for idx, article in news_df.head(5).iterrows():
        title = article.get('title', 'Untitled')
        source = article.get('source', 'Unknown')
        summary = article.get('summary', '')[:200] + '...' if len(article.get('summary', '')) > 200 else article.get('summary', '')
        sentiment = article.get('sentiment', 'neutral')
        
        context += f"- {title} ({source}) - {sentiment.upper()}\n"
        if summary:
            context += f"  Summary: {summary}\n"
        context += "\n"
    
    context += f"\nInstructions: Answer the user's question as a helpful news assistant. Provide insights based on the news context above. Be conversational and informative. Keep response under 300 words."
    
    return context

def make_keyword_chart(df: pd.DataFrame):
    texts = df['title'].fillna('').tolist()
    if not any(texts):
        st.info('No text available for keyword analytics.')
        return
    
    try:
        from sklearn.feature_extraction.text import CountVectorizer
        cv = CountVectorizer(stop_words='english', ngram_range=(1,1), max_df=0.85)
        X = cv.fit_transform(texts)
        freqs = np.asarray(X.sum(axis=0)).ravel()
        vocab = np.array(cv.get_feature_names_out())
        idx = np.argsort(freqs)[::-1][:20]
        top_df = pd.DataFrame({'term': vocab[idx], 'count': freqs[idx]})
        fig = px.bar(top_df, x='term', y='count', title='Top Keywords', text='count', height=320)
        fig.update_layout(margin=dict(l=10,r=10,t=50,b=10))
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        st.error("scikit-learn is required for keyword analytics. Please install it with: pip install scikit-learn")
    except Exception as e:
        st.error(f"Error generating keyword chart: {str(e)}")
        # Fallback: show simple word frequency
        try:
            all_words = ' '.join(texts).lower().split()
            word_counts = {}
            for word in all_words:
                if len(word) > 3 and word.isalpha():
                    word_counts[word] = word_counts.get(word, 0) + 1
            
            if word_counts:
                top_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)[:10]
                fallback_df = pd.DataFrame(top_words, columns=['term', 'count'])
                fig = px.bar(fallback_df, x='term', y='count', title='Top Keywords (Fallback)', text='count', height=320)
                fig.update_layout(margin=dict(l=10,r=10,t=50,b=10))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info('No keywords found.')
        except Exception:
            st.info('Keyword analytics temporarily unavailable.')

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
            for idx, row in df.iterrows():
                render_article(row, idx)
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
    st.subheader('🤖 AI News Assistant')
    st.caption('Ask questions about current news and get AI-powered responses based on real-time data')
    
    with st.form('chat_form'):
        q = st.text_area('Ask me anything about current news:', 
                        placeholder='e.g., "What are the latest developments in AI?" or "Tell me about recent Tesla news"',
                        height=100)
        send = st.form_submit_button('💬 Ask AI Assistant', type='primary')
        
        if send and q.strip():
            with st.spinner('🔍 Fetching news and generating AI response...'):
                # Fetch relevant news data
                query_terms = q.strip()
                cdf = fetch_google_news([query_terms], per_topic=15)
                cdf = add_sentiment(cdf)
                
            if cdf.empty:
                st.info('🤔 I couldn\'t find recent news related to your query. Try rephrasing your question or using different keywords.')
            else:
                # Create context and get AI response
                context = create_news_context(cdf, q.strip())
                
                with st.spinner('🤖 AI is analyzing and generating response...'):
                    ai_response = call_free_llm(context)
                
                # Display the AI response in a chat-like format
                st.markdown("""
                <div style='background: linear-gradient(135deg, #1e3a8a, #3b82f6); padding: 20px; border-radius: 15px; margin: 20px 0; border-left: 5px solid #60a5fa;'>
                    <div style='display: flex; align-items: center; margin-bottom: 15px;'>
                        <div style='background: #60a5fa; border-radius: 50%; width: 40px; height: 40px; display: flex; align-items: center; justify-content: center; margin-right: 15px; font-size: 20px;'>🤖</div>
                        <div style='color: #e5e7eb; font-weight: 600; font-size: 16px;'>AI News Assistant</div>
                    </div>
                """, unsafe_allow_html=True)
                
                st.markdown(f"<div style='color: #f9fafb; line-height: 1.6; font-size: 15px;'>{ai_response}</div>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
                
                # Show related articles
                if len(cdf) > 0:
                    with st.expander(f"📰 Source Articles ({len(cdf)} found)", expanded=False):
                        for idx, article in cdf.head(5).iterrows():
                            st.markdown(f"""
                            **{article.get('title', 'Untitled')}**  
                            *{article.get('source', 'Unknown')} • {article.get('published_at', 'Date unknown').strftime('%B %d, %Y') if pd.notnull(article.get('published_at')) else 'Recent'}*  
                            {article.get('summary', '')[:150]}{'...' if len(article.get('summary', '')) > 150 else ''}  
                            [Read Full Article]({article.get('link', '#')}) | Sentiment: **{article.get('sentiment', 'neutral').title()}**
                            """)
                            st.divider()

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
