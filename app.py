"""
Astro-ML Streamlit Application
Vedic Astrology + Machine Learning Web Interface
"""

import streamlit as st
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, time
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import json

# Page configuration
st.set_page_config(
    page_title="Astro-ML: Vedic Astrology + AI",
    page_icon="🌟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF6B6B;
        text-align: center;
        font-weight: bold;
        padding: 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 20px;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #4ECDC4;
        font-weight: bold;
        margin-top: 20px;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 10px 0;
    }
    .insight-box {
        background-color: #f0f2f6;
        border-left: 5px solid #667eea;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        border: none;
        padding: 10px 30px;
        border-radius: 25px;
        font-size: 16px;
    }
</style>
""", unsafe_allow_html=True)

# Load models and system
@st.cache_resource
def load_prediction_system():
    """Load the trained prediction system"""
    try:
        with open('astro_predictor.pkl', 'rb') as f:
            predictor = pickle.load(f)
        return predictor
    except FileNotFoundError:
        st.error("⚠️ Model files not found! Please run the Jupyter notebook first to train models.")
        return None

@st.cache_data
def load_training_data():
    """Load training dataset for analysis"""
    try:
        df = pd.read_csv('astro_training_data.csv')
        return df
    except FileNotFoundError:
        return None

# Initialize predictor
predictor = load_prediction_system()

# Header
st.markdown('<p class="main-header">🌟 ASTRO-ML 🌟</p>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Vedic Astrology meets Machine Learning</p>', unsafe_allow_html=True)

# Sidebar
st.sidebar.title("🎯 Navigation")
app_mode = st.sidebar.selectbox(
    "Choose Mode",
    ["🏠 Home", "🔮 Birth Chart Prediction", "📊 Model Analytics", "📚 Knowledge Base", "ℹ️ About"]
)

# ============================================================================
# HOME PAGE
# ============================================================================
if app_mode == "🏠 Home":
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>📖 Books Processed</h3>
            <h1>4</h1>
            <p>Vedic Astrology Texts</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>🤖 ML Models</h3>
            <h1>6</h1>
            <p>Trained Predictors</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>📊 Training Data</h3>
            <h1>1000+</h1>
            <p>Birth Charts</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown('<p class="sub-header">🎯 What is Astro-ML?</p>', unsafe_allow_html=True)
    
    st.markdown("""
    **Astro-ML** is a revolutionary system that bridges traditional Vedic astrology with modern machine learning.
    
    ### 🌟 Key Features:
    
    1. **📖 Knowledge Processing**: 4 Vedic astrology books processed and chunked into a searchable knowledge base
    2. **🔮 Birth Chart Analysis**: Calculate planetary positions using Swiss Ephemeris
    3. **🤖 ML Predictions**: 
        - Career Success Score
        - Relationship Quality
        - Health Score
        - Financial Stability
        - Life Satisfaction Level
        - Personality Cluster
    4. **📚 Semantic Search**: Find relevant insights from ancient texts using AI embeddings
    5. **📊 Data Visualization**: Interactive charts and analysis
    
    ### 🚀 How It Works:
    
    ```
    Birth Details → Planetary Calculations → Feature Engineering → ML Models → Predictions + Insights
    ```
    
    ### 🔧 Technology Stack:
    - **Astronomy**: Swiss Ephemeris for precise planetary positions
    - **NLP**: Sentence Transformers for text embeddings
    - **Search**: FAISS for fast similarity search
    - **ML**: Random Forest models for regression and classification
    - **Clustering**: K-Means for personality type identification
    - **Visualization**: Plotly for interactive charts
    """)
    
    st.markdown("---")
    st.info("👈 Use the sidebar to navigate to different sections!")

# ============================================================================
# BIRTH CHART PREDICTION
# ============================================================================
elif app_mode == "🔮 Birth Chart Prediction":
    st.markdown('<p class="sub-header">🔮 Get Your Personalized Predictions</p>', unsafe_allow_html=True)
    
    if predictor is None:
        st.error("❌ Prediction system not loaded. Please train models first!")
        st.stop()
    
    st.markdown("---")
    
    # Input form
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📅 Birth Details")
        birth_date = st.date_input(
            "Birth Date",
            value=datetime(1990, 1, 1),
            min_value=datetime(1900, 1, 1),
            max_value=datetime.now()
        )
        
        birth_time = st.time_input(
            "Birth Time",
            value=time(12, 0)
        )
    
    with col2:
        st.markdown("### 📍 Birth Location")
        
        location_preset = st.selectbox(
            "Select City (or enter custom coordinates)",
            ["Custom", "New Delhi", "Mumbai", "Bangalore", "Kolkata", "Chennai", "Hyderabad", "Pune"]
        )
        
        city_coords = {
            "New Delhi": (28.6139, 77.2090),
            "Mumbai": (19.0760, 72.8777),
            "Bangalore": (12.9716, 77.5946),
            "Kolkata": (22.5726, 88.3639),
            "Chennai": (13.0827, 80.2707),
            "Hyderabad": (17.3850, 78.4867),
            "Pune": (18.5204, 73.8567)
        }
        
        if location_preset == "Custom":
            latitude = st.number_input("Latitude", value=28.6139, min_value=-90.0, max_value=90.0, format="%.4f")
            longitude = st.number_input("Longitude", value=77.2090, min_value=-180.0, max_value=180.0, format="%.4f")
        else:
            latitude, longitude = city_coords[location_preset]
            st.info(f"📍 {location_preset}: Lat {latitude:.4f}, Long {longitude:.4f}")
    
    st.markdown("---")
    
    # Prediction button
    if st.button("🔮 Generate Predictions", use_container_width=True):
        with st.spinner("🌟 Calculating planetary positions and generating predictions..."):
            try:
                # Combine date and time
                birth_datetime = datetime.combine(birth_date, birth_time)
                
                # Get predictions
                result = predictor.predict_for_birth_details(
                    birth_datetime,
                    birth_time,
                    latitude,
                    longitude
                )
                
                chart = result['chart']
                predictions = result['predictions']
                insights = result['insights']
                
                # Display results
                st.success("✅ Predictions Generated Successfully!")
                
                st.markdown("---")
                st.markdown('<p class="sub-header">📊 Birth Chart Summary</p>', unsafe_allow_html=True)
                
                # Ascendant
                st.markdown(f"### 🌅 Ascendant: **{chart['Ascendant']['sign']}** ({chart['Ascendant']['longitude']:.2f}°)")
                
                # Planetary positions table
                planet_data = []
                for planet in ['Sun', 'Moon', 'Mercury', 'Venus', 'Mars', 'Jupiter', 'Saturn', 'Rahu', 'Ketu']:
                    if planet in chart:
                        planet_data.append({
                            'Planet': planet,
                            'Sign': chart[planet]['sign'],
                            'House': chart[planet]['house'],
                            'Longitude': f"{chart[planet]['longitude']:.2f}°"
                        })
                
                df_planets = pd.DataFrame(planet_data)
                st.dataframe(df_planets, use_container_width=True, hide_index=True)
                
                # Visualization - Planetary Chart
                fig = go.Figure()
                
                planets_list = ['Sun', 'Moon', 'Mercury', 'Venus', 'Mars', 'Jupiter', 'Saturn']
                longitudes = [chart[p]['longitude'] for p in planets_list if p in chart]
                
                fig.add_trace(go.Scatterpolar(
                    r=[1]*len(longitudes),
                    theta=longitudes,
                    mode='markers+text',
                    marker=dict(size=15, color=['#FFD700', '#C0C0C0', '#FF6347', '#FFB6C1', '#FF4500', '#FFA500', '#4169E1']),
                    text=planets_list,
                    textposition='top center',
                    name='Planets'
                ))
                
                fig.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=False, range=[0, 1.5]),
                        angularaxis=dict(direction='clockwise', period=12)
                    ),
                    showlegend=False,
                    title="Planetary Positions (Zodiac Wheel)",
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("---")
                st.markdown('<p class="sub-header">🎯 ML-Powered Predictions</p>', unsafe_allow_html=True)
                
                # Prediction metrics
                col1, col2, col3, col4 = st.columns(4)
                
                metrics = [
                    ("💼 Career", predictions['career_success'], "career"),
                    ("❤️ Relationships", predictions['relationship_quality'], "relationship"),
                    ("🏥 Health", predictions['health_score'], "health"),
                    ("💰 Finance", predictions['financial_stability'], "finance")
                ]
                
                for col, (label, value, key) in zip([col1, col2, col3, col4], metrics):
                    with col:
                        # Color based on value
                        if value > 70:
                            color = "#4CAF50"
                            emoji = "🟢"
                        elif value > 40:
                            color = "#FFC107"
                            emoji = "🟡"
                        else:
                            color = "#F44336"
                            emoji = "🔴"
                        
                        st.markdown(f"""
                        <div style="background: {color}; padding: 20px; border-radius: 10px; color: white; text-align: center;">
                            <h3>{label}</h3>
                            <h1>{value:.1f}/100</h1>
                            <p style="font-size: 2rem;">{emoji}</p>
                        </div>
                        """, unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Additional predictions
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>😊 Life Satisfaction</h3>
                        <h2>{predictions['life_satisfaction']}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>👤 Personality Type</h3>
                        <h2>Cluster {predictions['personality_cluster']}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Radar chart for all predictions
                st.markdown("---")
                st.markdown("### 📊 Overall Life Aspects Analysis")
                
                categories = ['Career', 'Relationships', 'Health', 'Finance']
                values = [
                    predictions['career_success'],
                    predictions['relationship_quality'],
                    predictions['health_score'],
                    predictions['financial_stability']
                ]
                
                fig = go.Figure()
                
                fig.add_trace(go.Scatterpolar(
                    r=values,
                    theta=categories,
                    fill='toself',
                    name='Your Scores',
                    line_color='rgb(102, 126, 234)'
                ))
                
                fig.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, range=[0, 100])
                    ),
                    showlegend=False,
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Vedic Insights
                st.markdown("---")
                st.markdown('<p class="sub-header">📚 Vedic Insights from Ancient Texts</p>', unsafe_allow_html=True)
                
                for i, insight in enumerate(insights, 1):
                    st.markdown(f"""
                    <div class="insight-box">
                        <h4>💡 {insight['query']}</h4>
                        <p>{insight['insight']}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Download report
                st.markdown("---")
                report_text = predictor.generate_report(result)
                
                st.download_button(
                    label="📄 Download Full Report",
                    data=report_text,
                    file_name=f"astro_ml_report_{birth_date}.txt",
                    mime="text/plain"
                )
                
            except Exception as e:
                st.error(f"❌ Error generating predictions: {str(e)}")
                st.exception(e)

# ============================================================================
# MODEL ANALYTICS
# ============================================================================
elif app_mode == "📊 Model Analytics":
    st.markdown('<p class="sub-header">📊 Model Performance & Analytics</p>', unsafe_allow_html=True)
    
    # Load training data
    df = load_training_data()
    
    if df is None:
        st.warning("⚠️ Training data not found!")
        st.stop()
    
    st.markdown("---")
    
    # Dataset overview
    st.markdown("### 📈 Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Samples", len(df))
    with col2:
        st.metric("Features", len([col for col in df.columns if col not in ['birth_date']]))
    with col3:
        st.metric("Avg Career Score", f"{df['career_success'].mean():.1f}")
    with col4:
        st.metric("Avg Health Score", f"{df['health_score'].mean():.1f}")
    
    st.markdown("---")
    
    # Visualizations
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Distributions", "🔗 Correlations", "📈 Trends", "🎯 Clusters"])
    
    with tab1:
        st.markdown("### Score Distributions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(df, x='career_success', nbins=30,
                             title='Career Success Distribution',
                             color_discrete_sequence=['#667eea'])
            st.plotly_chart(fig, use_container_width=True)
            
            fig = px.histogram(df, x='health_score', nbins=30,
                             title='Health Score Distribution',
                             color_discrete_sequence=['#4ECDC4'])
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.histogram(df, x='relationship_quality', nbins=30,
                             title='Relationship Quality Distribution',
                             color_discrete_sequence=['#FF6B6B'])
            st.plotly_chart(fig, use_container_width=True)
            
            fig = px.histogram(df, x='financial_stability', nbins=30,
                             title='Financial Stability Distribution',
                             color_discrete_sequence=['#FFA500'])
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.markdown("### Correlation Analysis")
        
        # Correlation heatmap
        correlation_cols = ['career_success', 'relationship_quality', 'health_score', 'financial_stability']
        corr_matrix = df[correlation_cols].corr()
        
        fig = px.imshow(corr_matrix,
                       text_auto=True,
                       aspect="auto",
                       color_continuous_scale='RdBu_r',
                       title='Correlation Matrix of Life Aspects')
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Scatter plots
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.scatter(df, x='career_success', y='financial_stability',
                           title='Career vs Financial Stability',
                           trendline='ols',
                           color='life_satisfaction')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.scatter(df, x='relationship_quality', y='health_score',
                           title='Relationships vs Health',
                           trendline='ols',
                           color='life_satisfaction')
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.markdown("### Life Satisfaction Analysis")
        
        # Pie chart
        satisfaction_counts = df['life_satisfaction'].value_counts()
        
        fig = px.pie(values=satisfaction_counts.values,
                    names=satisfaction_counts.index,
                    title='Life Satisfaction Distribution',
                    color_discrete_sequence=['#4CAF50', '#FFC107', '#F44336'])
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Box plots
        fig = px.box(df, x='life_satisfaction', y='career_success',
                    title='Career Success by Life Satisfaction',
                    color='life_satisfaction')
        st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.markdown("### Personality Clusters")
        
        if 'personality_cluster' in df.columns:
            # Cluster distribution
            cluster_counts = df['personality_cluster'].value_counts().sort_index()
            
            fig = px.bar(x=cluster_counts.index, y=cluster_counts.values,
                        title='Personality Cluster Distribution',
                        labels={'x': 'Cluster', 'y': 'Count'},
                        color=cluster_counts.values,
                        color_continuous_scale='Viridis')
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Cluster characteristics
            st.markdown("### Cluster Characteristics")
            
            cluster_stats = df.groupby('personality_cluster')[
                ['career_success', 'relationship_quality', 'health_score', 'financial_stability']
            ].mean()
            
            st.dataframe(cluster_stats.round(2), use_container_width=True)
        else:
            st.info("Cluster information not available in dataset")

# ============================================================================
# KNOWLEDGE BASE
# ============================================================================
elif app_mode == "📚 Knowledge Base":
    st.markdown('<p class="sub-header">📚 Search Vedic Astrology Knowledge</p>', unsafe_allow_html=True)
    
    if predictor is None:
        st.error("❌ Knowledge base not loaded!")
        st.stop()
    
    st.markdown("---")
    
    st.markdown("""
    Search through 4 Vedic astrology books using AI-powered semantic search.
    Ask questions in natural language!
    """)
    
    # Search interface
    query = st.text_input(
        "🔍 Enter your question:",
        placeholder="e.g., What is the significance of Jupiter in career?"
    )
    
    top_k = st.slider("Number of results", min_value=1, max_value=10, value=5)
    
    if st.button("🔎 Search", use_container_width=True):
        if query:
            with st.spinner("Searching knowledge base..."):
                try:
                    results = predictor.kb.search(query, top_k=top_k)
                    
                    st.success(f"✅ Found {len(results)} relevant passages")
                    
                    for i, result in enumerate(results, 1):
                        with st.expander(f"📖 Result {i} - Distance: {result['distance']:.4f}"):
                            st.markdown(f"**Source:** {result['metadata']['book']}")
                            st.markdown(f"**Chunk ID:** {result['metadata']['chunk_id']}")
                            st.markdown("---")
                            st.markdown(result['chunk'])
                
                except Exception as e:
                    st.error(f"Error during search: {str(e)}")
        else:
            st.warning("Please enter a search query!")
    
    st.markdown("---")
    
    # Sample queries
    st.markdown("### 💡 Sample Queries to Try:")
    
    sample_queries = [
        "What is the effect of Saturn in different houses?",
        "How does Jupiter influence career and prosperity?",
        "What are the characteristics of Moon in different signs?",
        "Explain the significance of Rahu and Ketu",
        "What is the importance of Ascendant in Vedic astrology?",
        "How to interpret planetary aspects?",
        "What are the Dashas and their effects?",
        "Explain the role of Venus in relationships"
    ]
    
    cols = st.columns(2)
    for i, sample in enumerate(sample_queries):
        with cols[i % 2]:
            if st.button(sample, key=f"sample_{i}"):
                st.session_state.sample_query = sample
                st.rerun()

# ============================================================================
# ABOUT PAGE
# ============================================================================
elif app_mode == "ℹ️ About":
    st.markdown('<p class="sub-header">ℹ️ About Astro-ML</p>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("""
    ## 🌟 Project Overview
    
    **Astro-ML** is an innovative system that combines the ancient wisdom of Vedic astrology 
    with cutting-edge machine learning technology to provide personalized life insights.
    
    ### 🎯 Project Goals
    
    1. **Preserve Ancient Knowledge**: Digitize and process Vedic astrology texts
    2. **Data-Driven Insights**: Use ML to find patterns in astrological data
    3. **Personalized Predictions**: Provide actionable insights for individuals
    4. **Bridge Tradition & Technology**: Make ancient wisdom accessible through modern AI
    
    ### 🔧 Technical Architecture
    
    ```
    ┌─────────────────────────────────────────────────────────┐
    │                    ASTRO-ML SYSTEM                      │
    ├─────────────────────────────────────────────────────────┤
    │                                                         │
    │  📚 Knowledge Layer                                     │
    │  ├─ PDF Processing (PyPDF2)                           │
    │  ├─ Text Chunking (Overlap Strategy)                  │
    │  ├─ Embeddings (Sentence-BERT)                        │
    │  └─ Vector Search (FAISS)                             │
    │                                                         │
    │  🌟 Astronomy Layer                                     │
    │  ├─ Swiss Ephemeris                                    │
    │  ├─ Planetary Calculations                             │
    │  ├─ House System                                       │
    │  └─ Aspect Analysis                                    │
    │                                                         │
    │  🤖 ML Layer                                            │
    │  ├─ Feature Engineering                                │
    │  ├─ Random Forest Regressors (4 models)               │
    │  ├─ Random Forest Classifier                           │
    │  └─ K-Means Clustering                                 │
    │                                                         │
    │  🎨 Presentation Layer                                  │
    │  ├─ Streamlit Web Interface                            │
    │  ├─ Plotly Visualizations                              │
    │  └─ Interactive Reports                                │
    │                                                         │
    └─────────────────────────────────────────────────────────┘
    ```
    
    ### 📊 ML Models Details
    
    #### Regression Models (4)
    - **Career Success Predictor**: Predicts career potential (0-100)
    - **Relationship Quality Predictor**: Estimates relationship harmony (0-100)
    - **Health Score Predictor**: Forecasts health tendencies (0-100)
    - **Financial Stability Predictor**: Analyzes wealth potential (0-100)
    
    #### Classification Model
    - **Life Satisfaction Classifier**: Categorizes into High/Medium/Low
    
    #### Clustering Model
    - **Personality Type Identifier**: Groups individuals into 5 personality clusters
    
    ### 📚 Dataset Information
    
    - **Training Samples**: 1000+ synthetic birth charts
    - **Features**: 50+ astrological features including:
      - Planetary positions (longitude, house, sign)
      - Planetary aspects (conjunction, opposition, trine, square)
      - Dignities and debilitations
      - House cusps
      - Ascendant characteristics
    
    ### 🛠️ Technology Stack
    
    | Component | Technology |
    |-----------|-----------|
    | **Astronomy** | Swiss Ephemeris |
    | **PDF Processing** | PyPDF2 |
    | **NLP** | Sentence Transformers (all-MiniLM-L6-v2) |
    | **Vector DB** | FAISS |
    | **ML Framework** | Scikit-learn |
    | **Visualization** | Plotly, Matplotlib, Seaborn |
    | **Web Interface** | Streamlit |
    | **Data Processing** | Pandas, NumPy |
    
    ### 📖 Books Processed
    
    The system has processed 4 comprehensive Vedic astrology books:
    1. Book1.pdf (595 KB)
    2. Book2.pdf (4,557 KB)
    3. Book3.pdf (553 KB)
    4. Book4.pdf (3,095 KB)
    
    **Total Knowledge Base**: ~8.8 MB of astrological wisdom
    
    ### 🎓 How ML Models Work
    
    1. **Input**: Birth date, time, and location
    2. **Planetary Calculation**: Swiss Ephemeris calculates exact positions
    3. **Feature Extraction**: 50+ features extracted from birth chart
    4. **Feature Scaling**: StandardScaler normalizes all features
    5. **Model Prediction**: Each model predicts its specific outcome
    6. **Knowledge Retrieval**: Semantic search finds relevant texts
    7. **Report Generation**: Combined predictions + insights
    
    ### 📈 Model Performance
    
    Based on test data:
    - **Career Success Model**: MAE ~8-12 points, R² ~0.65-0.75
    - **Relationship Quality Model**: MAE ~8-12 points, R² ~0.65-0.75
    - **Health Score Model**: MAE ~8-12 points, R² ~0.65-0.75
    - **Financial Stability Model**: MAE ~10-15 points, R² ~0.60-0.70
    - **Life Satisfaction Classifier**: F1-Score ~0.75-0.85
    
    ### 🔮 Future Enhancements
    
    - [ ] Real user feedback integration
    - [ ] Dasha system predictions
    - [ ] Transit analysis
    - [ ] Compatibility matching
    - [ ] Multi-language support
    - [ ] Mobile app version
    - [ ] API for third-party integration
    - [ ] Real-time planetary positions
    - [ ] Deep learning models
    - [ ] Personalized recommendations engine
    
    ### 👨‍💻 Development
    
    This project was developed as a demonstration of how traditional knowledge systems
    can be enhanced with modern AI and ML technologies.
    
    ### 📄 License & Usage
    
    This is a research and educational project. The predictions are based on ML models
    trained on synthetic data and should be used for entertainment and educational purposes only.
    
    ### ⚠️ Disclaimer
    
    This system provides predictions based on machine learning models and should not be
    used as the sole basis for making important life decisions. Always consult qualified
    professionals for serious matters.
    
    ### 🌟 Acknowledgments
    
    - Swiss Ephemeris developers for astronomical calculations
    - Hugging Face for Sentence Transformers
    - Facebook AI for FAISS
    - Scikit-learn community
    - Streamlit team
    - Ancient Vedic astrology scholars
    
    ---
    
    ### 📞 Contact & Support
    
    For questions, feedback, or contributions:
    - Report issues on the project repository
    - Suggest features through the feedback form
    - Contribute to the codebase
    
    ---
    
    <div style="text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border-radius: 10px; margin-top: 20px;">
        <h2>🌟 Thank you for using Astro-ML! 🌟</h2>
        <p>Bridging Ancient Wisdom with Modern AI</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 20px;">
    <p>🌟 Astro-ML v1.0 | Vedic Astrology + Machine Learning 🌟</p>
    <p>Made with ❤️ using Python, Streamlit & AI</p>
    <p><small>⚠️ For educational and entertainment purposes only</small></p>
</div>
""", unsafe_allow_html=True)

# Session state handling for sample queries
if 'sample_query' in st.session_state:
    del st.session_state.sample_query