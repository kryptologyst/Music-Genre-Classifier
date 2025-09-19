"""
Streamlit web application for music genre classification.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys
import tempfile
import sqlite3
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from feature_extractor import AudioFeatureExtractor
from data_manager import MockMusicDatabase, ModelPersistence
from models import EnsembleClassifier
import torch
from sklearn.preprocessing import LabelEncoder

# Page configuration
st.set_page_config(
    page_title="🎵 Music Genre Classifier",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .prediction-result {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 1rem;
        text-align: center;
        margin: 1rem 0;
    }
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 0.5rem;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


class MusicGenreApp:
    """Streamlit application for music genre classification."""
    
    def __init__(self):
        self.feature_extractor = AudioFeatureExtractor()
        self.db = MockMusicDatabase()
        self.model_persistence = ModelPersistence()
        
        # Initialize session state
        if 'models_loaded' not in st.session_state:
            st.session_state.models_loaded = False
        if 'predictions_history' not in st.session_state:
            st.session_state.predictions_history = []
        
        self.genres = ['blues', 'classical', 'country', 'disco', 'hiphop',
                      'jazz', 'metal', 'pop', 'reggae', 'rock']
        
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(self.genres)
    
    def load_models(self):
        """Load trained models."""
        try:
            # Try to load ensemble model
            self.ensemble_model = self.model_persistence.load_sklearn_model("ensemble_classifier")
            st.session_state.models_loaded = True
            return True
        except FileNotFoundError:
            st.warning("⚠️ No trained models found. Please train models first using main.py")
            return False
    
    def predict_genre(self, audio_file):
        """Predict genre for uploaded audio file."""
        try:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                tmp_file.write(audio_file.read())
                tmp_file_path = tmp_file.name
            
            # Extract features
            features = self.feature_extractor.extract_all_features(tmp_file_path)
            traditional_features = features['traditional_features'].reshape(1, -1)
            
            # Make prediction
            prediction = self.ensemble_model.predict(traditional_features)[0]
            probabilities = self.ensemble_model.predict_proba(traditional_features)[0]
            
            # Convert prediction back to genre name
            predicted_genre = self.label_encoder.inverse_transform([prediction])[0]
            confidence = np.max(probabilities)
            
            # Clean up temporary file
            os.unlink(tmp_file_path)
            
            return {
                'predicted_genre': predicted_genre,
                'confidence': confidence,
                'all_probabilities': dict(zip(self.label_encoder.classes_, probabilities))
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    def create_probability_chart(self, probabilities):
        """Create interactive probability chart."""
        genres = list(probabilities.keys())
        probs = list(probabilities.values())
        
        # Sort by probability
        sorted_data = sorted(zip(genres, probs), key=lambda x: x[1], reverse=True)
        genres_sorted, probs_sorted = zip(*sorted_data)
        
        fig = go.Figure(data=[
            go.Bar(
                x=list(genres_sorted),
                y=list(probs_sorted),
                marker_color=px.colors.qualitative.Set3[:len(genres_sorted)],
                text=[f'{p:.3f}' for p in probs_sorted],
                textposition='auto',
            )
        ])
        
        fig.update_layout(
            title="Genre Prediction Probabilities",
            xaxis_title="Music Genre",
            yaxis_title="Probability",
            height=400,
            showlegend=False
        )
        
        return fig
    
    def display_database_stats(self):
        """Display database statistics."""
        try:
            df = self.db.get_all_songs()
            
            if len(df) > 0:
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Total Songs", len(df))
                
                with col2:
                    st.metric("Unique Genres", df['genre'].nunique())
                
                with col3:
                    avg_duration = df['duration'].mean() if 'duration' in df.columns else 0
                    st.metric("Avg Duration (s)", f"{avg_duration:.1f}")
                
                # Genre distribution
                genre_counts = df['genre'].value_counts()
                fig = px.pie(
                    values=genre_counts.values,
                    names=genre_counts.index,
                    title="Genre Distribution in Database"
                )
                st.plotly_chart(fig, use_container_width=True)
                
            else:
                st.info("No data in database. Create mock data to see statistics.")
                
        except Exception as e:
            st.error(f"Error loading database stats: {str(e)}")
    
    def display_predictions_history(self):
        """Display prediction history."""
        if st.session_state.predictions_history:
            df = pd.DataFrame(st.session_state.predictions_history)
            
            st.subheader("📊 Prediction History")
            
            # Summary metrics
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Predictions", len(df))
            
            with col2:
                avg_confidence = df['confidence'].mean()
                st.metric("Avg Confidence", f"{avg_confidence:.3f}")
            
            with col3:
                most_common = df['predicted_genre'].mode().iloc[0] if len(df) > 0 else "N/A"
                st.metric("Most Predicted", most_common)
            
            # Predictions over time
            fig = px.line(
                df, 
                x='timestamp', 
                y='confidence',
                color='predicted_genre',
                title="Prediction Confidence Over Time"
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Show recent predictions table
            st.subheader("Recent Predictions")
            recent_df = df.tail(10)[['filename', 'predicted_genre', 'confidence', 'timestamp']]
            st.dataframe(recent_df, use_container_width=True)
            
        else:
            st.info("No predictions made yet. Upload an audio file to start!")
    
    def run(self):
        """Run the Streamlit application."""
        # Header
        st.markdown('<h1 class="main-header">🎵 Music Genre Classifier</h1>', unsafe_allow_html=True)
        st.markdown("Upload an audio file to predict its music genre using advanced ML models!")
        
        # Sidebar
        with st.sidebar:
            st.header("🎛️ Controls")
            
            # Model loading
            if st.button("🔄 Load Models"):
                with st.spinner("Loading models..."):
                    if self.load_models():
                        st.success("✅ Models loaded successfully!")
                    else:
                        st.error("❌ Failed to load models")
            
            # Database operations
            st.header("🗄️ Database")
            
            if st.button("📊 Create Mock Data"):
                with st.spinner("Creating mock data..."):
                    self.db.create_mock_data(20)
                    st.success("✅ Mock data created!")
            
            if st.button("🧹 Clear History"):
                st.session_state.predictions_history = []
                st.success("✅ History cleared!")
        
        # Main content
        tab1, tab2, tab3, tab4 = st.tabs(["🎵 Predict", "📊 Statistics", "📈 History", "ℹ️ About"])
        
        with tab1:
            st.header("Upload Audio File")
            
            # File uploader
            uploaded_file = st.file_uploader(
                "Choose an audio file",
                type=['wav', 'mp3', 'flac', 'm4a'],
                help="Upload an audio file to classify its genre"
            )
            
            if uploaded_file is not None:
                st.audio(uploaded_file, format='audio/wav')
                
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    if st.button("🎯 Predict Genre", type="primary"):
                        if not st.session_state.models_loaded:
                            if not self.load_models():
                                st.stop()
                        
                        with st.spinner("Analyzing audio..."):
                            result = self.predict_genre(uploaded_file)
                        
                        if 'error' in result:
                            st.error(f"❌ Error: {result['error']}")
                        else:
                            # Display prediction result
                            st.markdown(f"""
                            <div class="prediction-result">
                                <h2>🎵 Predicted Genre: {result['predicted_genre'].upper()}</h2>
                                <h3>Confidence: {result['confidence']:.3f}</h3>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Add to history
                            st.session_state.predictions_history.append({
                                'filename': uploaded_file.name,
                                'predicted_genre': result['predicted_genre'],
                                'confidence': result['confidence'],
                                'timestamp': datetime.now()
                            })
                            
                            # Show probability chart
                            fig = self.create_probability_chart(result['all_probabilities'])
                            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            st.header("📊 Database Statistics")
            self.display_database_stats()
        
        with tab3:
            st.header("📈 Prediction History")
            self.display_predictions_history()
        
        with tab4:
            st.header("ℹ️ About This Application")
            
            st.markdown("""
            ### 🎵 Music Genre Classifier
            
            This application uses advanced machine learning techniques to classify music genres from audio files.
            
            **Features:**
            - **Deep Learning Models**: CNN architectures for audio classification
            - **Traditional ML**: Ensemble of Random Forest, SVM, and other classifiers
            - **Feature Extraction**: MFCC, Chroma, Spectral features using LibROSA
            - **Interactive UI**: Real-time predictions with confidence scores
            - **Database Integration**: SQLite database for storing songs and predictions
            
            **Supported Genres:**
            - Blues, Classical, Country, Disco, Hip-hop
            - Jazz, Metal, Pop, Reggae, Rock
            
            **Technical Stack:**
            - **Frontend**: Streamlit with Plotly visualizations
            - **Backend**: PyTorch, scikit-learn, LibROSA
            - **Database**: SQLite with mock data generation
            - **Audio Processing**: Advanced feature extraction and augmentation
            
            **Usage:**
            1. Load the trained models using the sidebar
            2. Upload an audio file (WAV, MP3, FLAC, M4A)
            3. Click "Predict Genre" to get classification results
            4. View detailed probability scores and prediction history
            
            **Model Performance:**
            The ensemble model combines multiple algorithms for robust predictions:
            - Random Forest Classifier
            - Gradient Boosting Classifier  
            - Support Vector Machine
            - Logistic Regression
            
            Deep learning models include 1D and 2D CNNs for different feature types.
            """)
            
            # Model architecture diagram
            st.subheader("🏗️ Architecture Overview")
            
            architecture_data = {
                'Component': ['Audio Input', 'Feature Extraction', 'Traditional ML', 'Deep Learning', 'Ensemble', 'Prediction'],
                'Description': [
                    'WAV/MP3 audio files',
                    'MFCC, Chroma, Spectral features',
                    'Random Forest, SVM, etc.',
                    '1D/2D CNN models',
                    'Voting classifier',
                    'Genre + Confidence'
                ],
                'Technology': [
                    'LibROSA',
                    'NumPy, SciPy',
                    'scikit-learn',
                    'PyTorch',
                    'Custom ensemble',
                    'Streamlit UI'
                ]
            }
            
            st.dataframe(pd.DataFrame(architecture_data), use_container_width=True)


def main():
    """Main function to run the Streamlit app."""
    app = MusicGenreApp()
    app.run()


if __name__ == "__main__":
    main()
