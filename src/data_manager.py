"""
Data management and mock database for music genre classification.
"""

import os
import json
import sqlite3
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import random
from datetime import datetime
import pickle


class MockMusicDatabase:
    """Mock database for music genre classification with sample data."""
    
    def __init__(self, db_path: str = "music_genres.db"):
        self.db_path = db_path
        self.genres = [
            'blues', 'classical', 'country', 'disco', 'hiphop',
            'jazz', 'metal', 'pop', 'reggae', 'rock'
        ]
        self.init_database()
        
    def init_database(self):
        """Initialize SQLite database with tables."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create tables
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS songs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT UNIQUE NOT NULL,
                genre TEXT NOT NULL,
                duration REAL,
                tempo REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS features (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                song_id INTEGER,
                feature_vector TEXT,
                mel_spectrogram_path TEXT,
                FOREIGN KEY (song_id) REFERENCES songs (id)
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                song_id INTEGER,
                predicted_genre TEXT,
                confidence REAL,
                model_used TEXT,
                prediction_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (song_id) REFERENCES songs (id)
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def add_song(self, filename: str, genre: str, duration: float = None, tempo: float = None):
        """Add a song to the database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                INSERT INTO songs (filename, genre, duration, tempo)
                VALUES (?, ?, ?, ?)
            ''', (filename, genre, duration, tempo))
            song_id = cursor.lastrowid
            conn.commit()
            return song_id
        except sqlite3.IntegrityError:
            print(f"Song {filename} already exists in database")
            return None
        finally:
            conn.close()
    
    def add_features(self, song_id: int, feature_vector: np.ndarray, mel_spec_path: str = None):
        """Add features for a song."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Convert numpy array to JSON string
        feature_json = json.dumps(feature_vector.tolist())
        
        cursor.execute('''
            INSERT INTO features (song_id, feature_vector, mel_spectrogram_path)
            VALUES (?, ?, ?)
        ''', (song_id, feature_json, mel_spec_path))
        
        conn.commit()
        conn.close()
    
    def add_prediction(self, song_id: int, predicted_genre: str, confidence: float, model_used: str):
        """Add a prediction result."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO predictions (song_id, predicted_genre, confidence, model_used)
            VALUES (?, ?, ?, ?)
        ''', (song_id, predicted_genre, confidence, model_used))
        
        conn.commit()
        conn.close()
    
    def get_songs_by_genre(self, genre: str) -> List[Dict]:
        """Get all songs of a specific genre."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM songs WHERE genre = ?
        ''', (genre,))
        
        songs = []
        for row in cursor.fetchall():
            songs.append({
                'id': row[0],
                'filename': row[1],
                'genre': row[2],
                'duration': row[3],
                'tempo': row[4],
                'created_at': row[5]
            })
        
        conn.close()
        return songs
    
    def get_all_songs(self) -> pd.DataFrame:
        """Get all songs as a DataFrame."""
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query("SELECT * FROM songs", conn)
        conn.close()
        return df
    
    def get_features(self, song_id: int) -> Optional[np.ndarray]:
        """Get features for a specific song."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT feature_vector FROM features WHERE song_id = ?
        ''', (song_id,))
        
        result = cursor.fetchone()
        conn.close()
        
        if result:
            return np.array(json.loads(result[0]))
        return None
    
    def create_mock_data(self, num_songs_per_genre: int = 10):
        """Create mock data for testing."""
        print("Creating mock data...")
        
        for genre in self.genres:
            for i in range(num_songs_per_genre):
                filename = f"{genre}_{i:03d}.wav"
                duration = random.uniform(180, 300)  # 3-5 minutes
                tempo = random.uniform(60, 180)      # 60-180 BPM
                
                song_id = self.add_song(filename, genre, duration, tempo)
                
                if song_id:
                    # Create mock features (57 features total)
                    mock_features = np.random.randn(57)
                    self.add_features(song_id, mock_features)
        
        print(f"Created mock data: {num_songs_per_genre} songs per genre")


class DatasetManager:
    """Manage datasets for training and evaluation."""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        self.train_dir = self.data_dir / "train"
        self.test_dir = self.data_dir / "test"
        self.features_dir = self.data_dir / "features"
        
        for dir_path in [self.train_dir, self.test_dir, self.features_dir]:
            dir_path.mkdir(exist_ok=True)
    
    def save_features(self, features: Dict, filename: str):
        """Save extracted features to disk."""
        filepath = self.features_dir / f"{filename}.pkl"
        with open(filepath, 'wb') as f:
            pickle.dump(features, f)
    
    def load_features(self, filename: str) -> Optional[Dict]:
        """Load features from disk."""
        filepath = self.features_dir / f"{filename}.pkl"
        if filepath.exists():
            with open(filepath, 'rb') as f:
                return pickle.load(f)
        return None
    
    def create_dataset_split(self, test_size: float = 0.2, val_size: float = 0.1):
        """Create train/validation/test splits."""
        # This would be implemented based on actual audio files
        # For now, we'll work with the mock database
        pass
    
    def get_genre_distribution(self, db: MockMusicDatabase) -> Dict[str, int]:
        """Get distribution of genres in the dataset."""
        df = db.get_all_songs()
        return df['genre'].value_counts().to_dict()


class AudioDataLoader:
    """Data loader for audio files and features."""
    
    def __init__(self, batch_size: int = 32, shuffle: bool = True):
        self.batch_size = batch_size
        self.shuffle = shuffle
    
    def load_traditional_features(self, db: MockMusicDatabase) -> Tuple[np.ndarray, np.ndarray]:
        """Load traditional features from database."""
        conn = sqlite3.connect(db.db_path)
        
        # Get all songs with features
        query = '''
            SELECT s.genre, f.feature_vector 
            FROM songs s 
            JOIN features f ON s.id = f.song_id
        '''
        
        cursor = conn.cursor()
        cursor.execute(query)
        results = cursor.fetchall()
        conn.close()
        
        if not results:
            return np.array([]), np.array([])
        
        features = []
        labels = []
        
        for genre, feature_json in results:
            feature_vector = np.array(json.loads(feature_json))
            features.append(feature_vector)
            labels.append(genre)
        
        return np.array(features), np.array(labels)
    
    def create_mock_spectrograms(self, num_samples: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """Create mock mel spectrograms for testing."""
        genres = ['blues', 'classical', 'country', 'disco', 'hiphop',
                 'jazz', 'metal', 'pop', 'reggae', 'rock']
        
        # Mock spectrograms: 128 mel bins x 1292 time frames (30s at 22050 Hz)
        spectrograms = np.random.randn(num_samples, 128, 1292)
        labels = np.random.choice(genres, num_samples)
        
        return spectrograms, labels


class ModelPersistence:
    """Handle saving and loading of trained models."""
    
    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
    
    def save_pytorch_model(self, model, model_name: str, epoch: int = None):
        """Save PyTorch model."""
        if epoch is not None:
            filename = f"{model_name}_epoch_{epoch}.pth"
        else:
            filename = f"{model_name}.pth"
        
        filepath = self.models_dir / filename
        torch.save({
            'model_state_dict': model.state_dict(),
            'model_class': model.__class__.__name__,
            'timestamp': datetime.now().isoformat()
        }, filepath)
        
        print(f"Model saved: {filepath}")
    
    def load_pytorch_model(self, model_class, model_name: str, **model_kwargs):
        """Load PyTorch model."""
        filepath = self.models_dir / f"{model_name}.pth"
        
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        checkpoint = torch.load(filepath, map_location='cpu')
        model = model_class(**model_kwargs)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        return model
    
    def save_sklearn_model(self, model, model_name: str):
        """Save scikit-learn model."""
        filepath = self.models_dir / f"{model_name}.pkl"
        
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': model,
                'timestamp': datetime.now().isoformat()
            }, f)
        
        print(f"Model saved: {filepath}")
    
    def load_sklearn_model(self, model_name: str):
        """Load scikit-learn model."""
        filepath = self.models_dir / f"{model_name}.pkl"
        
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            checkpoint = pickle.load(f)
        
        return checkpoint['model']
