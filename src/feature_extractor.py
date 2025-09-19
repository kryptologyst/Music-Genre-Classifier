"""
Advanced feature extraction for music genre classification.
Includes both traditional and deep learning-based features.
"""

import librosa
import numpy as np
import torch
import torchaudio
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class AudioFeatureExtractor:
    """Extract comprehensive audio features for music genre classification."""
    
    def __init__(self, sample_rate: int = 22050, duration: float = 30.0):
        self.sample_rate = sample_rate
        self.duration = duration
        self.n_mfcc = 13
        self.n_chroma = 12
        self.n_contrast = 7
        
    def load_audio(self, file_path: str) -> Tuple[np.ndarray, int]:
        """Load audio file with error handling."""
        try:
            y, sr = librosa.load(file_path, sr=self.sample_rate, duration=self.duration)
            return y, sr
        except Exception as e:
            raise ValueError(f"Error loading audio file {file_path}: {str(e)}")
    
    def extract_traditional_features(self, y: np.ndarray, sr: int) -> Dict[str, np.ndarray]:
        """Extract traditional audio features."""
        features = {}
        
        # MFCCs (Mel-frequency cepstral coefficients)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc)
        features['mfcc_mean'] = np.mean(mfccs, axis=1)
        features['mfcc_std'] = np.std(mfccs, axis=1)
        features['mfcc_delta'] = np.mean(librosa.feature.delta(mfccs), axis=1)
        
        # Chroma features
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        features['chroma_mean'] = np.mean(chroma, axis=1)
        features['chroma_std'] = np.std(chroma, axis=1)
        
        # Spectral contrast
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        features['contrast_mean'] = np.mean(contrast, axis=1)
        features['contrast_std'] = np.std(contrast, axis=1)
        
        # Tonnetz (harmonic network)
        tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
        features['tonnetz_mean'] = np.mean(tonnetz, axis=1)
        features['tonnetz_std'] = np.std(tonnetz, axis=1)
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(y)
        features['zcr_mean'] = np.mean(zcr)
        features['zcr_std'] = np.std(zcr)
        
        # Spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)
        features['spectral_centroid_mean'] = np.mean(spectral_centroids)
        features['spectral_centroid_std'] = np.std(spectral_centroids)
        
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
        features['spectral_rolloff_std'] = np.std(spectral_rolloff)
        
        # Tempo
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        features['tempo'] = tempo
        
        return features
    
    def extract_mel_spectrogram(self, y: np.ndarray, sr: int) -> np.ndarray:
        """Extract mel spectrogram for deep learning models."""
        mel_spec = librosa.feature.melspectrogram(
            y=y, sr=sr, n_mels=128, fmax=8000
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db
    
    def extract_all_features(self, file_path: str) -> Dict[str, np.ndarray]:
        """Extract all features from an audio file."""
        y, sr = self.load_audio(file_path)
        
        # Traditional features
        traditional_features = self.extract_traditional_features(y, sr)
        
        # Mel spectrogram for deep learning
        mel_spec = self.extract_mel_spectrogram(y, sr)
        
        # Combine all features
        feature_vector = np.concatenate([
            feature for feature in traditional_features.values()
        ])
        
        return {
            'traditional_features': feature_vector,
            'mel_spectrogram': mel_spec,
            'feature_names': list(traditional_features.keys())
        }


class SpectrogramAugmenter:
    """Data augmentation for spectrograms."""
    
    @staticmethod
    def time_mask(spec: np.ndarray, max_mask_pct: float = 0.1) -> np.ndarray:
        """Apply time masking to spectrogram."""
        spec = spec.copy()
        n_frames = spec.shape[1]
        mask_size = int(n_frames * max_mask_pct * np.random.random())
        mask_start = np.random.randint(0, n_frames - mask_size)
        spec[:, mask_start:mask_start + mask_size] = 0
        return spec
    
    @staticmethod
    def freq_mask(spec: np.ndarray, max_mask_pct: float = 0.1) -> np.ndarray:
        """Apply frequency masking to spectrogram."""
        spec = spec.copy()
        n_mels = spec.shape[0]
        mask_size = int(n_mels * max_mask_pct * np.random.random())
        mask_start = np.random.randint(0, n_mels - mask_size)
        spec[mask_start:mask_start + mask_size, :] = 0
        return spec
    
    @staticmethod
    def add_noise(spec: np.ndarray, noise_factor: float = 0.01) -> np.ndarray:
        """Add random noise to spectrogram."""
        noise = np.random.normal(0, noise_factor, spec.shape)
        return spec + noise
