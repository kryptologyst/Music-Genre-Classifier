"""
Main script for music genre classification with modern ML/DL techniques.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from feature_extractor import AudioFeatureExtractor, SpectrogramAugmenter
from models import CNN1D, CNN2D, ResNetGenreClassifier, EnsembleClassifier, ModelTrainer
from data_manager import MockMusicDatabase, DatasetManager, AudioDataLoader, ModelPersistence


class MusicGenreClassifier:
    """Complete music genre classification system."""
    
    def __init__(self, use_gpu: bool = True):
        self.device = torch.device('cuda' if torch.cuda.is_available() and use_gpu else 'cpu')
        print(f"Using device: {self.device}")
        
        # Initialize components
        self.feature_extractor = AudioFeatureExtractor()
        self.db = MockMusicDatabase()
        self.dataset_manager = DatasetManager()
        self.data_loader = AudioDataLoader()
        self.model_persistence = ModelPersistence()
        self.trainer = ModelTrainer(self.device)
        
        # Models
        self.traditional_model = None
        self.cnn1d_model = None
        self.cnn2d_model = None
        self.resnet_model = None
        self.ensemble_model = None
        
        # Label encoder
        self.label_encoder = LabelEncoder()
        self.genres = ['blues', 'classical', 'country', 'disco', 'hiphop',
                      'jazz', 'metal', 'pop', 'reggae', 'rock']
        
    def setup_mock_data(self, num_songs_per_genre: int = 20):
        """Set up mock data for demonstration."""
        print("Setting up mock database...")
        self.db.create_mock_data(num_songs_per_genre)
        
    def prepare_data(self):
        """Prepare data for training."""
        print("Loading data from database...")
        
        # Load traditional features
        X_traditional, y = self.data_loader.load_traditional_features(self.db)
        
        if len(X_traditional) == 0:
            print("No data found in database. Creating mock data...")
            self.setup_mock_data()
            X_traditional, y = self.data_loader.load_traditional_features(self.db)
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Check if we have enough samples for stratification
        min_samples_per_class = np.bincount(y_encoded).min()
        
        if min_samples_per_class < 5:
            print(f"Warning: Only {min_samples_per_class} samples per class. Using simple split without stratification.")
            # Split data without stratification for small datasets
            X_train, X_test, y_train, y_test = train_test_split(
                X_traditional, y_encoded, test_size=0.2, random_state=42
            )
            
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42
            )
        else:
            # Split data with stratification for larger datasets
            X_train, X_test, y_train, y_test = train_test_split(
                X_traditional, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
            )
            
            # Check if we still have enough samples for validation split stratification
            min_train_samples = np.bincount(y_train).min()
            if min_train_samples < 3:
                X_train, X_val, y_train, y_val = train_test_split(
                    X_train, y_train, test_size=0.2, random_state=42
                )
            else:
                X_train, X_val, y_train, y_val = train_test_split(
                    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
                )
        
        print(f"Data shapes - Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
        
        return (X_train, X_val, X_test, y_train, y_val, y_test)
    
    def train_traditional_models(self, X_train, y_train, X_val, y_val):
        """Train traditional ML models."""
        print("\nTraining ensemble of traditional ML models...")
        
        self.ensemble_model = EnsembleClassifier(len(self.genres))
        self.ensemble_model.fit(X_train, y_train)
        
        # Evaluate on validation set
        val_pred = self.ensemble_model.predict(X_val)
        val_accuracy = accuracy_score(y_val, val_pred)
        print(f"Ensemble validation accuracy: {val_accuracy:.4f}")
        
        # Save model
        self.model_persistence.save_sklearn_model(self.ensemble_model, "ensemble_classifier")
        
    def train_deep_learning_models(self, X_train, X_val, X_test, y_train, y_val, y_test):
        """Train deep learning models."""
        print("\nTraining deep learning models...")
        
        # Prepare data for PyTorch
        X_train_tensor = torch.FloatTensor(X_train)
        X_val_tensor = torch.FloatTensor(X_val)
        y_train_tensor = torch.LongTensor(y_train)
        y_val_tensor = torch.LongTensor(y_val)
        
        # Create data loaders
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        
        # Train 1D CNN for traditional features
        print("Training 1D CNN...")
        self.cnn1d_model = CNN1D(X_train.shape[1], len(self.genres))
        cnn1d_history = self.trainer.train_pytorch_model(
            self.cnn1d_model, train_loader, val_loader, num_epochs=50
        )
        
        # Save model
        self.model_persistence.save_pytorch_model(self.cnn1d_model, "cnn1d_classifier")
        
        # Train with mock spectrograms for 2D CNN
        print("Training 2D CNN with mock spectrograms...")
        spec_data, spec_labels = self.data_loader.create_mock_spectrograms(len(X_train))
        spec_labels_encoded = self.label_encoder.transform(spec_labels)
        
        # Split spectrogram data
        spec_train, spec_val, spec_y_train, spec_y_val = train_test_split(
            spec_data, spec_labels_encoded, test_size=0.2, random_state=42
        )
        
        # Create tensors and loaders for spectrograms
        spec_train_tensor = torch.FloatTensor(spec_train)
        spec_val_tensor = torch.FloatTensor(spec_val)
        spec_y_train_tensor = torch.LongTensor(spec_y_train)
        spec_y_val_tensor = torch.LongTensor(spec_y_val)
        
        spec_train_dataset = TensorDataset(spec_train_tensor, spec_y_train_tensor)
        spec_val_dataset = TensorDataset(spec_val_tensor, spec_y_val_tensor)
        
        spec_train_loader = DataLoader(spec_train_dataset, batch_size=16, shuffle=True)
        spec_val_loader = DataLoader(spec_val_dataset, batch_size=16, shuffle=False)
        
        # Train 2D CNN
        self.cnn2d_model = CNN2D(len(self.genres))
        cnn2d_history = self.trainer.train_pytorch_model(
            self.cnn2d_model, spec_train_loader, spec_val_loader, num_epochs=30
        )
        
        # Save model
        self.model_persistence.save_pytorch_model(self.cnn2d_model, "cnn2d_classifier")
        
        return cnn1d_history, cnn2d_history
    
    def evaluate_models(self, X_test, y_test):
        """Evaluate all trained models."""
        print("\nEvaluating models...")
        
        results = {}
        
        # Evaluate ensemble model
        if self.ensemble_model:
            ensemble_pred = self.ensemble_model.predict(X_test)
            ensemble_accuracy = accuracy_score(y_test, ensemble_pred)
            results['Ensemble'] = ensemble_accuracy
            
            print(f"Ensemble Test Accuracy: {ensemble_accuracy:.4f}")
            print("\nEnsemble Classification Report:")
            print(classification_report(y_test, ensemble_pred, 
                                      target_names=self.label_encoder.classes_))
        
        # Evaluate 1D CNN
        if self.cnn1d_model:
            self.cnn1d_model.eval()
            X_test_tensor = torch.FloatTensor(X_test).to(self.device)
            
            with torch.no_grad():
                outputs = self.cnn1d_model(X_test_tensor)
                _, cnn1d_pred = torch.max(outputs, 1)
                cnn1d_pred = cnn1d_pred.cpu().numpy()
            
            cnn1d_accuracy = accuracy_score(y_test, cnn1d_pred)
            results['CNN1D'] = cnn1d_accuracy
            
            print(f"\n1D CNN Test Accuracy: {cnn1d_accuracy:.4f}")
        
        return results
    
    def plot_training_history(self, history, model_name):
        """Plot training history."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss plot
        ax1.plot(history['train_losses'], label='Train Loss')
        ax1.plot(history['val_losses'], label='Validation Loss')
        ax1.set_title(f'{model_name} - Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        
        # Accuracy plot
        ax2.plot(history['val_accuracies'], label='Validation Accuracy')
        ax2.set_title(f'{model_name} - Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig(f'{model_name.lower()}_training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name):
        """Plot confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.label_encoder.classes_,
                   yticklabels=self.label_encoder.classes_)
        plt.title(f'{model_name} - Confusion Matrix')
        plt.xlabel('Predicted Genre')
        plt.ylabel('True Genre')
        plt.tight_layout()
        plt.savefig(f'{model_name.lower()}_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def predict_genre(self, audio_file_path: str, model_type: str = 'ensemble'):
        """Predict genre for a single audio file."""
        try:
            # Extract features
            features = self.feature_extractor.extract_all_features(audio_file_path)
            traditional_features = features['traditional_features'].reshape(1, -1)
            
            if model_type == 'ensemble' and self.ensemble_model:
                prediction = self.ensemble_model.predict(traditional_features)[0]
                probabilities = self.ensemble_model.predict_proba(traditional_features)[0]
                
            elif model_type == 'cnn1d' and self.cnn1d_model:
                self.cnn1d_model.eval()
                features_tensor = torch.FloatTensor(traditional_features).to(self.device)
                
                with torch.no_grad():
                    outputs = self.cnn1d_model(features_tensor)
                    probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]
                    prediction = np.argmax(probabilities)
            
            else:
                return "Model not available"
            
            # Convert prediction back to genre name
            predicted_genre = self.label_encoder.inverse_transform([prediction])[0]
            confidence = np.max(probabilities)
            
            return {
                'predicted_genre': predicted_genre,
                'confidence': confidence,
                'all_probabilities': dict(zip(self.label_encoder.classes_, probabilities))
            }
            
        except Exception as e:
            return f"Error predicting genre: {str(e)}"
    
    def run_complete_pipeline(self):
        """Run the complete training and evaluation pipeline."""
        print("🎵 Music Genre Classification Pipeline 🎵")
        print("=" * 50)
        
        # Prepare data
        X_train, X_val, X_test, y_train, y_val, y_test = self.prepare_data()
        
        # Train models
        self.train_traditional_models(X_train, y_train, X_val, y_val)
        cnn1d_history, cnn2d_history = self.train_deep_learning_models(
            X_train, X_val, X_test, y_train, y_val, y_test
        )
        
        # Evaluate models
        results = self.evaluate_models(X_test, y_test)
        
        # Plot results
        if cnn1d_history:
            self.plot_training_history(cnn1d_history, "1D CNN")
        
        if cnn2d_history:
            self.plot_training_history(cnn2d_history, "2D CNN")
        
        # Plot confusion matrix for ensemble
        if self.ensemble_model:
            ensemble_pred = self.ensemble_model.predict(X_test)
            self.plot_confusion_matrix(y_test, ensemble_pred, "Ensemble")
        
        print("\n🎯 Training Complete!")
        print("Models saved and ready for inference.")
        
        return results


def main():
    """Main function to run the music genre classifier."""
    # Initialize classifier
    classifier = MusicGenreClassifier()
    
    # Run complete pipeline
    results = classifier.run_complete_pipeline()
    
    print("\n📊 Final Results:")
    for model_name, accuracy in results.items():
        print(f"{model_name}: {accuracy:.4f}")


if __name__ == "__main__":
    main()
