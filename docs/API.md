# API Documentation

## Core Classes and Methods

### MusicGenreClassifier

Main class for music genre classification pipeline.

```python
from main import MusicGenreClassifier

classifier = MusicGenreClassifier(use_gpu=True)
```

#### Methods

##### `__init__(use_gpu: bool = True)`
Initialize the classifier with GPU support option.

**Parameters:**
- `use_gpu` (bool): Enable GPU acceleration if available

##### `setup_mock_data(num_songs_per_genre: int = 20)`
Create mock data for testing and demonstration.

**Parameters:**
- `num_songs_per_genre` (int): Number of songs to generate per genre

**Returns:**
- None

##### `prepare_data()`
Load and prepare data for training.

**Returns:**
- Tuple: (X_train, X_val, X_test, y_train, y_val, y_test)

##### `predict_genre(audio_file_path: str, model_type: str = 'ensemble')`
Predict genre for a single audio file.

**Parameters:**
- `audio_file_path` (str): Path to audio file
- `model_type` (str): Model to use ('ensemble', 'cnn1d', 'cnn2d')

**Returns:**
- Dict: Prediction results with genre, confidence, and probabilities

**Example:**
```python
result = classifier.predict_genre("song.wav", "ensemble")
print(f"Genre: {result['predicted_genre']}")
print(f"Confidence: {result['confidence']:.3f}")
```

---

### AudioFeatureExtractor

Extract audio features for classification.

```python
from src.feature_extractor import AudioFeatureExtractor

extractor = AudioFeatureExtractor(sample_rate=22050, duration=30.0)
```

#### Methods

##### `__init__(sample_rate: int = 22050, duration: float = 30.0)`
Initialize feature extractor.

**Parameters:**
- `sample_rate` (int): Audio sample rate in Hz
- `duration` (float): Audio duration to process in seconds

##### `extract_all_features(file_path: str)`
Extract comprehensive features from audio file.

**Parameters:**
- `file_path` (str): Path to audio file

**Returns:**
- Dict: Contains traditional features, mel spectrogram, and feature names

**Example:**
```python
features = extractor.extract_all_features("audio.wav")
traditional = features['traditional_features']  # 1D array
mel_spec = features['mel_spectrogram']         # 2D array
```

##### `extract_traditional_features(y: np.ndarray, sr: int)`
Extract traditional audio features (MFCC, chroma, etc.).

**Parameters:**
- `y` (np.ndarray): Audio time series
- `sr` (int): Sample rate

**Returns:**
- Dict: Feature dictionary with means and standard deviations

##### `extract_mel_spectrogram(y: np.ndarray, sr: int)`
Extract mel spectrogram for deep learning.

**Parameters:**
- `y` (np.ndarray): Audio time series  
- `sr` (int): Sample rate

**Returns:**
- np.ndarray: Mel spectrogram in dB scale

---

### Model Classes

#### CNN1D

1D Convolutional Neural Network for traditional features.

```python
from src.models import CNN1D

model = CNN1D(input_size=57, num_classes=10, dropout_rate=0.3)
```

#### CNN2D

2D Convolutional Neural Network for spectrograms.

```python
from src.models import CNN2D

model = CNN2D(num_classes=10, dropout_rate=0.3)
```

#### ResNetGenreClassifier

ResNet-inspired architecture for genre classification.

```python
from src.models import ResNetGenreClassifier

model = ResNetGenreClassifier(num_classes=10, dropout_rate=0.3)
```

#### EnsembleClassifier

Ensemble of traditional machine learning models.

```python
from src.models import EnsembleClassifier

ensemble = EnsembleClassifier(num_classes=10)
ensemble.fit(X_train, y_train)
predictions = ensemble.predict(X_test)
```

---

### Data Management

#### MockMusicDatabase

SQLite database for storing songs and features.

```python
from src.data_manager import MockMusicDatabase

db = MockMusicDatabase("music.db")
db.create_mock_data(20)  # Create 20 songs per genre
```

##### Key Methods

- `add_song(filename, genre, duration, tempo)`: Add song to database
- `add_features(song_id, feature_vector)`: Store extracted features
- `get_songs_by_genre(genre)`: Retrieve songs by genre
- `get_all_songs()`: Get all songs as DataFrame

#### ModelPersistence

Save and load trained models.

```python
from src.data_manager import ModelPersistence

persistence = ModelPersistence("models/")
persistence.save_pytorch_model(model, "cnn1d_classifier")
loaded_model = persistence.load_pytorch_model(CNN1D, "cnn1d_classifier", 
                                            input_size=57, num_classes=10)
```

---

## REST API (Future Enhancement)

### Endpoints

#### POST /predict
Predict genre for uploaded audio file.

**Request:**
```json
{
  "audio_file": "base64_encoded_audio",
  "model_type": "ensemble"
}
```

**Response:**
```json
{
  "predicted_genre": "rock",
  "confidence": 0.85,
  "probabilities": {
    "rock": 0.85,
    "metal": 0.10,
    "pop": 0.03,
    "blues": 0.02
  },
  "processing_time": 1.2
}
```

#### GET /models
List available models.

**Response:**
```json
{
  "models": [
    {
      "name": "ensemble",
      "type": "traditional_ml",
      "accuracy": 0.85,
      "last_trained": "2024-01-15T10:30:00Z"
    },
    {
      "name": "cnn1d",
      "type": "deep_learning", 
      "accuracy": 0.82,
      "last_trained": "2024-01-15T10:30:00Z"
    }
  ]
}
```

#### GET /genres
List supported genres.

**Response:**
```json
{
  "genres": [
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock"
  ]
}
```

---

## Configuration

### Environment Variables

```bash
# Model settings
MUSIC_CLASSIFIER_MODEL_PATH=/path/to/models
MUSIC_CLASSIFIER_DATA_PATH=/path/to/data

# Audio processing
LIBROSA_CACHE_DIR=/path/to/cache
AUDIO_SAMPLE_RATE=22050
AUDIO_DURATION=30.0

# Deep learning
PYTORCH_DEVICE=cuda  # or cpu
BATCH_SIZE=32
LEARNING_RATE=0.001

# Database
DATABASE_URL=sqlite:///music_genres.db

# Web interface
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_ADDRESS=localhost
```

### Configuration File

Create `config.yaml`:

```yaml
audio:
  sample_rate: 22050
  duration: 30.0
  n_mfcc: 13
  n_chroma: 12

models:
  ensemble:
    rf_n_estimators: 200
    rf_max_depth: 15
  
  cnn1d:
    dropout_rate: 0.3
    learning_rate: 0.001
    batch_size: 32
    epochs: 50

database:
  path: "music_genres.db"
  mock_songs_per_genre: 20

paths:
  models: "models/"
  data: "data/"
  cache: "cache/"
```

---

## Error Handling

### Common Exceptions

#### `AudioProcessingError`
Raised when audio file cannot be processed.

```python
try:
    features = extractor.extract_all_features("corrupted.wav")
except AudioProcessingError as e:
    print(f"Audio processing failed: {e}")
```

#### `ModelNotFoundError`
Raised when trying to load non-existent model.

```python
try:
    model = persistence.load_pytorch_model(CNN1D, "missing_model")
except ModelNotFoundError as e:
    print(f"Model not found: {e}")
```

#### `DatabaseError`
Raised for database operation failures.

```python
try:
    db.add_song("duplicate.wav", "rock")
except DatabaseError as e:
    print(f"Database error: {e}")
```

---

## Performance Optimization

### Batch Processing

```python
# Process multiple files efficiently
files = ["song1.wav", "song2.wav", "song3.wav"]
features_batch = []

for file_path in files:
    features = extractor.extract_all_features(file_path)
    features_batch.append(features['traditional_features'])

# Predict batch
predictions = ensemble.predict(np.array(features_batch))
```

### GPU Acceleration

```python
# Enable GPU for PyTorch models
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# Process data on GPU
data_tensor = torch.FloatTensor(data).to(device)
predictions = model(data_tensor)
```

### Caching

```python
# Cache extracted features
import joblib

# Save features
joblib.dump(features, 'features_cache.pkl')

# Load cached features
cached_features = joblib.load('features_cache.pkl')
```

---

## Integration Examples

### Flask Integration

```python
from flask import Flask, request, jsonify
from main import MusicGenreClassifier

app = Flask(__name__)
classifier = MusicGenreClassifier()

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['audio']
    result = classifier.predict_genre(file)
    return jsonify(result)
```

### FastAPI Integration

```python
from fastapi import FastAPI, UploadFile
from main import MusicGenreClassifier

app = FastAPI()
classifier = MusicGenreClassifier()

@app.post("/predict")
async def predict_genre(file: UploadFile):
    result = classifier.predict_genre(file.file)
    return result
```
