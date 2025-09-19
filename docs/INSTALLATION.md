# Installation Guide

## System Requirements

- **Python**: 3.8 or higher
- **Operating System**: Windows, macOS, or Linux
- **Memory**: Minimum 4GB RAM (8GB recommended)
- **Storage**: At least 2GB free space
- **Audio Libraries**: System audio codecs for various formats

## Installation Methods

### Method 1: pip install (Recommended)

```bash
# Clone the repository
git clone https://github.com/yourusername/music-genre-classifier.git
cd music-genre-classifier

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Method 2: conda install

```bash
# Create conda environment
conda create -n music-genre python=3.9
conda activate music-genre

# Install PyTorch (choose appropriate version for your system)
conda install pytorch torchaudio -c pytorch

# Install other dependencies
pip install -r requirements.txt
```

### Method 3: Development install

```bash
# For development with editable install
pip install -e .

# Install development dependencies
pip install -e ".[dev]"
```

## Dependency Details

### Core Dependencies
- **torch>=2.0.0**: Deep learning framework
- **torchaudio>=2.0.0**: Audio processing for PyTorch
- **librosa>=0.10.0**: Audio analysis library
- **scikit-learn>=1.3.0**: Machine learning algorithms
- **numpy>=1.24.0**: Numerical computing
- **pandas>=2.0.0**: Data manipulation

### UI Dependencies
- **streamlit>=1.28.0**: Web interface framework
- **plotly>=5.15.0**: Interactive visualizations
- **matplotlib>=3.7.0**: Static plotting
- **seaborn>=0.12.0**: Statistical visualizations

### Utility Dependencies
- **joblib>=1.3.0**: Model serialization
- **tqdm>=4.65.0**: Progress bars
- **soundfile>=0.12.0**: Audio file I/O

## Platform-Specific Instructions

### Windows

1. **Install Python**: Download from [python.org](https://python.org)
2. **Install Git**: Download from [git-scm.com](https://git-scm.com)
3. **Install Visual Studio Build Tools** (for some dependencies):
   ```bash
   # Download and install from Microsoft
   # Or use chocolatey:
   choco install visualstudio2019buildtools
   ```

### macOS

1. **Install Homebrew** (if not already installed):
   ```bash
   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
   ```

2. **Install dependencies**:
   ```bash
   brew install python git portaudio
   ```

### Linux (Ubuntu/Debian)

```bash
# Update package list
sudo apt update

# Install system dependencies
sudo apt install python3 python3-pip python3-venv git
sudo apt install portaudio19-dev python3-dev

# For audio processing
sudo apt install ffmpeg libsndfile1
```

### Linux (CentOS/RHEL)

```bash
# Install system dependencies
sudo yum install python3 python3-pip git
sudo yum install portaudio-devel python3-devel

# Install EPEL for additional packages
sudo yum install epel-release
sudo yum install ffmpeg
```

## GPU Support (Optional)

For faster training with NVIDIA GPUs:

### CUDA Installation

1. **Check GPU compatibility**:
   ```bash
   nvidia-smi
   ```

2. **Install CUDA toolkit**: Download from [NVIDIA CUDA](https://developer.nvidia.com/cuda-downloads)

3. **Install PyTorch with CUDA**:
   ```bash
   # For CUDA 11.8
   pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
   
   # For CUDA 12.1
   pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
   ```

### Verify GPU Installation

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA devices: {torch.cuda.device_count()}")
```

## Troubleshooting

### Common Issues

#### 1. LibROSA Installation Error
```bash
# Install system audio libraries first
# Ubuntu/Debian:
sudo apt install libsndfile1-dev

# macOS:
brew install libsndfile

# Then reinstall librosa
pip uninstall librosa
pip install librosa
```

#### 2. PyTorch Installation Error
```bash
# Use conda for PyTorch installation
conda install pytorch torchaudio -c pytorch
```

#### 3. Streamlit Port Issues
```bash
# Run on different port
streamlit run app.py --server.port 8502
```

#### 4. Permission Errors (Windows)
```bash
# Run as administrator or use:
pip install --user -r requirements.txt
```

### Environment Variables

Set these if needed:

```bash
# For audio processing
export LIBROSA_CACHE_DIR=/path/to/cache

# For CUDA (if using GPU)
export CUDA_VISIBLE_DEVICES=0

# For Streamlit
export STREAMLIT_SERVER_PORT=8501
```

## Verification

After installation, verify everything works:

```bash
# Test basic imports
python -c "import torch, librosa, sklearn, streamlit; print('✅ All imports successful')"

# Test GPU (if available)
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# Run quick test
python main.py --help

# Start web interface
streamlit run app.py
```

## Docker Installation (Alternative)

```dockerfile
# Dockerfile example
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8501

CMD ["streamlit", "run", "app.py"]
```

```bash
# Build and run
docker build -t music-genre-classifier .
docker run -p 8501:8501 music-genre-classifier
```

## Next Steps

After successful installation:

1. **Train models**: Run `python main.py`
2. **Launch UI**: Run `streamlit run app.py`
3. **Read documentation**: Check `docs/` folder
4. **Try examples**: Use sample audio files

## Getting Help

If you encounter issues:

1. Check the [troubleshooting section](#troubleshooting)
2. Search [GitHub Issues](https://github.com/yourusername/music-genre-classifier/issues)
3. Create a new issue with:
   - Your operating system
   - Python version
   - Error message
   - Steps to reproduce
