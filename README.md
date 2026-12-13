# Multilingual Audio Deepfake Detection and Source Attribution

## Project Overview

A deep learning-based multilingual audio deepfake detection system designed to distinguish genuine human speech from synthetically generated and pitch-manipulated audio.

The system combines Mel-Frequency Cepstral Coefficients (MFCCs) with a Convolutional Neural Network (CNN) to identify acoustic patterns associated with audio manipulation. A Streamlit-based interactive application enables users to upload audio files and obtain classification results.

## Key Features

- Multilingual audio deepfake detection
- Three-class audio source attribution
- MFCC-based acoustic feature extraction
- CNN-based audio classification
- Audio preprocessing and input standardization
- Interactive Streamlit application
- Pretrained model for direct inference
- Audio samples for demonstration

## Classification Categories

| Class | Description |
|---|---|
| Real | Genuine human speech |
| gTTS | Synthetic speech generated using Google Text-to-Speech |
| Pitch | Audio manipulated through pitch modification |

## System Architecture

```text
Input Audio (.wav)
        |
        v
Audio Preprocessing
        |
        v
MFCC Feature Extraction
        |
        v
Padding / Truncation
        |
        v
Convolutional Neural Network
        |
        v
Softmax Classification
        |
        v
Real / gTTS / Pitch
```

## Methodology

### 1. Audio Preprocessing

- Audio resampling to 16 kHz
- Extraction of 40 MFCC coefficients
- Zero-padding or truncation to 200 time frames
- Conversion into a standardized input shape of (40, 200, 1)

### 2. Feature Extraction

Mel-Frequency Cepstral Coefficients are used to represent the spectral characteristics of audio signals and capture acoustic patterns relevant to speech classification.

### 3. CNN Model Architecture

| Layer | Configuration |
|---|---|
| Input | 40 × 200 × 1 |
| Conv2D | 32 filters, 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Conv2D | 64 filters, 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Flatten | 24,576 features |
| Dense | 128 neurons, ReLU |
| Output | 3 neurons, Softmax |

### 4. Model Training

- Optimizer: Adam
- Loss function: Sparse Categorical Crossentropy
- Batch size: 16
- Epochs: 10
- Training split: 80%
- Evaluation split: 20%
- Stratified data splitting
- Random state: 42

## Experimental Results

| Metric | Result |
|---|---:|
| Total audio samples | 4,127 |
| Evaluation accuracy | 95.40% |
| Final training accuracy | 100% |
| Evaluation loss | 0.1555 |
| Trainable parameters | 3,165,059 |
| Number of classes | 3 |

The CNN achieved 95.40% accuracy on the evaluation split, demonstrating its ability to distinguish between genuine, synthetic and pitch-manipulated audio within the experimental dataset.

## Technologies Used

- Python
- TensorFlow
- Keras
- Librosa
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Jupyter Notebook

## Repository Structure

```text
multilingual-audio-deepfake-detection/
│
├── app.py
├── final_model.ipynb
├── deepfake_model.h5
├── pitch_fake.py
├── requirements.txt
├── .gitignore
├── README.md
│
├── samples/
│   ├── real_sample.wav
│   └── pitch_fake.wav
│
└── docs/
    ├── System architecture diagram
    ├── Application interface screenshot
    └── Application output screenshot
```

## Installation and Usage

### 1. Clone the repository

Clone this repository using the HTTPS URL available under the GitHub Code button.

### 2. Navigate to the project directory

```bash
cd multilingual-audio-deepfake-detection
```

### 3. Create a virtual environment

```bash
python3 -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

### 6. Perform audio classification

1. Open the Streamlit application in your browser.
2. Upload a WAV audio file.
3. Listen to the uploaded audio.
4. View the predicted audio category: Real, gTTS or Pitch.

The pretrained model is included in the repository, so retraining is not required for inference.

## Model Training and Reproducibility

The `final_model.ipynb` notebook contains audio preprocessing, MFCC extraction, CNN development, model training, evaluation and model export.

Retraining requires the original audio dataset and the `dataset_source_attribution.csv` metadata file with valid audio paths and class labels.

## Limitations

- The current model supports three predefined audio categories.
- Performance on unseen speech synthesis and voice-cloning techniques requires further evaluation.
- The evaluation split is also used for validation during training and is not an independent final test set.
- Language-wise and speaker-independent generalization require further investigation.
- The difference between training and evaluation accuracy indicates potential overfitting.
- The saved model uses Keras 2.10.0; compatibility with newer dependency versions may require adjustments.

## Future Enhancements

- Extend support to advanced voice-cloning and speech synthesis techniques.
- Evaluate performance across unseen languages and speakers.
- Explore transformer-based audio classification architectures.
- Improve robustness against background noise and audio compression.
- Introduce independent test datasets and cross-dataset evaluation.
- Deploy the application as an accessible web-based service.

## Applications

- Audio authenticity verification
- Synthetic speech detection
- Digital media forensics
- Voice-based fraud detection research
- AI-generated content identification

## Conclusion

This project demonstrates the application of deep learning and digital signal processing techniques to multilingual audio deepfake detection and source attribution. By combining MFCC-based feature extraction, CNN-based classification and an interactive Streamlit interface, the system provides a practical prototype for audio authenticity analysis.
