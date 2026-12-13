import librosa
import soundfile as sf

# Load real audio
audio, sr = librosa.load("real_sample.wav", sr=16000)

# Create pitch manipulated version
pitch_audio = librosa.effects.pitch_shift(audio, sr=sr, n_steps=4)

# Save file
sf.write("pitch_fake.wav", pitch_audio, sr)

print("Pitch fake created!")