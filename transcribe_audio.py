import whisper
import json
import librosa
import numpy as np

# Load the Whisper model
print("Loading Whisper model...")
model = whisper.load_model("base")

# Load audio using librosa
print("Loading audio file...")
audio, sr = librosa.load("/vercel/sandbox/uploads/AUDIO UTS.mp3", sr=16000, mono=True)

# Transcribe the audio file
print("Transcribing audio...")
result = model.transcribe(audio, language="en", verbose=True)

# Save the full transcription
with open("/vercel/sandbox/transcription.json", "w") as f:
    json.dump(result, f, indent=2)

# Print the full text
print("\n" + "="*80)
print("FULL TRANSCRIPTION:")
print("="*80)
print(result["text"])

# Print segments with timestamps
print("\n" + "="*80)
print("SEGMENTS WITH TIMESTAMPS:")
print("="*80)
for i, segment in enumerate(result["segments"], 1):
    print(f"\n[{segment['start']:.2f}s - {segment['end']:.2f}s]")
    print(f"Segment {i}: {segment['text']}")
