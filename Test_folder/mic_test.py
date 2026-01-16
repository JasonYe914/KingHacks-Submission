import sounddevice as sd
import numpy as np

print(sd.query_devices())

fs = 44100
duration = 5

print("Recording...")
audio = sd.rec(int(duration * fs), samplerate=fs, channels=1)
sd.wait()
print("Done.")

print("Mean amplitude:", np.mean(np.abs(audio)))
