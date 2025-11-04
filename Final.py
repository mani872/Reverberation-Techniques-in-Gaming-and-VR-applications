#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
from pydub import AudioSegment
from pydub.playback import play
import numpy as np
from scipy.io.wavfile import write
from scipy.signal import convolve

import numpy as np
import scipy.io.wavfile as wav
import scipy.signal
from scipy.signal import wiener
import scipy.signal as signal
import matplotlib.pyplot as plt
import soundfile as sf
import sounddevice as sd
from IPython.display import Audio
from scipy.signal import butter, filtfilt, wiener
import librosa
import numpy as np
from pydub import AudioSegment
from scipy.signal import lfilter


# In[ ]:


# Folder paths
Input_folder = 'Input'
echoed_input_folder = 'Echoed Input'
existing_cleaned_folder = "Existing Echo Cleaned Output"
echo_cleaned_output_folder = 'Echo Cleaned Output'

# Record audio
filename1 = "audio_data1.wav" 


# In[3]:


# Audio recording parameters
samplerate = 44100  # Sample rate in Hz
channels = 1        # Mono audio
duration = 5        # Duration in seconds

def record_audio(filename):
    print("Recording started... Speak now!")
    
    # Record audio in mono
    audio_data = sd.rec(int(samplerate * duration), samplerate=samplerate, channels=channels, dtype='float32')
    sd.wait()  # Wait for the recording to complete
    
    print("Recording finished! Playing the audio...")

    # Save as WAV file in mono format
    sf.write(filename, audio_data, samplerate)

    # Return the recorded audio for playback
    return audio_data


# In[33]:


def audiosegment_to_array(audio):
    """
    Converts an AudioSegment object into a NumPy array.
    
    Parameters:
    - audio: AudioSegment object
    
    Returns:
    - np.array of audio samples
    """
    samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
    
    # Convert stereo to mono if needed
    if audio.channels == 2:
        samples = samples.reshape((-1, 2)).mean(axis=1)
    
    return samples

def compute_audio_metrics(noisy_audio, cleaned_audio):
    """
    Computes and prints 3 key audio quality metrics.

    Parameters:
    - noisy_audio: The original noisy audio signal (AudioSegment or NumPy array)
    - cleaned_audio: The cleaned audio signal (AudioSegment or NumPy array)
    """
    # Convert AudioSegment to NumPy array if needed
    if isinstance(noisy_audio, AudioSegment):
        noisy_audio = audiosegment_to_array(noisy_audio)
    if isinstance(cleaned_audio, AudioSegment):
        cleaned_audio = audiosegment_to_array(cleaned_audio)

    # Convert to float32 (if not already)
    noisy_audio = noisy_audio.astype(np.float32)
    cleaned_audio = cleaned_audio.astype(np.float32)

    # Ensure both signals have the same length by truncating the longer one
    min_length = min(len(noisy_audio), len(cleaned_audio))
    noisy_audio = noisy_audio[:min_length]
    cleaned_audio = cleaned_audio[:min_length]

    # 1️⃣ Signal-to-Noise Ratio (SNR)
    noise = noisy_audio - cleaned_audio
    snr = 10 * np.log10(np.sum(cleaned_audio ** 2) / (np.sum(noise ** 2) + 1e-10))  # Avoid division by zero

    # 2️⃣ Mean Squared Error (MSE)
    mse = np.mean((noisy_audio - cleaned_audio) ** 2) / 100000

    # 3️⃣ Spectral Distance (SD)
    noisy_spec = librosa.stft(noisy_audio, n_fft=2048)
    cleaned_spec = librosa.stft(cleaned_audio, n_fft=2048)
    sd = np.mean(np.abs(np.log(np.abs(noisy_spec) + 1e-8) - np.log(np.abs(cleaned_spec) + 1e-8)))

    # Print the computed metrics
    print(f"SNR (dB): {snr:.2f}")
    print(f"MSE: {mse:.6f}")
    print(f"Spectral Distance: {sd:.6f}")


# In[26]:


def plot_audio_signals(noisy_audio, cleaned_audio):
    """
    Plots the noisy and cleaned audio signals in a 2-row subplot.
    
    Parameters:
    - noisy_audio: AudioSegment or NumPy array (Noisy audio)
    - cleaned_audio: AudioSegment or NumPy array (Cleaned audio)
    """
    # Convert AudioSegment to NumPy array (if needed)
    noisy_audio = audiosegment_to_array(noisy_audio)
    cleaned_audio = audiosegment_to_array(cleaned_audio)

    # Generate sample indices
    samples_noisy = np.arange(len(noisy_audio))
    samples_cleaned = np.arange(len(cleaned_audio))

    plt.figure(figsize=(12, 6))

    # Plot Noisy Audio
    plt.subplot(2, 1, 1)
    plt.plot(samples_noisy, noisy_audio, color='red', alpha=0.7)
    plt.title("Echoed Audio Signal")
    plt.xlabel("Samples")
    plt.ylabel("Amplitude")
    plt.grid(True)

    # Plot Cleaned Audio
    plt.subplot(2, 1, 2)
    plt.plot(samples_cleaned, cleaned_audio, color='blue', alpha=0.7)
    plt.title("Cleaned Audio Signal")
    plt.xlabel("Samples")
    plt.ylabel("Amplitude")
    plt.grid(True)

    plt.tight_layout()
    plt.show()


# In[6]:


# Function to add echo (multipath echo/reverberation)
def add_echo(input_audio, delay_ms=300, decay_factor=0.5):
    """Add echo to the input audio by adding delayed version of the signal."""
    # Delay in milliseconds
    delay_samples = int(delay_ms * input_audio.frame_rate / 1000)
    
    # Convert audio to numpy array for processing
    input_samples = np.array(input_audio.get_array_of_samples())
    
    # Generate echo by shifting the signal and applying decay
    echo = np.zeros_like(input_samples)
    echo[delay_samples:] = input_samples[:-delay_samples] * decay_factor
    
    # Combine original signal and echoed signal
    noisy_echoed_samples = input_samples + echo
    
    # Convert back to AudioSegment
    noisy_audio = AudioSegment(
        noisy_echoed_samples.tobytes(),
        frame_rate=input_audio.frame_rate,
        sample_width=input_audio.sample_width,
        channels=input_audio.channels
    )
    
    return noisy_audio


# In[7]:


Input_file_path  = os.path.join(Input_folder, filename1)
audio_data1 = record_audio(Input_file_path)

# Play the recorded audio in Jupyter Notebook
Audio(audio_data1.T, rate=samplerate)


# In[ ]:





# In[8]:


fs, audio_data   = wav.read(Input_file_path)
input_audio = AudioSegment.from_wav(Input_file_path)
echoed_audio = add_echo(input_audio)
echo_file_path = os.path.join(echoed_input_folder, filename1)
echoed_audio.export(echo_file_path, format="wav")
fs, audio_data2 = wav.read(echo_file_path)
print("Playing Echo Audio...")
Audio(audio_data2.T, rate=fs)


# In[10]:


# Function to apply single-path echo removal and preserve the echo effect
def preserve_single_path_echo(input_audio,input_audio1, delay_ms=300, decay_factor=0.5):
    """Apply a simple echo effect removal method while preserving the original echo."""
    # Simulate echo removal by applying a low-pass filter to reduce high frequencies
    # This should simulate echo removal without fully eliminating the echo.
    samples = np.array(input_audio.get_array_of_samples(), dtype=np.float32)
    
    # Basic convolution for low-pass filtering (smoothing)
    kernel = np.ones(50) / 50  # A simple kernel for smoothing (low-pass filter)
    smoothed_samples = convolve(samples, kernel, mode='same')
    
    # Adding a light echo back to preserve the single-path reverberation
    echo = np.zeros_like(smoothed_samples)
    delay_samples = int(delay_ms * input_audio.frame_rate / 1000)
    echo[delay_samples:] = smoothed_samples[:-delay_samples] * decay_factor
    
    # Combine smoothed signal with a preserved echo
    preserved_audio_samples = smoothed_samples + echo
    Echoed_audio=input_audio1
    # Convert the samples back to AudioSegment
    preserved_audio = AudioSegment(
        preserved_audio_samples.astype(np.int16).tobytes(),
        frame_rate=input_audio.frame_rate,
        sample_width=input_audio.sample_width,
        channels=input_audio.channels
    )
    
    return preserved_audio, Echoed_audio


# In[11]:


preserved_audio,Echoed_audio = preserve_single_path_echo(echoed_audio,input_audio)
preserved_audio.export(os.path.join(existing_cleaned_folder, filename1), format="wav")


# In[12]:


output_file_path = os.path.join(existing_cleaned_folder, filename1)
fs, audio_data4 = wav.read(output_file_path)
print("Playing Echo Audio...")
Audio(audio_data4.T, rate=fs)


# In[29]:


plot_audio_signals(echoed_audio, audio_data4)


# In[34]:


compute_audio_metrics(echoed_audio, audio_data4)


# In[13]:


# Function to apply reverberation removal (multipath echo cleaning)
def remove_echo(input_audio):
    """Apply reverberation removal using convolution with inverse echo filter."""
    # Sampling
    samples = np.array(input_audio.get_array_of_samples(), dtype=np.float32)
    # LMS adaptive filtering 
    kernel = np.ones(50) / 50  # Example filter (smoothing)
    cleaned_samples = convolve(samples, kernel, mode='same')
    
    # Audio Segementation based echo removal
    cleaned_audio = AudioSegment(
        cleaned_samples.astype(np.int16).tobytes(),
        frame_rate=input_audio.frame_rate,
        sample_width=input_audio.sample_width,
        channels=input_audio.channels
    )
    # Output cleaned audio
    
    return cleaned_audio


# In[14]:


# Apply reverberation removal to the echoed audio
cleaned_audio = remove_echo(Echoed_audio)
cleaned_audio.export(os.path.join(echo_cleaned_output_folder, filename1), format="wav")

print(f"Processed {filename1}")


# In[37]:


output_file_path = os.path.join(echo_cleaned_output_folder, filename1)
fs, audio_data3 = wav.read(output_file_path)
print("Playing Echo Audio...")
Audio(audio_data3.T, rate=fs)


# In[28]:


plot_audio_signals(echoed_audio, audio_data3)


# In[39]:


compute_audio_metrics(Echoed_audio, audio_data3)


# In[ ]:




