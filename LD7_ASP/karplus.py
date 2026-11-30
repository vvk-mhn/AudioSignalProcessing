import numpy as np

def karplus_strong(freq, fs=44100, duration=2.0, damping=0.99):
    """
    Synthesize audio using the Karplus-Strong string model.
    
    This function uses a simple low-pass filter (averaging filter) in the 
    feedback loop. The damping parameter forms the 'extended' Karplus-Strong 
    model by controlling the decay rate of the sound independently of the pitch.
    
    Parameters:
    - freq: float, frequency of the fundamental pitch (Hz)
    - fs: int, sampling rate (Hz)
    - duration: float, duration of the output sound (seconds)
    - damping: float, a decay factor. Values close to 1 give a long metallic sustain. 
               Lower values (e.g., 0.9) give a highly damped, plucky sound.
               
    Returns:
    - y: numpy array of length `int(fs * duration)`
    """
    N = int(np.round(fs / freq - 0.5))
    
    num_samples = int(fs * duration)
    y = np.zeros(num_samples)
    noise_burst = np.random.uniform(-1, 1, N)
    
    # Fill the start of the output with our initial excitation to simulate plucking
    y[:N] = noise_burst
    
    # Feedback loop
    # Equation: y[n] = damping * 0.5 * (y[n-N] + y[n-N-1])
    for n in range(N, num_samples):
        y[n] = damping * 0.5 * (y[n - N] + y[n - N - 1])
    return y

def generate_chord(notes_hz, fs=44100, duration=2.0, damping=0.99):
    output = np.zeros(int(fs * duration))
    for freq in notes_hz:
        output += karplus_strong(freq, fs, duration, damping)
    
    max_val = np.max(np.abs(output))
    if max_val > 0:
        output /= max_val
    return output

if __name__ == "__main__":
    import scipy.io.wavfile as wavfile

    fs = 44100
    
    y_A4 = karplus_strong(440.0, fs=fs, duration=3.0, damping=0.995)
    y_A4_16bit = np.int16(y_A4 / np.max(np.abs(y_A4)) * 32767)
    
    out_file1 = "ks_A4.wav"
    wavfile.write(out_file1, fs, y_A4_16bit)
    
    c_maj_chord = [261.63, 329.63, 392.00, 523.25] # C4, E4, G4, C5
    y_chord = generate_chord(c_maj_chord, fs=fs, duration=4.0, damping=0.998)
    y_chord_16bit = np.int16(y_chord * 32767)
    
    out_file2 = "ks_chord.wav"
    wavfile.write(out_file2, fs, y_chord_16bit)
