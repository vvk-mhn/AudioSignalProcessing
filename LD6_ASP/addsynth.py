import numpy as np
import scipy.io.wavfile as wavfile

def additive_synthesis(f0, duration, sr=44100, amplitudes=None):
    """
    Synthesize a sound using additive synthesis, generating multiple harmonics
    while paying attention not to exceed the Nyquist limit.
    
    Args:
        f0: Fundamental frequency in Hz
        duration: Duration of the sound in seconds
        sr: Sampling rate
        amplitudes: A list or array of amplitudes for each harmonic. 
                    If None, defaults to a sawtooth-like wave series (1/k amplitude).
                    
    Returns:
        audio: NumPy array of audio samples
    """
    nyquist = sr / 2.0
    
    # Time array
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    audio = np.zeros_like(t)
    
    harmonic = 1
    while True:
        freq = f0 * harmonic
        
        if freq >= nyquist:
            print(f"[Info] Stopping before harmonic {harmonic} (freq: {freq} Hz >= Nyquist {nyquist} Hz)")
            break
            
        if amplitudes is not None:
            if harmonic - 1 < len(amplitudes):
                amp = amplitudes[harmonic - 1]
            else:
                break 
        else:
            amp = 1.0 / harmonic
            
        audio += amp * np.sin(2 * np.pi * freq * t)
        harmonic += 1
        
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val
        
    return audio

if __name__ == "__main__":
    # Generate a 440 Hz (A4) sound for 2 seconds
    f0 = 440.0 
    duration = 2.0
    sr = 44100
    
    print(f"Generating additive synthesis with f0={f0}Hz...")
    y = additive_synthesis(f0, duration, sr=sr)
    
    # Save the output to a WAV file
    out_filename = "additive_synth_output.wav"
    wavfile.write(out_filename, sr, (y * 32767).astype(np.int16))
    print(f"Saved generated audio to {out_filename}")
