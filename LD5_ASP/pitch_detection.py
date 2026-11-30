
import numpy as np
import scipy.io.wavfile as wav
import scipy.signal as signal
import matplotlib.pyplot as plt
import librosa
import librosa.display

def autocorrelation_pitch_detection(y, sr, frame_length=2048, hop_length=512, min_freq=50, max_freq=2000):
    detect_pitch_freqs = []
    times = []

    n_frames = (len(y) - frame_length) // hop_length + 1
    
    min_lag = int(sr / max_freq)
    max_lag = int(sr / min_freq)

    for i in range(n_frames):
        start = i * hop_length
        end = start + frame_length
        frame = y[start:end]
        frame = frame * np.hanning(len(frame))
        
        n = len(frame)
        pad_len = 2**int(np.ceil(np.log2(2*n - 1)))
        
        if np.sum(frame**2) < 1e-10: # Silence check
             detect_pitch_freqs.append(0)
             times.append(i * hop_length / sr)
             continue

        F = np.fft.fft(frame, n=pad_len)
        P = np.abs(F)**2
        acf = np.fft.ifft(P).real
        acf = acf[:max_lag]
        
        if len(acf) > min_lag:
            search_region = acf[min_lag:]
            if len(search_region) > 0:
                peak_idx = np.argmax(search_region) + min_lag
                if acf[peak_idx] > 0.1 * acf[0]: # Threshold relative to energy
                    pitch = sr / peak_idx
                    detect_pitch_freqs.append(pitch)
                else:
                    detect_pitch_freqs.append(0) # Unvoiced/Silence
            else:
                 detect_pitch_freqs.append(0)
        else:
             detect_pitch_freqs.append(0)
             
        times.append(start / sr)

    return np.array(times), np.array(detect_pitch_freqs)


def plot_results(y, sr, times, pitches):
    plt.figure(figsize=(14, 8))

    fmin = librosa.note_to_hz('C3') 
    bins_per_octave = 12
    n_octaves = 2
    n_bins = n_octaves * bins_per_octave

    C = np.abs(librosa.cqt(
        y, 
        sr=sr, 
        fmin=fmin, 
        n_bins=n_bins, 
        bins_per_octave=bins_per_octave
    ))

    C_db = librosa.amplitude_to_db(C, ref=np.max)

    img = librosa.display.specshow(
        C_db,
        sr=sr,
        x_axis='time',
        y_axis='cqt_note',
        fmin=fmin,
        bins_per_octave=bins_per_octave,
        cmap='magma'
    )

    cbar = plt.colorbar(img, format='%+2.0f dB')
    cbar.set_label('Amplitude (dB)', rotation=270, labelpad=15)

    mask = (pitches > 0)
    mask = mask & (pitches >= fmin) & (pitches <= librosa.note_to_hz('C5'))

    plt.scatter(
        times[mask],
        pitches[mask],
        color='cyan',
        s=10,
        label='Detected Pitch (Autocorrelation)',
        alpha=0.8
    )

    plt.title('CQT Spectrogram (C3–C5) with Detected Pitch')
    plt.ylabel('Musical Note')
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig('pitch_spectrogram_c3_c5.png', dpi=300)
    plt.show()

def main():
    filename = 'inkem_vocals.mp3'
    y, sr = librosa.load(filename, sr=None)
    times, pitches = autocorrelation_pitch_detection(y, sr)
    plot_results(y, sr, times, pitches)

if __name__ == "__main__":
    main()
