
import numpy as np
import scipy.io.wavfile as wav
import scipy.signal as signal
import os

def butter_lowpass_filter(data, cutoff, fs, order=5):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = signal.butter(order, normal_cutoff, btype='low', analog=False)
    y = signal.lfilter(b, a, data)
    return y

def design_bandpass_filter(fs):

    nyq = 0.5 * fs
    
    wp = [1000 / nyq, 2000 / nyq]
    ws = [400 / nyq, 4000 / nyq]
    
    gpass = 0.46
    gstop = 20 
    
    b, a = signal.iirdesign(wp, ws, gpass, gstop, ftype='ellip')
    return b, a

def apply_wow_and_flutter(data, fs):
    N = len(data)
    t = np.arange(N) / fs
    
    wow_freq = 2.0 
    flutter_freq = 10.0
    
    wow_amp = 0.002 
    flutter_amp = 0.0005 
    
    delay_mod = wow_amp * np.sin(2 * np.pi * wow_freq * t) + \
                flutter_amp * np.sin(2 * np.pi * flutter_freq * t)
                
    avg_delay = 0.01 
    
    delay_samples = (avg_delay + delay_mod) * fs
    
    read_indices = np.arange(N) - delay_samples
    
    read_indices = np.clip(read_indices, 0, N - 1)
    
    y = np.interp(np.arange(N), np.arange(N), data) 
    y = np.interp(read_indices, np.arange(N), data)
    
    return y

def generate_clicks(N, fs):
    click_track = np.zeros(N)
    
    T_rev = 0.5
    samples_per_rev = int(T_rev * fs)
    if samples_per_rev == 0: return click_track
    
    total_revs_in_file = N / samples_per_rev
    
    num_soft = 13
    for _ in range(num_soft):
        start_rev = np.random.uniform(0, max(0, total_revs_in_file - 9))
        start_sample = int(start_rev * samples_per_rev)
        
        length_revs = np.random.randint(4, 10) # 4 to 9
        
        offset = np.random.randint(0, samples_per_rev)
        
        cutoff_norm = np.random.uniform(0.1, 0.4)
        cutoff_freq = cutoff_norm * (fs / 2)
        
        amplitude = 0.07 # Mean amplitude
        
        for r in range(length_revs):
            pos = start_sample + r * samples_per_rev + offset
            if pos < N:
                kernel_len = 100 
                impulse = np.zeros(kernel_len)
                impulse[0] = amplitude * (1.0 + np.random.normal(0, 0.1)) 
                
                b, a = signal.butter(2, cutoff_norm, btype='low')
                click_pulse = signal.lfilter(b, a, impulse)
                
                end_pos = min(pos + kernel_len, N)
                len_paste = end_pos - pos
                click_track[pos:end_pos] += click_pulse[:len_paste]

    num_strong = 4
    for _ in range(num_strong):
        start_rev = np.random.uniform(0, max(0, total_revs_in_file - 13))
        start_sample = int(start_rev * samples_per_rev)
        length_revs = np.random.randint(10, 14) 
        offset = np.random.randint(0, samples_per_rev)
        
        cutoff_norm = np.random.uniform(0.1, 0.4)
        amplitude = 0.20 
        
        for r in range(length_revs):
            pos = start_sample + r * samples_per_rev + offset
            if pos < N:
                kernel_len = 100
                impulse = np.zeros(kernel_len)
                impulse[0] = amplitude
                b, a = signal.butter(2, cutoff_norm, btype='low')
                click_pulse = signal.lfilter(b, a, impulse)
                end_pos = min(pos + kernel_len, N)
                len_paste = end_pos - pos
                click_track[pos:end_pos] += click_pulse[:len_paste]
                
    return click_track

def generate_hiss(N, fs):
    white_noise = np.random.normal(0, 1, N)
    
    b, a = signal.iirpeak(1000, 5.0, fs=fs)
    
    nyq = 0.5 * fs
    low = 500 / nyq
    high = 2000 / nyq
    b, a = signal.butter(4, [low, high], btype='band') 
    
    hiss = signal.lfilter(b, a, white_noise)
    
    return hiss

def apply_distortion(data, Bloud=3.0, Bsoft=2.0):

    out = np.tanh(Bloud * data)
    return out

def main():
    input_wav = '669342_source.wav'
    output_wav = '669342_phonograph.wav'
    
    if not os.path.exists(input_wav):
        print(f"Error: {input_wav} not found.")
        return

    fs, data = wav.read(input_wav)
    
    if data.dtype == np.int16:
        data = data.astype(float) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(float) / 2147483648.0
    else:
        data = data.astype(float)
        
    if len(data.shape) > 1:
        data = np.mean(data, axis=1) 

    N = len(data)

    distorted_pitch = apply_wow_and_flutter(data, fs)
    
    rms = np.sqrt(np.mean(distorted_pitch**2))
    target_rms = 0.5 
    if rms > 0:
        distorted_pitch = distorted_pitch * (target_rms / rms)
        
    distorted_signal = apply_distortion(distorted_pitch, Bloud=3.0)
    
    clicks = generate_clicks(N, fs)
    noisy_signal = distorted_signal + clicks
    
    hiss = generate_hiss(N, fs)
    
    sig_power = np.mean(noisy_signal**2)
    hiss_power_raw = np.mean(hiss**2)
    
    if sig_power > 0 and hiss_power_raw > 0:
        target_hiss_power = sig_power / (10**(23/10))
        scale_factor = np.sqrt(target_hiss_power / hiss_power_raw)
        hiss = hiss * scale_factor
        
    noisy_signal = noisy_signal + hiss
    b, a = design_bandpass_filter(fs)
    final_signal = signal.lfilter(b, a, noisy_signal)
    
    max_val = np.max(np.abs(final_signal))
    if max_val > 0:
        final_signal = final_signal / max_val * 0.9
        
    data_out = (final_signal * 32767).astype(np.int16)
    wav.write(output_wav, fs, data_out)

if __name__ == "__main__":
    main()