import numpy as np
import librosa
import soundfile as sf
import scipy.signal

def read_block(buffer, ptr, size):
    L = len(buffer)
    if ptr + size <= L:
        return buffer[ptr:ptr+size]
    else:
        rem = L - ptr
        return np.concatenate((buffer[ptr:], buffer[:size-rem]))
        
def write_block(buffer, ptr, block):
    size = len(block)
    L = len(buffer)
    if ptr + size <= L:
        buffer[ptr:ptr+size] = block
    else:
        rem = L - ptr
        buffer[ptr:] = block[:rem]
        buffer[:size-rem] = block[rem:]

def fdn_reverb(x, fs, T60=2.0, mix=0.5, damp_factor=0.3):
    """
    Simple 4-channel Feedback Delay Network (FDN) Reverb
    x: input 1D numpy array (mono)
    fs: sampling rate
    T60: reverberation time in seconds
    mix: dry/wet mix (0.0=dry only, 1.0=wet only)
    damp_factor: high-frequency damping (0 = no damping, 1 = full damping)
    """
    delay_times = np.array([0.0433, 0.0593, 0.0761, 0.0917])
    delay_lens = np.round(delay_times * fs).astype(int)
    N = len(delay_lens)
    
    # 4x4 Hadamard matrix for orthogonal feedback 
    H = np.array([
        [1,  1,  1,  1],
        [1, -1,  1, -1],
        [1,  1, -1, -1],
        [1, -1, -1,  1]
    ]) / 2.0
    
    # Gain for length-L delay to decay by 60dB in T60 seconds: g = 0.001 ^ (L / (fs * T60))
    gains = 0.001 ** (delay_lens / (fs * T60))
    delay_lines = [np.zeros(l) for l in delay_lens]
    write_ptrs = np.zeros(N, dtype=int)
    
    # ensure block size is smaller than the shortest delay line
    B = 512
    if B >= np.min(delay_lens):
        B = np.min(delay_lens) - 1
    num_samples = len(x)
    out_wet = np.zeros_like(x)
    
    # Dampening filter state (1-pole lowpass)
    # y[n] = (1-d)*x[n] + d*y[n-1]
    b_lpf = np.array([1.0 - damp_factor])
    a_lpf = np.array([1.0, -damp_factor])
    lpf_states = [np.zeros(1) for _ in range(N)]
    
    blocks = int(np.ceil(num_samples / B))
    
    for k in range(blocks):
        start_idx = k * B
        end_idx = min(start_idx + B, num_samples)
        current_B = end_idx - start_idx
        
        x_block = x[start_idx:end_idx]
        d_out = np.zeros((N, current_B))
        for j in range(N):
            read_ptr = write_ptrs[j]
            d_out[j, :] = read_block(delay_lines[j], read_ptr, current_B)
        for j in range(N):
            filtered, zf = scipy.signal.lfilter(b_lpf, a_lpf, d_out[j, :], zi=lpf_states[j])
            lpf_states[j] = zf
            d_out[j, :] = filtered * gains[j]
        wet_block = np.sum(d_out, axis=0) / np.sqrt(N)
        out_wet[start_idx:end_idx] = wet_block
        
        feedback = H @ d_out
        
        # sum of input and feedback back to the delay line
        for j in range(N):
            input_block = x_block + feedback[j, :]
            write_block(delay_lines[j], write_ptrs[j], input_block)
            write_ptrs[j] = (write_ptrs[j] + current_B) % delay_lens[j]
    y = (1 - mix) * x + mix * out_wet
    max_val = np.max(np.abs(y))
    if max_val > 1.0:
        y = y / max_val
    return y

if __name__ == "__main__":
    file_path = "inkem_vocals.mp3"
    x, fs = librosa.load(file_path, sr=None, mono=True)
    y = fdn_reverb(x, fs, T60=2.5, mix=0.35, damp_factor=0.6)
    out_file = "inkem_vocals_fdn.wav"
    sf.write(out_file, y, fs)
