import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt

def analyze_filter_delay():
    fs = 1000.0       
    T = 1.0           
    t = np.linspace(0, T, int(fs*T), endpoint=False)
    
    f0 = 20.0  
    
    # Generate a Gaussian-modulated cosine (Wavelet-like pulse)
    sigma = 0.05
    center_time = 0.2
    envelope = np.exp(-((t - center_time)**2) / (2 * sigma**2))
    carrier = np.cos(2 * np.pi * f0 * t)
    x = envelope * carrier
    
    # Design an IIR Lowpass Filter (Butterworth)
    order = 4
    fc = 25.0 
    b, a = signal.butter(order, fc, btype='low', fs=fs)
    
    y = signal.lfilter(b, a, x)

    # Compute frequency response
    w, h = signal.freqz(b, a, worN=4096, fs=fs)
    phase = np.unwrap(np.angle(h))
    
    # Phase Delay = -phi(w) / w
    with np.errstate(divide='ignore', invalid='ignore'):
        phase_delay = -phase / (2 * np.pi * w)
        phase_delay[0] = phase_delay[1]
        
    # Group Delay = -d(phi)/dw 
    w_gd, gd_samples = signal.group_delay((b, a), w=4096, fs=fs)
    group_delay = gd_samples / fs
    
    idx_f0 = np.argmin(np.abs(w - f0))
    pd_at_f0 = phase_delay[idx_f0]
    gd_at_f0 = group_delay[idx_f0]
    
    print(f"-"*40)
    print(f"Filter Analysis at Carrier Freq f0 = {f0} Hz")
    print(f"-"*40)
    print(f"Phase Delay (Carrier Shift):  {pd_at_f0*1000:.2f} ms")
    print(f"Group Delay (Envelope Shift): {gd_at_f0*1000:.2f} ms")
    print(f"-"*40)
    print("Explanation:")
    print("Phase Delay determines how much the underlying sinusoidal oscillations are shifted.")
    print("Group Delay determines how much the amplitude envelope (the 'packet') is shifted.")
    
    plt.figure(figsize=(14, 10))
    
    # Plot 1: Phase and Group Delay Spectrum
    plt.subplot(2, 2, 1)
    plt.plot(w, phase_delay * 1000, label='Phase Delay', linewidth=2)
    plt.plot(w_gd, group_delay * 1000, label='Group Delay', linewidth=2, linestyle='--')
    plt.axvline(f0, color='r', linestyle=':', alpha=0.6, label=f'Carrier f0={f0}Hz')
    plt.plot(f0, pd_at_f0*1000, 'bo')
    plt.plot(f0, gd_at_f0*1000, 'go')
    plt.title('Filter Delay Characteristics')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Delay (ms)')
    plt.xlim(0, 100) 
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Full Time Domain Signals
    plt.subplot(2, 2, 2)
    plt.plot(t, x, label='Input Signal (x)', alpha=0.7)
    plt.plot(t, y, label='Output Signal (y)', linewidth=2)
    plt.title('Input vs Output Signals')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Plot 3: Zoomed In - Envelope Shift (Group Delay)
    plt.subplot(2, 2, 3)
    plt.plot(t, np.abs(signal.hilbert(x)), 'b--', alpha=0.4, label='Input Envelope')
    plt.plot(t, np.abs(signal.hilbert(y)), 'r--', alpha=0.4, label='Output Envelope')
    plt.plot(t, x, 'b', alpha=0.3)
    plt.plot(t, y, 'r', alpha=0.3)
    
    # Draw vertical lines for center
    plt.axvline(center_time, color='b', linestyle='-', alpha=0.5, label='Input Center')
    plt.axvline(center_time + gd_at_f0, color='r', linestyle='-', alpha=0.5, label='Theoretical Group Delay')
    
    plt.xlim(center_time - 0.1, center_time + 0.1 + gd_at_f0)
    plt.title('Group Delay: Shift of the Envelope')
    plt.xlabel('Time (s)')
    plt.legend(loc='upper right', fontsize='small')
    plt.grid(True, alpha=0.3)
    
    # Plot 4: Zoomed In - Carrier Shift (Phase Delay)
    plt.subplot(2, 2, 4)
    zoom_center = center_time 
    zoom_width = 0.05
    plt.plot(t, x, 'b', label='Input')
    plt.plot(t, y, 'r', label='Output')
    
    # Mark a zero crossing or peak approximate shift
    plt.xlim(zoom_center, zoom_center + zoom_width)
    plt.title('Phase Delay: Shift of the Carrier Waves')
    plt.xlabel('Time (s)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    analyze_filter_delay()
