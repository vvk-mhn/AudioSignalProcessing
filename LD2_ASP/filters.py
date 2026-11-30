import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import firwin, freqz, butter, lfilter

# Filter parameters
fs = 1000 
low_cutoff = 100 
high_cutoff = 400 
numtaps = 51 
order = 4 

# FIR Lowpass Filter Design
fir_coefficients = firwin(numtaps, low_cutoff, fs=fs, pass_zero=True)
# FIR Highpass Filter Design
fir_coefficients_hp = firwin(numtaps, high_cutoff, fs=fs, pass_zero=False)

# IIR Lowpass Filter Design (Butterworth)
b, a = butter(order, low_cutoff / (fs / 2), btype='low')
# IIR Highpass Filter Design (Butterworth)
b_hp, a_hp = butter(order, high_cutoff / (fs / 2), btype='high')

# Compute frequency response
w_fir, h_fir = freqz(fir_coefficients, worN=8000)
w_fir_hp, h_fir_hp = freqz(fir_coefficients_hp, worN=8000)
w_iir, h_iir = freqz(b, a, worN=8000)
w_iir_hp, h_iir_hp = freqz(b_hp, a_hp, worN=8000)

# Plot frequency responses
plt.figure(figsize=(12, 10))

plt.subplot(2, 1, 1)
plt.plot(fs * 0.5 / np.pi * w_fir, np.abs(h_fir), 'b', label='FIR Lowpass')
plt.plot(fs * 0.5 / np.pi * w_iir, np.abs(h_iir), 'r', label='IIR Lowpass')
plt.plot(fs * 0.5 / np.pi * w_fir_hp, np.abs(h_fir_hp), 'g', label='FIR Highpass')
plt.plot(fs * 0.5 / np.pi * w_iir_hp, np.abs(h_iir_hp), 'm', label='IIR Highpass')
plt.title('Frequency Response')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Gain')
plt.legend()
plt.grid()

plt.subplot(2, 1, 2)
plt.plot(fs * 0.5 / np.pi * w_fir, np.angle(h_fir), 'b', label='FIR Lowpass')
plt.plot(fs * 0.5 / np.pi * w_iir, np.angle(h_iir), 'r', label='IIR Lowpass')
plt.plot(fs * 0.5 / np.pi * w_fir_hp, np.angle(h_fir_hp), 'g', label='FIR Highpass')
plt.plot(fs * 0.5 / np.pi * w_iir_hp, np.angle(h_iir_hp), 'm', label='IIR Highpass')
plt.title('Phase Response')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Phase (radians)')
plt.legend()
plt.grid()

plt.tight_layout()
plt.show()

# Comparison notes:
# FIR filters generally have linear phase but may require more coefficients for sharp transitions.
# IIR filters can achieve sharp transitions with fewer coefficients but may introduce phase distortions.

# Example filtering
t = np.linspace(0, 1.0, int(fs), endpoint=False)
# Create a signal with multiple sinusoidal components
signal = np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 120 * t)

# Apply FIR Lowpass filter
filtered_fir = lfilter(fir_coefficients, [1.0], signal)
# Apply IIR Lowpass filter
filtered_iir = lfilter(b, a, signal)

# Apply FIR Highpass filter
filtered_fir_hp = lfilter(fir_coefficients_hp, [1.0], signal)
# Apply IIR Highpass filter
filtered_iir_hp = lfilter(b_hp, a_hp, signal)

plt.figure(figsize=(12, 12))
plt.subplot(5, 1, 1)
plt.plot(t, signal, label='Original Signal')
plt.title('Time Domain Signal')
plt.ylabel('Amplitude')
plt.legend()

plt.subplot(5, 1, 2)
plt.plot(t, filtered_fir, label='Filtered (FIR Lowpass)')
plt.ylabel('Amplitude')
plt.legend()

plt.subplot(5, 1, 3)
plt.plot(t, filtered_iir, label='Filtered (IIR Lowpass)')
plt.ylabel('Amplitude')
plt.legend()

plt.subplot(5, 1, 4)
plt.plot(t, filtered_fir_hp, label='Filtered (FIR Highpass)')
plt.ylabel('Amplitude')
plt.legend()

plt.subplot(5, 1, 5)
plt.plot(t, filtered_iir_hp, label='Filtered (IIR Highpass)')
plt.xlabel('Time [seconds]')
plt.ylabel('Amplitude')
plt.legend()

plt.tight_layout()
plt.show()
