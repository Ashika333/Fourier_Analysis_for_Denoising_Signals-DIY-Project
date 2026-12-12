'''
Here we are denoising non-stationary signal, i.e, with time variant frequency
since frequency is time variant, we can't directly apply DFT to the entire signal to denoise
-Here we frames the signal into small windows(segments) where we can assume frequency is stationary
-Then we will apply DFT nad IDFT to each segment to get pSD
-PSD of each frame is stoed and then set a threshold, then denoise it
-Then we will reconstruct the signal by applying IDFT on each frame and overlap them
-Applied Hann window to avoid frequency leakage at the edges of each frame
-Produced plots and calculated MSE to compare the denoised signal with original clean signal
'''

import math
import numpy as np
import matplotlib.pyplot as plt
from My_Library import *

plt.rcParams['figure.figsize'] = [10, 5]
plt.rcParams.update({'font.size': 12})

def my_DFT(signal):
    """Compute the DFT of signal 
    """
    N = len(signal)
    f_hat = []
    for k in range(N):
        real_val = 0.0
        imag_val = 0.0
        for n in range(N):
            theta = (2.0 * math.pi * k * n) / N
            val = signal[n]
            val_r = val.real if isinstance(val, complex) else val
            val_im = val.imag if isinstance(val, complex) else 0.0
            # multiply val by e^{-j theta} (DFT convention used in the original code)
            real_val += val_r * math.cos(theta) + val_im * math.sin(theta)
            imag_val += val_im * math.cos(theta) - val_r * math.sin(theta)
        f_hat.append(complex(real_val, imag_val))
    return f_hat


def my_IDFT(f_hat):
    '''For computing the inverse DFT, Input are the fourier coefficients'''
    N = len(f_hat)
    signal_recon = [] #
    for n in range(N):
        real_val = 0.0
        imag_val = 0.0
        for k in range(N):
            theta = (2.0 * math.pi * k * n) / N
            val = f_hat[k]
            val_r = val.real if isinstance(val, complex) else val
            val_im = val.imag if isinstance(val, complex) else 0.0
            # multiply coefficient by e^{+j theta} (IDFT)
            real_val += val_r * math.cos(theta) - val_im * math.sin(theta)
            imag_val += val_r * math.sin(theta) + val_im * math.cos(theta)
        # divide by N as per IDFT formula
        signal_recon.append(real_val / N)
    return signal_recon

#------------------------Creating Gaussian like noise manually using LCG and Box-Muller------------------------
# Using lcd_rand from My_libray.py, I ll generate random numbers btw 0 and 1, since all numbers have equal probability to appear, 
# hence this random numbers generated can be treted as a uniform didtribution and then move forward to aplly Box-Muller to convert uniform distribution to Gaussian distribution
rand_list=LCG_rand(3,a=1103515245, c=12345, m=32768,k=5,num_iter=1000)#len(rand_list)=n=no.of samples, this is list of random no.s btw 0 and 1
# choose num_iter for the LCG_rand such that length of rand_list equals to no.of samples in our signal
#print(f"length of my random list: {len(rand_list)}")
# Now I ll aplly Box muller approach to generate normal distribution from the rand_list
def LCG_to_gauss_rand(U):
    """
    U=output list of  LCG_rand()
    """
    U2 = U.copy()      # make a copy to avoid modifying the original list
    if len(U2) % 2 == 1:
        U2.append(U2[0])     #to make it even length
    Z = []#list to store the generated Gaussian random numbers
    for i in range(0, len(U2), 2):
        u1 = U2[i]
        u2 = U2[i+1]

        # to avoid log(0) situation
        if u1 <= 0.0:
            u1 = 1e-12

        r = math.sqrt(-2.0 * math.log(u1))
        theta = 2.0 * math.pi * u2

        z1 = r * math.cos(theta)
        z2 = r * math.sin(theta)

        Z.append(z1)
        Z.append(z2)

    return Z[:len(U)] #to make sure the length is same as input U

gauss_rand_list=LCG_to_gauss_rand(rand_list) #contains list of gaussian random numbers

# ------------------ Signal generation ------------------------------------
def make_test_signal(fs=1000, T=1.0, noise_scale=1.5, seed=0):
    """Create a non-stationary signal (chirp + short burst) and add white noise.
    Returns t, clean_signal, noisy_signal, fs
    """
    dt = 1.0 / fs
    t = np.arange(0.0, T, dt)
    # linear chirp from 50 -> 400 Hz
    f_start = 50.0
    f_end = 400.0
    k = (f_end - f_start) / T
    phase = 2.0 * np.pi * (f_start * t + 0.5 * k * t**2)# 2.0 * np.pi * (50 + 0.5 * 350*t) * t)
    chirp = np.sin(phase)

    # short tone burst at 300 Hz centered at 0.5s lasting 0.1s
    tone_freq = 300.0
    burst = np.zeros_like(t)
    # we are doing boolean masking, "True where our given conditions hold"
    mask = (t >= 0.45) & (t <= 0.55) #this will insert "True" at postions of t btw 0.45 and 0.55
    burst[mask] = np.sin(2.0 * np.pi * tone_freq * t[mask])# at 0.45<=t<=0.55 we will ahve 300 Hz sin wave

    clean = chirp + burst

    # additive white Gaussian noise
    rng = np.random.RandomState(seed)
    #-------------------TESTING FOR BOTH USING INBUILT GAUSSIAN NOISE AND OUR GENERATED GAUSSIAN NOISE-------------------
    #noise = noise_scale * rng.randn(len(t)) 
    noise = noise_scale * np.array(gauss_rand_list)  #using our generated gaussian random no.s 
    
    #both are given same variable name, bcz both are not running together, with our choice we will choose to run,
    # this is done to avoid writing more lines of code again.
    #----------------------------------------------------------------------------------------------------------------------
    noisy = clean + noise
    return t, clean, noisy, fs


# ------------------ STFT Denoising ---------------------------------------#
def stft_denoise(noisy, fs, win_duration=0.064, overlap=0.5, threshold_factor=6.0):
    '''
    Here we are going to perform frame by frame fourier transform of our signal
    noisy: array of signal samples that are combination of both original signal and noise
    fs: no.of samples per second
    win_duration=length of the each frame window in seconds
    overlap=fraction of overlap btw consecutive windows
    threshold_factor: factor by which median psd is multiplied to get the threshold for filtering
    '''
    n = len(noisy)
    dt = 1.0 / fs
    # window params
    win_size = int(round(win_duration * fs))# No. of samples in the windows
    win_size = max(8, win_size)  # to ensure minimum 8 samples will be there in window irrespective to chosen fs
    hop_size = int(round(win_size * (1.0 - overlap)))#sample size btw consecutive windows
    hop_size = max(1, hop_size)# sample size should be at least 1, to avoid zero hop==> infinite loop

    # Hann window (explicit formula)
    window = np.array([0.5 * (1.0 - math.cos((2.0 * math.pi * i) / (win_size - 1))) for i in range(win_size)])

    # frame count & padding
    num_frames = int(math.ceil((n - win_size) / hop_size)) + 1 #total no.of frames we will have to go through such that we cover all our samples
    pad_amount = (num_frames - 1) * hop_size + win_size - n #no.of extra smaples=0 to be added in the last frame to make its length equals to the win_size
    
    for i in range(pad_amount):
        noisy = np.append(noisy,0.0)
    noisy_padded = noisy # array with all samples in the noisy signal + the newly added extra zeros as samples into that last window frame

    recon = np.zeros_like(noisy_padded)# to store the reconstructed signal
    window_sum = np.zeros_like(noisy_padded)#to find the squared window sum at all position after all the fram overaps

    psd_frames = [] #list to store power spectral density of each frame and is stored for each frame as an array, and basically psd_frames is a matrix form

    freq_axis = (1.0 / (dt * win_size)) * np.arange(win_size) #fund_freq=1/T=1/(N*dt), freq in axis are harmonics of fend_freq, max-harmonic=win_size-1

    # frame loop
    for i in range(num_frames):
        start = i * hop_size
        stop = start + win_size
        frame = noisy_padded[start:stop].copy() #thus frame with the signal samples at corresponding postion is made
        if len(frame) < win_size:
            for i in range(win_size - len(frame)):
                frame = np.append(frame,0.0)

        # analysis window done to avoid the frequwncy leakage at the edges of the frame
        frame_win = frame * window #our window is the Hann window

        # DFT
        X = my_DFT(frame_win)

        # computing Power Spectral Density and divide by N as it is for per freq bins
        PSD = np.array([(c.real**2 + c.imag**2) / (win_size) for c in X])
        psd_frames.append(PSD[:win_size//2])# later we will use this for spectrogram plotting

        # thresholding
        noise_floor = np.median(PSD)
        threshold = threshold_factor * noise_floor #this threshold help in filtering out the noise components
        mask = PSD >= threshold

        # apply mask to complex spectrum of Fourier coefficients; process of filtering
        X_filtered = [complex(X[k].real * mask[k], X[k].imag * mask[k]) for k in range(len(X))]

        # inverse DFT to reconstruct the frame with the denoised effect
        frame_rec = my_IDFT(X_filtered)
        frame_rec = np.array(frame_rec)

        # synthesis:overlps are added after windowing once more
        frame_rec_win = frame_rec * window #again we multiplied the windoe fnctn
        recon[start:stop] += frame_rec_win
        window_sum[start:stop] += window**2

    # normalize by window-squared sum to correct the amplitude where windows overlaps
    eps = 1e-12 # to avoid division by zero
    recon_normalized = recon / (window_sum + eps)
    recon_final = recon_normalized[:n] #to remove the extra zero added part which was not part of actual signal and this is the final denoised signal

    # for spectrogram plotting
    psd_matrix = np.array(psd_frames).T  # freq_bins x time_frames (positive half)
    time_frames = (np.arange(num_frames) * hop_size + win_size / 2.0) / fs# contains the cental time of each frame
    freqs = freq_axis[:win_size//2]

    return recon_final, psd_matrix, freqs, time_frames


################ PRINTING THE RESULTS AND PLOTTING #########################
# make signal
t, clean_signal, noisy_signal, fs = make_test_signal(fs=1000, T=1.0, noise_scale=1.5, seed=0)

# Nyquist check (mention in report)
nyquist = fs / 2.0
print(f"Sampling rate = {fs} Hz, Nyquist = {nyquist} Hz. Ensure your signal components < Nyquist.")

# run denoising part
recon, psd_matrix, freqs, time_frames = stft_denoise(noisy_signal, fs,
                                                         win_duration=0.064,
                                                         overlap=0.5,
                                                         threshold_factor=8)

# compute smean squared errors
mse_noisy = np.mean((noisy_signal - clean_signal)**2)
mse_denoised = np.mean((recon - clean_signal)**2)
print(f"MSE noisy vs clean: {mse_noisy:.4f}")
print(f"MSE denoised vs clean: {mse_denoised:.4f}")

# ----- Plots -----------------------------------------------------------
# 1. Time-domain comparison (separate subplots)
plt.figure(figsize=(10, 10))

plt.subplot(3, 1, 1)
plt.plot(t, clean_signal, label='clean')
plt.xlabel('Time [s]')
plt.ylabel('Amplitude')
plt.title('Clean signal')
plt.xlim(0, t[-1])

plt.subplot(3, 1, 2)
plt.plot(t, noisy_signal, label='noisy')
plt.xlabel('Time [s]')
plt.ylabel('Amplitude')
plt.title(f'Noisy signal (MSE noisy={mse_noisy:.3f})')
plt.xlim(0, t[-1])

plt.subplot(3, 1, 3)
plt.plot(t, recon, label='denoised')
plt.xlabel('Time [s]')
plt.ylabel('Amplitude')
plt.title(f'Denoised signal (MSE denoised={mse_denoised:.3f})')
plt.xlim(0, t[-1])

plt.tight_layout()
plt.show()

# 2. Spectrogram (PSD in dB)
plt.figure()
S_db = 10.0 * np.log10(psd_matrix + 1e-12)
plt.imshow(S_db, aspect='auto', origin='lower', extent=[time_frames[0], time_frames[-1], freqs[0], freqs[-1]])
plt.xlabel('Time [s]')
plt.ylabel('Frequency [Hz]')
plt.title('Noisy signal spectrogram (frame-wise PSD, dB)')
plt.colorbar(label='Power (dB)')
plt.tight_layout()
plt.show()

# 3. Mask visualization (recompute mask per frame to show kept bins)
win_size = int(round(0.064 * fs))
hop_size = win_size // 2
mask_matrix = []
# rebuild masks (same logic as in stft_denoise)
for i in range(len(time_frames)):
    start = i * hop_size
    stop = start + win_size
    #######################################
    if stop <= len(noisy_signal):
        frame = noisy_signal[start:stop]
    else:
        frame = noisy_signal[start:]
        for i in range(stop - len(noisy_signal)):
            frame = np.append(frame,0.0)
    window = np.array([0.5 * (1.0 - math.cos((2.0 * math.pi * j) / (win_size - 1))) for j in range(win_size)])
    frame_win = frame * window
    X = my_DFT(frame_win)
    PSD = np.array([(c.real**2 + c.imag**2) / win_size for c in X])
    noise_floor = np.median(PSD)
    threshold = 6.0 * noise_floor
    mask_matrix.append(PSD[:win_size//2] >= threshold)
mask_matrix = np.array(mask_matrix).T

plt.figure()
plt.imshow(mask_matrix, aspect='auto', origin='lower', extent=[time_frames[0], time_frames[-1], freqs[0], freqs[-1]])
plt.xlabel('Time [s]')
plt.ylabel('Frequency [Hz]')
plt.title('Mask (1=kept bin, 0=suppressed) per frame')
plt.colorbar(label='Mask value')
plt.tight_layout()
plt.show()

# 4. Zooming around the transient burst part for clearer visual
zoom_mask = (t >= 0.42) & (t <= 0.62)
plt.figure()
plt.plot(t[zoom_mask], clean_signal[zoom_mask], label='clean')
plt.plot(t[zoom_mask], noisy_signal[zoom_mask], label='noisy')
plt.plot(t[zoom_mask], recon[zoom_mask], label='denoised')
plt.xlabel('Time [s]')
plt.ylabel('Amplitude')
plt.title('Zoom around transient burst')
plt.legend()
plt.tight_layout()
plt.show()

############################################################################
#---------------------PLEASE NOTE -----------------------------
#In this part, I have provided option to choose between using inbuilt Gaussian noise generator and our own generated Gaussian noise using LCG and Box-Muller
#In the make_test_signal() function, you will find both options use one at a time by commenting the other one
#----------------------THANK YOU------------------------------
############################################################################