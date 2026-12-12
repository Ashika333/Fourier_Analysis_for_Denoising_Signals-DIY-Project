'''
Here I am denoising a sationary signal, 1.e, the frequency are time independent.
-Therefore we will apply DFT to the entire signal at once.
-Then we filter the frequency by observing their power spectral density (PSD) by setting a threshold
-Finally we apply inverse DFT to get the filtered time signal.
'''
import math
import numpy as np
import matplotlib.pyplot as plt
from My_Library import *

plt.rcParams['figure.figsize'] = [10, 6]
plt.rcParams.update({'font.size': 12})

########## function for finding the DFT of a signal #############
def my_DFT(signal):
    #signal is the list containing discrete points of our signal each seperated by equal dt interval
    N = len(signal)
    f_hat=[]#list for storing the fourier co-efficients of all the N discrete points in our signal
    for i in range(N):
        real_val=0
        imag_val=0
        for j in range(N):
            theeta=(2*math.pi*i*j)/N
            val=signal[j]
            val_r = val.real if isinstance(val, complex) else val
            val_im = val.imag if isinstance(val, complex) else 0.0
            real_val+=val_r*math.cos(theeta)+val_im*math.sin(theeta)
            imag_val+=val_im*math.cos(theeta)-val_r*math.sin(theeta)
        f_hat.append(complex(real_val,imag_val))
    return f_hat

def my_IDFT(f_hat):
    # for doing the inverse Dft we use this
    N=len(f_hat)
    signal_ft=[]
    for i in range(N):
        real_val=0
        imag_val=0
        for j in range(N):
            theeta=(2*math.pi*i*j)/N
            val=f_hat[j]
            val_r = val.real if isinstance(val, complex) else val
            val_im = val.imag if isinstance(val, complex) else 0.0
            real_val+=val_r*math.cos(theeta)-val_im*math.sin(theeta)
            imag_val+=val_r*math.sin(theeta)+val_im*math.cos(theeta)
        # dividing by N as per IDFT formula
        signal_ft.append(real_val/N) #imaginary part should be ~0 for real inputs, so no need to consider
    return signal_ft
    
# ---------------------------
# create a simple signal with multiple frequencies + noise
# ---------------------------
dt = 0.001
t = np.arange(0, 1, dt)
n = len(t) # number of samples
print(f"Number of samples: {n}")

# original clean signal: sum of sinusoids
f_clean = np.sin(2 * np.pi * 50* t) + np.sin(2 * np.pi * 120* t) + np.cos(2 * np.pi * 80 * t)

# noisy signal
np.random.seed(0)  # reproducible
f = f_clean + 2.5 * np.random.randn(n)

#---------------------------
#creating other noisy using LCG_rand function from My_Library.py
#---------------------------
rand_list=LCG_rand(3,a=1103515245, c=12345, m=32768,k=5,num_iter=1000)#len(rand_list)=n=no.of samples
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
#let's create another noisy signal using this gauss_rand_list
f2 = f_clean + 2.5 * np.array(gauss_rand_list)
###############################################################
# plot time signals
plt.figure(figsize=(10, 10))

plt.subplot(2, 1, 1)
plt.plot(t, f, color='c', linewidth=1.2, label='Noisy signal')
plt.plot(t, f_clean, color='k', linewidth=1.5, label='Clean signal')
plt.xlim(t[0], t[-1])
plt.xlabel('Time [s]')
plt.ylabel('Amplitude')
plt.legend()
plt.title('Time domain signals (clean vs noisy)')
plt.show()

plt.subplot(2, 1, 2)
plt.plot(t, f2, color='m', linewidth=1.2, label='Noisy signal (LCG-> Box-Muller)')
plt.plot(t, f_clean, color='k', linewidth=1.5, label='Clean signal')
plt.xlim(t[0], t[-1])
plt.xlabel('Time [s]')
plt.ylabel('Amplitude')
plt.legend()
plt.title('Time domain signals (clean vs noisy)')
plt.show()

# ---------------------------
# Applying DFT to the noisy signal
# ---------------------------
fhat = my_DFT(f)
fhat2 = my_DFT(f2)    
# computing Power Spectral Density and divide by N as it is for per freq bins
PSD = np.array([ (c.real**2 + c.imag**2) / n for c in fhat ])#is actually square magnitude of f_hat/n
PSD2 = np.array([ (c.real**2 + c.imag**2) / n for c in fhat2 ])
# Frequency axis (Hz)
freq = (1.0 / (dt * n)) * np.arange(n)   # (fs/n) * [0, 1, 2, ..., n-1])

# only plotting first half of the spectrum (no point plotting other part;nyquist criterion)
L = np.arange(1, int(np.floor(n/2)), dtype=int)

# plot time & PSD for the f noisy signal
fig, axes = plt.subplots(2, 1, figsize=(12,10))
axes[0].plot(t, f, color='c', linewidth=1.2, label='Noisy signal')
axes[0].plot(t, f_clean, color='k', linewidth=1.5, label='Clean signal')
axes[0].set_xlim(t[0], t[-1])
axes[0].set_xlabel('Time [s]')
axes[0].set_ylabel('Amplitude')
axes[0].legend()
axes[0].set_title('Time domain')

axes[1].plot(freq[L], PSD[L], color='c', linewidth=1.2)
axes[1].set_xlim(freq[L[0]], freq[L[-1]])
axes[1].set_xlabel('Frequency [Hz]')
axes[1].set_ylabel('Power')
axes[1].set_title('Power Spectral Density (PSD)')
plt.tight_layout()
plt.show()

# plot time & PSD for the f2 noisy signal
fig, axes = plt.subplots(2, 1, figsize=(12,10))
axes[0].plot(t, f2, color='m', linewidth=1.2, label='Noisy signal (LCG-> Box-Muller)')
axes[0].plot(t, f_clean, color='k', linewidth=1.5, label='Clean signal')
axes[0].set_xlim(t[0], t[-1])
axes[0].set_xlabel('Time [s]')
axes[0].set_ylabel('Amplitude')
axes[0].legend()
axes[0].set_title('Time domain')

axes[1].plot(freq[L], PSD2[L], color='m', linewidth=1.2)
axes[1].set_xlim(freq[L[0]], freq[L[-1]])
axes[1].set_xlabel('Frequency [Hz]')
axes[1].set_ylabel('Power')
axes[1].set_title('Power Spectral Density (PSD)')
plt.tight_layout()
plt.show()

# ---------------------------
#thresholding to filter in frequency domain
# ---------------------------
threshold = 100.0
indices = np.array([1 if PSD[i] > threshold else 0 for i in range(n)], dtype=int)
indices2 = np.array([1 if PSD2[i] > threshold else 0 for i in range(n)], dtype=int)

PSDclean = PSD * indices
PSDclean2 = PSD2 * indices2
fhat_filtered = [ complex(fhat[i].real * indices[i], fhat[i].imag * indices[i]) for i in range(n) ]
fhat_filtered2 = [ complex(fhat2[i].real * indices2[i], fhat2[i].imag * indices2[i]) for i in range(n) ]

# apply inverse DFT to get the filtered signal
ffilt = my_IDFT(fhat_filtered)   
ffilt2 = my_IDFT(fhat_filtered2)

# ---------------------------
# plot results: time domain and PSD comparison for both noisy signals
# ---------------------------
# plot for first noisy signal which is the inbuilt gaussian noise
fig, axes = plt.subplots(3, 1, figsize=(10,10))

axes[0].plot(t, f, color='c', linewidth=1.2, label='Noisy signal')
axes[0].plot(t, f_clean, color='k', linewidth=1.5, label='Clean signal')
axes[0].set_xlim(t[0], t[-1])
axes[0].set_xlabel('Time [s]')
axes[0].set_ylabel('Amplitude')
axes[0].legend()
axes[0].set_title('Original signals')

axes[1].plot(t, ffilt, color='k', linewidth=1.5, label='Filtered signal')
axes[1].set_xlim(t[0], t[-1])
axes[1].set_ylim(-10,10)
axes[1].set_xlabel('Time [s]')
axes[1].set_ylabel('Amplitude')
axes[1].legend()
axes[1].set_title('Filtered signal (after IDFT)')

axes[2].plot(freq[L], PSD[L], color='c', linewidth=1.2, label='Noisy PSD')
axes[2].plot(freq[L], PSDclean[L], color='k', linewidth=1.2, label='Filtered PSD')
axes[2].set_xlim(freq[L[0]], freq[L[-1]])
axes[2].set_xlabel('Frequency [Hz]')
axes[2].set_ylabel('Power')
axes[2].legend()
axes[2].set_title('PSD: before and after filtering')

plt.tight_layout()
plt.show()
# plot for second noisy signal which is the LCG-> Box-Muller generated gaussian noise
fig, axes = plt.subplots(3, 1, figsize=(10, 10))

axes[0].plot(t, f2, color='m', linewidth=1.2, label='Noisy signal (LCG-> Box-Muller)')
axes[0].plot(t, f_clean, color='k', linewidth=1.5, label='Clean signal')
axes[0].set_xlim(t[0], t[-1])
axes[0].set_xlabel('Time [s]')
axes[0].set_ylabel('Amplitude')
axes[0].legend()
axes[0].set_title('Original signals')

axes[1].plot(t, ffilt2, color='k', linewidth=1.5, label='Filtered signal (LCG-> Box-Muller)')
axes[1].set_xlim(t[0], t[-1])
axes[1].set_ylim(-10,10)
axes[1].set_xlabel('Time [s]')
axes[1].set_ylabel('Amplitude')
axes[1].legend()
axes[1].set_title('Filtered signal (after IDFT)')

axes[2].plot(freq[L], PSD2[L], color='m', linewidth=1.2, label='Noisy PSD')
axes[2].plot(freq[L], PSDclean2[L], color='k', linewidth=1.2, label='Filtered PSD')
axes[2].set_xlim(freq[L[0]], freq[L[-1]])
axes[2].set_xlabel('Frequency [Hz]')
axes[2].set_ylabel('Power')
axes[2].legend()
axes[2].set_title('PSD: before and after filtering')

plt.tight_layout()
plt.show()

# computing mean-squared error between clean and filtered:
mse_noisy = np.mean((f - f_clean)**2)
print(f"Mean squared error (clean vs noisy): {mse_noisy:.5f}")
mse = np.mean((np.array(ffilt) - f_clean)**2)
print(f"Mean squared error (clean vs filtered): {mse:.5f}")
mse_noisy2 = np.mean((f2 - f_clean)**2)
print(f"Mean squared error (clean vs noisy, LCG-> Box-Muller): {mse_noisy2:.5f}")  
mse2 = np.mean((np.array(ffilt2) - f_clean)**2)
print(f"Mean squared error (clean vs filtered, LCG-> Box-Muller): {mse2:.5f}")
