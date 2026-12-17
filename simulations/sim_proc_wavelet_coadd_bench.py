# -*- coding: utf-8 -*-
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'functions'))
# work in this script's folder, where its data files are (as Spyder's Run does)
os.chdir(os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd())
import numpy as np
import functions as proc
import simpson as simproc
import wavelet_denoise as wave
import matplotlib.pyplot as plt
import matplotlib as mpl
import time
start_time = time.time()

ph = [478, 92160, 0, 0]  # autophase on the reference (2026); was [558.67, 92160.09, 0, 0] for the 2021 reader's frequency-reversed data
zf = 2**14 #optional larger 0-fill

##Get reference with no noise
R2 = 0.02 #fake R2 global, unitless
name = 'Sn_CPMG_id.fid'
fidref,SW = simproc.read(name, plot='no') #no noise ref for SSIM
fidref = simproc.scale_decay(fidref, SW, lb=R2)
#sys.exit()
fidref= simproc.coadd(fidref, 512, 50)
specref = proc.phase(proc.fft(fidref,zf),ph)

noisey = [ 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
kk = len(noisey)

freq = simproc.freqaxis(specref,SW)
# SNR points from Sn_CPMG_id.tcl (119Sn, aniso -658.6 ppm, eta 0, 223.7 MHz): the CSA horn at
# +73.7 kHz and the plateau at the edge, -147.3 kHz. Highest reference point within 2 kHz,
# so the points sit on spikelets. (Until 2026: -73.2 and +145.5 kHz, the same points on the 2021 reader's
# frequency-reversed spectrum, which returned imag + i*real.)
w = simproc.nearest(freq, 71.7), simproc.nearest(freq, 75.7)
a = w[0] + int(np.argmax(np.real(specref[w[0]:w[1]])))
w = simproc.nearest(freq, -147.3), simproc.nearest(freq, -145.3)
b = w[0] + int(np.argmax(np.real(specref[w[0]:w[1]])))

j = int(len(specref)/2)  # SSIM_*_low: the low-frequency half (freq ascends)

snrpin = np.zeros(kk)
snrpout = np.zeros(kk)
SSIMin = np.zeros(kk)
SSIMout = np.zeros(kk)
SSIMinlow = np.zeros(kk)
SSIMoutlow = np.zeros(kk)
specrecon = np.zeros((len(specref),kk),dtype='complex64')
specin = np.zeros((len(specref),kk),dtype='complex64')
for i in range(kk):
    fidn,SW = simproc.read(name, plot='no') #noisey FID
    fidn = simproc.scale_decay(fidn, SW, lb=R2)
    fid = simproc.noise(fidn,noisey[i])
    fid = simproc.coadd(fid, 512, 50)
    spec = proc.phase(proc.fft(fid,zf),ph)
    specin[:,i] = spec
    
    snrpin[i] = simproc.snrp(spec,a,b) 
    SSIMin[i] = simproc.ssim(specref,spec) 
    SSIMinlow[i] = simproc.ssim(specref[:j],spec[:j])

    specrecon[:,i], coeffin, coeffs = wave.wavelet_denoise(7, np.real(spec), 0, wave = 'bior2.2', threshold = 'mod', alpha = 0)

    SSIMout[i] = simproc.ssim(specref,specrecon[:,i])
    SSIMoutlow[i] = simproc.ssim(specref[:j],specrecon[:j,i])
    snrpout[i] = simproc.snrp(specrecon[:,i],a,b)
    
    print(i)
    del fid

##Plotting
mpl.rcParams['font.family'] = "arial"
mpl.rcParams['font.size'] = 14

plt.figure(1)
for i in range(len(snrpin)):
    plt.plot(freq,np.flipud(np.real(specin[:,i]) - i*np.max(np.real(specin[:,i]))), label = 'SNRpp_in = %.1f , SSIM_in = %.4f' % (snrpin[i],SSIMin[i]))
plt.legend(loc='upper right')
plt.title('Noisey Spectra')
plt.gca().invert_xaxis()
plt.xlabel('Frequency (kHz)')
plt.xlim((130,-200))
plt.yticks([])
plt.legend(loc='upper right')
plt.minorticks_on()

plt.figure(2)
for i in range(len(snrpin)):
    plt.plot(freq,np.flipud(np.real(specrecon[:,i]) - i*np.max(np.real(specrecon[:,i]))), label = 'SNRpp_out = %.1f , SSIM_out = %.4f' % (snrpout[i],SSIMout[i]))
plt.legend(loc='upper right')
plt.title('Denoised Spectra')
plt.gca().invert_xaxis()
plt.xlabel('Frequency (kHz)')
plt.xlim((130,-200))
plt.yticks([])
plt.legend(loc='upper right')
plt.minorticks_on()


##Table of results
data=[]
for i in range(len(snrpin)):
    data.append( ["%.1f"%snrpin[i],"%.1f"%snrpout[i], "%.4f"%SSIMin[i], "%.4f"%SSIMout[i]] )
# create header
head = ['SNRpp_in','SNRpp_out', 'SSIM_in', 'SSIM_out', 'SSIM_in_low', 'SSIM_out_low']
# display table
cells = [[f"{v:.4f}" if isinstance(v, float) else str(v) for v in row] for row in data]
widths = [max([len(str(h))] + [len(r[c]) for r in cells if c < len(r)]) for c, h in enumerate(head)]
print("  ".join(str(h).rjust(w) for h, w in zip(head, widths)))
for r in cells:
    print("  ".join(v.rjust(w) for v, w in zip(r, widths)))

print('Finished!')
print("-- %5.5f s Run Time --" % (time.time() - start_time))