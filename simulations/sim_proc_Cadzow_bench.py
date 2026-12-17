# -*- coding: utf-8 -*-
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'functions'))
# work in this script's folder, where its data files are (as Spyder's Run does)
os.chdir(os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd())
import numpy as np
import functions as proc
import simpson as simproc
import matplotlib.pyplot as plt
import matplotlib as mpl
import time
start_time = time.time()

T2 = 0.1 #fake T2 global, unitless
fid,SW = simproc.read('Sn_CPMG_id.fid', plot='no')
fid = simproc.scale_decay(fid, SW, lb=T2)

ph = [478, 92160, 0, 0]  # autophase on the reference (2026); was [558.67, 92160.09, 0, 0] for the 2021 reader's frequency-reversed data
gb = 16 ##Amount of global gaussian broadening for coadd

fid = simproc.coadd(fid, 512, 50)
fidref = proc.gauss( fid , lb = gb )
specref = proc.phase(proc.fft(fidref),ph)

freq = simproc.freqaxis(specref,SW)  # was 1e6, which doubled every frequency
# SNR points from Sn_CPMG_id.tcl (119Sn, aniso -658.6 ppm, eta 0, 223.7 MHz): the CSA horn at
# +73.7 kHz and the plateau at the edge, -147.3 kHz. Highest reference point within 2 kHz,
# so the points sit on spikelets. (Until 2026: -73.2 and +145.5 kHz, the same points on the 2021 reader's
# frequency-reversed spectrum, which returned imag + i*real.)
w = simproc.nearest(freq, 71.7), simproc.nearest(freq, 75.7)
a = w[0] + int(np.argmax(np.real(specref[w[0]:w[1]])))
w = simproc.nearest(freq, -147.3), simproc.nearest(freq, -145.3)
b = w[0] + int(np.argmax(np.real(specref[w[0]:w[1]])))

kk = 8 ##Number of noisy data points

snrpin = np.zeros(kk); snrpout =  np.zeros(kk); snrin =  np.zeros(kk)
snrout =  np.zeros(kk);SSIMin =  np.zeros(kk) ; SSIMout =  np.zeros(kk); res =  np.zeros(kk)
specrecon = np.zeros((len(specref),kk),dtype='complex64')
specin = np.zeros((len(specref),kk),dtype='complex64')
for i in range(kk):
    fid,SW = simproc.read('Sn_CPMG_id.fid', plot='no') #dup for coadd
    fid = simproc.scale_decay(fid, SW, lb=T2)
    fid = simproc.noise(fid,(i+1)*0.1)
    fid = simproc.coadd(fid, 512, 50)                   #dup for coadd
    fid2 = np.copy(fid) #dup for coadd
    fid = proc.gauss(fid, lb = gb)
    spec = proc.phase(proc.fft(fid),ph)
    specin[:,i] = spec
    
    snrpin[i] = simproc.snrp(spec,a,b) 
    snrin[i] = proc.snr(spec,j=0)
    SSIMin[i] = simproc.ssim(specref,spec) #problem here that spec is not GB'd

    fidrecon = proc.cadzow(fid2, p=35) ##Slow Cadzow
    fidrecon = proc.gauss(fidrecon,gb)
    
    specrecon[:,i] = proc.phase(proc.fft(fidrecon),ph)
    snrpout[i] = simproc.snrp(specrecon[:,i],a,b)
    SSIMout[i] = simproc.ssim(specref,specrecon[:,i])
    

c = SSIMin[0] - 1
SSIMin -= c; SSIMout -= c

######Plotting Stuff
mpl.rcParams['font.family'] = "arial"
mpl.rcParams['font.size'] = 14

plt.figure(1)
for i in range(len(snrin)):
    plt.plot(freq,np.real(np.flipud(specin[:,i])) - i*np.max(np.real(specin[:,i])), label = 'SNRpp_in = %.1f , SSIM_in = %.4f' % (snrpin[i],SSIMin[i]))
plt.legend(loc='upper right')
plt.title('Noisy Spectra')
plt.xlabel('Frequency (kHz)')
plt.xlim((250, -400))
plt.minorticks_on()
plt.yticks([])

plt.figure(2)
for i in range(len(snrin)):
    plt.plot(freq,np.real(np.flipud(specrecon[:,i])) - i*np.max(np.real(specrecon[:,i])), label = 'SNRpp_out = %.1f , SSIM_out = %.4f' % (snrpout[i],SSIMout[i]))
plt.legend(loc='upper right')
plt.title('Denoised Spectra')
plt.xlabel('Frequency (kHz)')
plt.xlim((250, -400))
plt.minorticks_on()
plt.yticks([])

##Table SNR peak-peak
data=[]
for i in range(len(snrin)):
    data.append( ["%.1f"%snrpin[i], "%.1f"%snrpout[i], "%.4f"%SSIMin[i],  "%.4f"%SSIMout[i]] )
# create header
head = ['SNRpp_in', 'SNRpp_out', 'SSIM_in', 'SSIM_out']
# display table
cells = [[f"{v:.4f}" if isinstance(v, float) else str(v) for v in row] for row in data]
widths = [max([len(str(h))] + [len(r[c]) for r in cells if c < len(r)]) for c, h in enumerate(head)]
print("  ".join(str(h).rjust(w) for h, w in zip(head, widths)))
for r in cells:
    print("  ".join(v.rjust(w) for v, w in zip(r, widths)))

##Table SNR
# data=[]
# for i in range(len(snrin)):
#     data.append( ["%.1f"%snrin[i], "%.4f"%SSIMin[i], "%.1f"%snrout[i], "%.4f"%SSIMout[i]] )
# # create header
# head = ['SNR_in','SSIM_in', 'SNR_out', 'SSIM_out']
# # display table
# print(tabulate(data, headers=head, tablefmt="pretty", floatfmt="5.4f"))



print('Finished!')
print("-- %5.5f s Run Time --" % (time.time() - start_time))