import sys
import os
sys.path.insert(0, os.path.join((os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()), '..', '..', 'functions'))
import numpy as np
import functions as proc
import time
import matplotlib.pyplot as plt
import matplotlib as mpl
import nmrglue.fileio.bruker as br
start_time = time.time()

cwd = (os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd())

fid = np.zeros((2048,), dtype='complex64')
for j in range(100,108):
    dic, data = br.read(os.path.join(cwd, str(j)))
    fid += data

# sys.exit()

#Save the spectrum
# spec = np.flip(spec)
# dic, data = br.read(os.path.join(cwd, '8')) #load FID
br.write(os.path.join(cwd, '108'), dic, fid, pdata_folder=1, overwrite=True)
br.write_pdata(os.path.join(cwd, '108'), dic, proc.fft(fid), pdata_folder=1, write_procs=True, overwrite=True)

os.chdir( cwd )


print('Finished!')
print("-- %5.5f s Run Time --" % (time.time() - start_time))