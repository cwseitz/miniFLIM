from miniFLIM.utils import *
from skimage.io import imread,imsave
import matplotlib.pyplot as plt

config = {
'freq': 10, #Mhz
'frames': 2,
'numsteps': 1000,
'integ': 10000, #us
'width': 5, #ns
'step': 18, #ps
'offset': 18, #ps
'power': 300, #uW
'bits': 8
}

acqs = [
'acq00000',
'acq00001',
'acq00002',
'acq00003',
'acq00004'
]

base_path = '/media/cwseitz/HDD1/FLIM/250613/data/gated_images/'
for n,acq in enumerate(acqs):
    config['save_path'] = base_path + acq + '/'
    reader = GatedReader(config)
    stack = reader.stack()
    imsave(base_path+reader.name()+f'-{n}.tif',stack)