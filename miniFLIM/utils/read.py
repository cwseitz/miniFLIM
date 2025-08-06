import numpy as np
import matplotlib.pyplot as plt
from glob import glob
from skimage.io import imsave, imread
from datetime import datetime

class GatedReader:
    def __init__(self, config):
        self.freq = config['freq']
        self.frames = config['frames']
        self.gate_num = config['numsteps']
        self.gate_integ = config['integ']
        self.gate_width = config['width']
        self.gate_step = config['step']
        self.gate_offset = config['offset']
        self.power = config['power']
        self.bits = config['bits']
        self.save_path = config['save_path']
        self.filename = self.name()

    def name(self):
        date = datetime.now().strftime('%y%m%d')
        self.filename = f'{date}_SPAD-{self.freq}MHz-{self.frames}f-{self.gate_num}g-{int(self.gate_integ)}us-{self.gate_width}ns-{int(self.gate_step)}ps-{int(self.gate_offset)}ps-{self.power}uW'
        return self.filename

    def read_bin(self, globstr, nframes=1000):
        files = glob(globstr)
        stacks = []
        for file in files:
            byte = np.fromfile(file, dtype='uint8')
            bits = np.unpackbits(byte)
            bits = np.array(np.split(bits, nframes))
            bits = bits.reshape((nframes, 512, 512)).swapaxes(1, 2)
            bits = np.flip(bits, axis=1)
            stacks.append(bits)
        stack = np.concatenate(stacks, axis=0)
        return stack

    def stack(self):
        files = sorted(glob(f'{self.save_path}/*.png'))
        stack = np.array([imread(f) for f in files])
        return stack

    def process(self):
        if self.bits == 1:
            self.stack_1bit()
        else:
            self.stack()
    
    def parse(filename):
        # split filename into individual values
        base = filename.split('/')[-1]
        base = base.split('.')[0]
        parts = base.split('-')
        
        # extract parameter values
        freq = int(parts[2].replace('MHz', ''))
        frames = int(parts[3].replace('f', ''))
        gate_num = int(parts[4].replace('g', ''))
        gate_integ = int(parts[5].replace('us', ''))
        gate_width = int(parts[6].replace('ns', ''))
        gate_step = float(parts[7].replace('ps', '')) / 1000  # Convert from ps to ns
        gate_offset = float(parts[8].replace('ps', '')) / 1000  # Convert from ps to ns

        return freq, frames, gate_num, gate_integ, gate_width, gate_step, gate_offset
