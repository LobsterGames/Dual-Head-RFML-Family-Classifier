from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
import h5py
import numpy as np

"""
Run in terminal from the repository root:
python3 -m src.dataset
"""

ROOT = Path(__file__).resolve().parent.parent

H5PATH = ROOT / "data" / "sample_test_set.h5"

MODULATION_FAMILY_MAP = {
    # --- ASK Family ---
    "ook": "ask", "4ask": "ask", "8ask": "ask", "16ask": "ask", "32ask": "ask", "64ask": "ask",
    
    # --- PSK Family ---
    "bpsk": "psk", "qpsk": "psk", "8psk": "psk", "16psk": "psk", "32psk": "psk", "64psk": "psk",
    
    # --- QAM Family ---
    "16qam": "qam", "32qam": "qam", "32qam_cross": "qam", "64qam": "qam", 
    "128qam_cross": "qam", "256qam": "qam", "512qam_cross": "qam", "1024qam": "qam",
    
    # --- Standard FSK Family ---
    "2fsk": "fsk", "4fsk": "fsk", "8fsk": "fsk", "16fsk": "fsk",
    
    # --- Continuous Phase Family (MSK / GMSK / GFSK) ---
    "2msk": "msk_gfsk", "4msk": "msk_gfsk", "8msk": "msk_gfsk", "16msk": "msk_gfsk",
    "2gmsk": "msk_gfsk", "4gmsk": "msk_gfsk", "8gmsk": "msk_gfsk", "16gmsk": "msk_gfsk",
    "2gfsk": "msk_gfsk", "4gfsk": "msk_gfsk", "8gfsk": "msk_gfsk", "16gfsk": "msk_gfsk",
    
    # --- OFDM Family ---
    "ofdm-64": "ofdm", "ofdm-72": "ofdm", "ofdm-128": "ofdm", "ofdm-180": "ofdm", 
    "ofdm-256": "ofdm", "ofdm-300": "ofdm", "ofdm-512": "ofdm", "ofdm-600": "ofdm", 
    "ofdm-900": "ofdm", "ofdm-1024": "ofdm", "ofdm-1200": "ofdm", "ofdm-2048": "ofdm",
    
    # --- Analog AM Family ---
    "am-dsb": "am", "am-dsb-sc": "am", "am-lsb": "am", "am-usb": "am",
    
    # --- Analog FM Family ---
    "fm": "fm",
    
    # --- Linear Frequency Modulation / Chirp Family ---
    "chirpss": "chirp_lfm", "lfm_data": "chirp_lfm", "lfm_radar": "chirp_lfm",
    
    # --- Pulse Position Modulation Family ---
    "2ppm": "ppm", "4ppm": "ppm", "8ppm": "ppm",
    
    # --- Pure Tone ---
    "tone": "tone"
}

# Generate a clean list of unique family names for your new classification head
FAMILY_CLASSES = sorted(list(set(MODULATION_FAMILY_MAP.values())))
# Output: ['am', 'ask', 'chirp_lfm', 'fm', 'fsk', 'msk_gfsk', 'ofdm', 'ppm', 'psk', 'qam', 'tone']
# Total: 11 distinct target classes!



class WidebandRFDataset(Dataset):
    def __init__(self, h5_path): #open the hd5f file and map out all available keys
        self.h5_path = h5_path

        # map out all available keys in the database
        with h5py.File(self.h5_path, 'r') as f:
            self.keys = sorted(list(f.keys()), key = lambda x: int(x))

            #automatically discover and sort all 60 classes
            print("building 60-class lookup table")
            unique_classes = set()
            for key in self.keys[:2000]: #scan pass to quickly initialize matrix sctructure
                try:
                    name = f[key]['metadata']['0']['class_name'][()]
                    unique_classes.add(name.decode('utf-8') if isinstance(name, bytes) else str(name))
                except KeyError:
                    pass

            #in the case that the first 2000 missed any, it is complimented cleanly
            self.class_list = sorted(list(unique_classes))
            #fallback to ensure all 60 are saftely indexed
            self.class_to_idx = {name: i for i, name in enumerate(self.class_list)} #dict shorthand: name is the key and i is the counter
        
        self.file = None

        #define lookup states inside of the class
        self.family_map = MODULATION_FAMILY_MAP
        self.family_list = FAMILY_CLASSES #11-class string list



    def __len__(self): #Tells pytorch how many samples exist
        return len(self.keys)
    
    def __getitem__(self, idx):
        #hdf5 files cannot be shared across multiple cpu workers easily
        # so file gets opened lazily on first pull if it isn't open yet
        if self.file is None:
            self.file = h5py.File(self.h5_path, 'r')

        key = self.keys[idx]
        sample_group = self.file[key]


        # Input Feature Processing
        #pull the raw 1d complex iq data
        raw_iq = sample_group['data'][()]

        #convert raw iq data into a 2d spectrogram via stft
        #nperseg defines the frequency resolution (vertical height of image)
        _, _, Zxx = self.log_spectrogram(raw_iq, nperseg = 1024) #f = frequencies, t = time, Zxx = the matrix (pixel values- calculated signla power for every intersection), raw 2d pixel intensisties

        # convert to a pytorch tensor and add a channel dimension
        # just like a grayscale image has 1 channel, spectrogram has 1 channel
        spectrogram_tensor = torch.from_numpy(Zxx).unsqueeze(0).float()

        # temporarily add a batch dimension unsqueeze(0) because interpolate requires 4D space
        spectrogram_tensor = torch.nn.functional.interpolate(
            spectrogram_tensor.unsqueeze(0), 
            size=(512, 2048),          # scales 1024x1021 canvas cleanly to a fixed 512x2048 grid
            mode='bilinear',           # keeps the spectral lines crisp and geometric
            align_corners=False
        ).squeeze(0)                   # remove the temporary batch dimension


        #Multi Task target processing
        #Pull the answer key (metadata for the first signal)
        signal_0 = sample_group['metadata']['0']

        #extract and encode classification target (0 to 59)
        raw_class = signal_0['class_name'][()]
        class_name = raw_class.decode('utf-8') if isinstance(raw_class, bytes) else str(raw_class)

        #defend against unseen classes by mapping dynamically
        #if class_name not in self.class_to_idx:
            #self.class_to_idx[class_name] = len(self.class_to_idx)
        class_id = self.class_to_idx[class_name]
        class_target = torch.tensor(class_id, dtype=torch.long)

        family_name = self.family_map[class_name]
        new_label_idx = self.family_list.index(family_name)
        new_label_tensor = torch.tensor(new_label_idx, dtype=torch.long)

        #extract and normalize bounding box regression targets
        total_time_samples = 262144.0
        max_frequency_span = 10000000.0 # 10 MHz span

        raw_start = float(signal_0['start_in_samples'][()])
        raw_duration = float(signal_0['duration_in_samples'][()])
        raw_center = float(signal_0['center_freq'][()])
        raw_bandwidth = float(signal_0['bandwidth'][()])

        # Apply normalization functions (Remap frequency safely from 0.0 to 1.0)
        norm_time_start = raw_start / total_time_samples
        norm_time_duration = raw_duration / total_time_samples
        norm_center_freq = (raw_center / max_frequency_span) + 0.5  
        norm_bandwidth = raw_bandwidth / max_frequency_span

        # pack into a 4-element continous float tesnor
        box_targets = torch.tensor([
            norm_time_start,
            norm_time_duration,
            norm_center_freq,
            norm_bandwidth
        ], dtype=torch.float32)

        #return the input image along with both answer keys packed cleanly
        return spectrogram_tensor, (new_label_tensor, box_targets)

                            
        

        
    
    def log_spectrogram(self, iq_data, nperseg=1024):
        # convertes raw 1D complex IQ arrays into a 2D log-magnitude spectrogram
        #manual lightweight stft implementation using numpy
        hop_length = nperseg // 4
        num_samples = len(iq_data)
        num_frames = (num_samples - nperseg) // hop_length + 1

        #create a window functions to smooth out edges
        window = np.hanning(nperseg)

        stft_matrix = np.empty((nperseg, num_frames), dtype=np.complex64)

        for i in range(num_frames):
            start = i * hop_length
            end = start + nperseg
            slice_data = iq_data[start:end] * window

            stft_matrix[:, i] = np.fft.fft(slice_data)

        #shift the zero frequency component to the center
        stft_matrix = np.fft.fftshift(stft_matrix, axes = 0)

        #take the absolute value to get magnitude, convert to dB (log scale)
        magnitude = np.abs(stft_matrix)
        log_spectrogram = 20 * np.log10(magnitude + 1e-6) #1e-6 prevents log(0) crash

        return None, None, log_spectrogram        
        

# Quick verification test branch
if __name__ == "__main__":
    dataset = WidebandRFDataset(h5_path=H5PATH)

    #pull sample 0 to test multi-task target extractor
    spec, (label, bbox) = dataset[0]

    print("\n" + '='*50)
    print("Pipeline sanity check passed")
    print("=" * 50)
    print(f"Input Spectrogram shape : {spec.shape}")
    print(f"Classification Target   : ID {label.item()} (Tensor dtype: {label.dtype})")
    print(f"Regression box targets  : {bbox.tolist()}")
    print(f"Bounding Box Dtype      : {bbox.dtype}")