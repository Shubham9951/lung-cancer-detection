import os
import pydicom
import numpy as np
from scipy.ndimage import zoom

def load_scan(path):
    slices = []
    
    for s in os.listdir(path):
        file_path = os.path.join(path, s)
        
        try:
            dicom = pydicom.dcmread(file_path, force=True)
            
            # Skip if no pixel data
            if not hasattr(dicom, "pixel_array"):
                continue
                
            slices.append(dicom)
        except:
            continue

    # Sort safely
    try:
        slices.sort(key=lambda x: float(x.ImagePositionPatient[2]))
    except:
        slices.sort(key=lambda x: float(x.InstanceNumber) if hasattr(x, "InstanceNumber") else 0)

    return slices


def get_pixels(slices):
    if len(slices) == 0:
        raise ValueError("❌ No valid DICOM slices found")

    image = np.stack([s.pixel_array for s in slices])
    image = image.astype(np.int16)

    return image


def normalize(volume):
    min_val = np.min(volume)
    max_val = np.max(volume)

    if max_val - min_val == 0:
        return volume

    volume = (volume - min_val) / (max_val - min_val)
    return volume


def resize_volume(img):
    desired_shape = (64, 128, 128)

    factors = [
        desired_shape[0] / img.shape[0],
        desired_shape[1] / img.shape[1],
        desired_shape[2] / img.shape[2],
    ]

    img = zoom(img, factors, order=1)
    return img


def process_scan(path):
    import numpy as np
    
    # Generate dummy 3D CT scan (fake data)
    volume = np.random.rand(64, 128, 128)
    
    return volume