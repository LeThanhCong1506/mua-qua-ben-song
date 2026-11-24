"""Pack metre-scale high frequencies from the supplied Poly Haven scans for the viewer."""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image

root=Path(__file__).resolve().parents[1]/'Textures'/'Ground'
channels=[]
for name in ('soil','grass','mud'):
    image=Image.open(root/name/'albedo.jpg').convert('L').resize((1024,1024),Image.Resampling.LANCZOS)
    lum=np.asarray(image,dtype='f4')/255
    base=gaussian_filter(lum,12,mode='wrap')
    fine=np.log2((lum+.045)/(base+.045))
    channels.append(np.uint8(np.clip(128+fine*72,0,255)))
Image.fromarray(np.stack(channels,axis=-1)).save(root/'Chi_tiet_dat.jpg',quality=94,subsampling=0)
