"""Fetch the 2K scanned timber maps used on the door leaf."""
import json
from fetch_ground import ROOT, get_file, read_url

if __name__ == '__main__':
    asset=json.loads(read_url('https://api.polyhaven.com/files/wood_planks'))
    for name,source in [('albedo','Diffuse'),('normal','nor_gl'),('roughness','Rough')]:
        record=next(v for k,v in asset.items() if k.lower()==source.lower())
        get_file((record['2k']['jpg'], ROOT/'Textures'/'Wood'/(name+'.jpg')))
