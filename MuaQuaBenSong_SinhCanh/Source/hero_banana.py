"""Normalize a separately sourced Tripo banana to its intended metric height."""
import json
import struct
import numpy as np
from scene_glb import transform,matrix_of


def plant_transform(path,x,z,ground,height):
    with path.open('rb') as f:
        f.seek(12);size=struct.unpack('<I4x',f.read(8))[0];d=json.loads(f.read(size))
    corners=[]
    def walk(idx,matrix):
        node=d['nodes'][idx];matrix=matrix@matrix_of(node)
        if 'mesh' in node:
            for p in d['meshes'][node['mesh']]['primitives']:
                a=d['accessors'][p['attributes']['POSITION']]
                corners.extend((matrix@np.array([xx,yy,zz,1]))[:3] for xx in [a['min'][0],a['max'][0]] for yy in [a['min'][1],a['max'][1]] for zz in [a['min'][2],a['max'][2]])
        for ch in node.get('children',[]):walk(ch,matrix)
    for i in d['scenes'][d.get('scene',0)]['nodes']:walk(i,np.eye(4))
    a=np.array(corners);lo,hi=a.min(0),a.max(0);scale=height/(hi[1]-lo[1])
    anchor=(lo+hi)*.5;anchor[1]=lo[1]
    m=transform(x,ground-.028,z,-31,scale);m[:3,3]-=m[:3,:3]@anchor
    return m
