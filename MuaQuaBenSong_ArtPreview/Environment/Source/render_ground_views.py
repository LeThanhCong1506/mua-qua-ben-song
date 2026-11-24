"""Render the three embedded player-height camera views as geometry proofs."""
from render_overview import DIR, decode, geometry
from pathlib import Path
import math
import struct
import subprocess
import numpy as np
from PIL import Image


def scene_light(geometry, normal, color):
    sun=np.array([-.58,.72,.38]);sun/=np.linalg.norm(sun)
    sky=.86+.14*np.clip(normal[:,1],-.5,1)
    direct=np.clip(normal@sun,0,1)
    illum=sky[:,None]*np.array([.36,.48,.54])+direct[:,None]*np.array([.42,.46,.39])
    centers=geometry.mean(axis=1)
    for source,power in [(np.array([.20,1.36,.83]),.94),(np.array([6.66,1.042,1.32]),.83)]:
        ds=source-centers; d2=np.einsum("ij,ij->i",ds,ds)
        incidence=np.clip(np.einsum("ij,ij->i",normal,ds/np.maximum(.001,np.sqrt(d2))[:,None]),0,1)
        illum+=(power*(.12+.88*incidence)/(.08+d2))[:,None]*np.array([1,.50,.13])
    return np.clip(color*illum,0,1),sun


def render(path):
    d,get=decode(path);p,n,c=geometry(path)
    linear,sun=scene_light(p,n,c);lr=np.cross([0,1,0],sun);lr/=np.linalg.norm(lr);lu=np.cross(sun,lr)
    ls=np.stack([p@lr,-(p@lu)],axis=-1).reshape((-1,2)); lo=ls.min(0);hi=ls.max(0)
    width,height=1408,792; ss=2; W,H=width*ss,height*ss
    for node in d["nodes"]:
        if "camera" not in node or not node["name"].startswith("Gameplay_"):continue
        x,y,z,w=node["rotation"];R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
            [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
        eye=np.array(node["translation"]);cam=(p-eye)@R;depth=-cam[:,:,2];near=.085
        mask=np.all(depth>=near,axis=1)
        v=p[mask];colors=linear[mask]
        more=[];mc=[]
        for i in np.flatnonzero((depth.min(1)<near)&(depth.max(1)>=near)):
            output=[]
            for j in range(3):
                a=p[i,j-1];b=p[i,j];A=depth[i,j-1];B=depth[i,j]
                if (A>=near)!=(B>=near):output.append(a+(b-a)*((near-A)/(B-A)))
                if B>=near:output.append(b)
            for j in range(1,len(output)-1):more.append([output[0],output[j],output[j+1]]);mc.append(linear[i])
        if more:v=np.concatenate((v,more));colors=np.concatenate((colors,mc))
        view=(v-eye)@R;z=-view[:,:,2];f=H/2/math.tan(d["cameras"][node["camera"]]["perspective"]["yfov"]*.5)
        front=np.dstack([W/2+f*view[:,:,0]/z,H/2-f*view[:,:,1]/z,1/z])
        light=np.stack([v@lr,-(v@lu)],axis=-1)
        light=np.dstack([(light-(lo+hi)*.5)*(1980/max(hi-lo))+1024,v@sun])
        dist=z.mean(1); fog=1-np.exp(-np.maximum(dist-3,0)*.024)
        colors=colors*(1-fog[:,None])+fog[:,None]*np.array([.36,.47,.46])
        srgb=np.where(colors<.0031308,12.92*colors,1.055*colors**(1/2.4)-.055)
        rgb=np.uint8(np.clip(srgb*255,0,255))
        buf=struct.pack("<III",len(v),W,H)+front.astype("<f4").tobytes()+light.astype("<f4").tobytes()+rgb.tobytes()
        raw=subprocess.run(["node",str(Path(__file__).with_name("rasterize.cjs")),"perspective"],input=buf,stdout=subprocess.PIPE,check=True).stdout
        output=DIR/(node["name"]+".png")
        Image.frombytes("RGB",(W,H),raw).resize((width,height),Image.Resampling.LANCZOS).save(output,optimize=True)
        print(output.name)


if __name__=="__main__":render(DIR/"Riverside_Diorama.glb")
