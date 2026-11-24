"""Fit new door furniture, hinged planks, shutters and cane ties to the Tripo house."""
from io import BytesIO
from pathlib import Path
import argparse
import json
import struct
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scene_glb import Scene

ROOT=Path(__file__).resolve().parents[1]
ORIGIN=np.array([-4.,.992,-3.])
BOARD_ROWS=[(.032,.117),(.154,.232),(.279,.349),(.405,.452),(.494,.55),(.602,.672),(.719,.773),(.826,.878),(.923,.970)]


def unit(v):
    return np.asarray(v)/max(np.linalg.norm(v),1e-12)


class Part:
    def __init__(self):
        self.p=[]; self.uv=[]; self.tri=[]

    def rows(self,rings,uv,closed=True,cap=False):
        rings=np.asarray(rings); uv=np.asarray(uv); base=len(self.p)
        count,sides=rings.shape[:2]
        self.p.extend(rings.reshape(-1,3));self.uv.extend(uv.reshape(-1,2))
        for j in range(count-1):
            for k in range(sides if closed else sides-1):
                a=base+j*sides+k; b=base+j*sides+(k+1)%sides
                self.tri.extend([(a,b,b+sides),(a,b+sides,a+sides)])
        if cap:
            for k in range(1,sides-1):
                self.tri.append((base,base+k+1,base+k))
                a=base+(count-1)*sides
                self.tri.append((a,a+k,a+k+1))

    def timber(self,start,end,width,depth,across,row,offset=0,wear=.002):
        a,b=np.array(start),np.array(end)
        axis=unit(b-a); across=unit(np.array(across)-np.dot(across,axis)*axis); front=unit(np.cross(across,axis))
        w,h=width/2,depth/2
        bevel=min(w*.18,h*.34,.0035)
        cross=np.array([[-w+bevel,h],[-.27*w,h+.0003],[.48*w,h],[w-bevel,h],
                        [w,h-bevel],[w,-h+bevel],[w-bevel,-h],[-w+bevel,-h],[-w,-h+bevel],[-w,h-bevel]])
        rings=[];uv=[]
        for t in np.linspace(0.,1.,max(5,int(np.linalg.norm(b-a)*7))):
            ripple=np.sin(np.pi*t)*np.sin(3.4*t+offset*7)*wear
            center=a+(b-a)*t+front*ripple+across*.23*ripple
            rings.append(center+cross[:,:1]*across+cross[:,1:]*front)
            lo,hi=BOARD_ROWS[row%len(BOARD_ROWS)]
            uv.append(np.column_stack((np.full(len(cross),offset+t*np.linalg.norm(b-a)/1.54),lo+(hi-lo)*(.5+cross[:,0]/width))))
        self.rows(rings,uv,cap=True)

    def tube(self,points,radius,sides=10,flatten=1):
        points=np.asarray(points);radii=np.broadcast_to(radius,(len(points),))
        rings=[];coords=[];prev=None
        for i,(p,r) in enumerate(zip(points,radii)):
            t=unit(points[min(len(points)-1,i+1)]-points[max(0,i-1)])
            if prev is None:prev=np.array([0,0,1]) if abs(t[2])<.85 else np.array([1,0,0])
            b=unit(prev-t*np.dot(t,prev));a=unit(np.cross(t,b));prev=b
            ang=np.linspace(0,2*np.pi,sides,endpoint=False)
            rings.append(p+r*(np.cos(ang)[:,None]*a+np.sin(ang)[:,None]*b*flatten))
            coords.append(np.column_stack((ang/6.283,np.full(sides,i/(len(points)-1)))))
        self.rows(rings,coords,cap=True)

    def output(self,s,name,mat):
        p=np.asarray(self.p);faces=np.asarray(self.tri);normal=np.zeros_like(p)
        fn=np.cross(p[faces[:,1]]-p[faces[:,0]],p[faces[:,2]]-p[faces[:,0]])
        for i in range(3):np.add.at(normal,faces[:,i],fn)
        normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
        s.geometry(name,(p-ORIGIN)/8,normal,faces,mat,np.asarray(self.uv),source='Surveyed joinery on the original Tripo house')


def image_bytes(arr,mode='JPEG'):
    f=BytesIO();Image.fromarray(arr).save(f,mode,quality=93)
    return f.getvalue()


def materials(s):
    path=ROOT/'Textures'/'Wood'
    color=s.texture('Weathered timber · Amal Kumar',path/'albedo.jpg')
    normal=s.texture('Weathered timber · grain normals',path/'normal.jpg')
    rough=Image.open(path/'roughness.jpg').convert('L').resize((1024,1024),Image.Resampling.LANCZOS)
    orm=np.zeros((1024,1024,3),'u1'); orm[:,:,0]=255;orm[:,:,1]=np.asarray(rough)
    wood=s.insert('materials',{'name':'Timber · hand-planed weathered boards','doubleSided':True,
       'pbrMetallicRoughness':{'baseColorTexture':{'index':color},'baseColorFactor':[.74,.65,.56,1],
       'roughnessFactor':.85,'metallicFactor':0,'metallicRoughnessTexture':{'index':s.texture('Timber roughness',image_bytes(orm))}},
       'normalTexture':{'index':normal,'scale':.80}})
    rng=np.random.default_rng(972)
    grain=rng.normal(size=(384,384));patina=gaussian_filter(grain,5,mode='wrap')*9+gaussian_filter(grain,1.15,mode='wrap')*.8
    pixels=np.uint8(np.clip(np.array([64,60,52])[None,None,:]+patina[:,:,None]*np.array([21,14,8]),15,140))
    iron=s.insert('materials',{'name':'Hardware · dark forged iron','doubleSided':True,'pbrMetallicRoughness':{
        'baseColorTexture':{'index':s.texture('Oxide and hammer marks',image_bytes(pixels))},'metallicFactor':.74,'roughnessFactor':.55}})
    cane=s.insert('materials',{'name':'Rattan · waxed split cane','doubleSided':True,'pbrMetallicRoughness':{
        'baseColorTexture':{'index':color},'baseColorFactor':[.94,.79,.59,1.],'roughnessFactor':.77,'metallicFactor':0}})
    end=s.insert('materials',{'name':'Timber · exposed peg ends','doubleSided':True,'pbrMetallicRoughness':{
        'baseColorTexture':{'index':color},'baseColorFactor':[.67,.60,.52,1],'roughnessFactor':.82,'metallicFactor':0}})
    return wood,iron,cane,end


def hardware(part):
    def rivet(x,y,z,r=.006):
        part.tube([[x,y,z-.002],[x,y,z],[x,y,z+.0022],[x,y,z+.0032]],[r*.83,r,r*.68,r*.12],9)
    def strap(x0,y):
        # The thickness and asymmetry remain visible in raking light.
        rows=[];uv=[]
        for u,half in [(0,.018),(.025,.020),(.046,.015),(.162,.011),(.206,.007),(.218,.010),(.235,.002)]:
            x=x0+u; z=-1.161-.008*u
            rows.append([[x,y-half,z],[x,y+half,z],[x,y+half,z-.005],[x,y-half,z-.005]])
            uv.append([[u*4,0],[u*4,1],[u*4,.99],[u*4,.01]])
        part.rows(rows,uv,cap=True)
        for u in (.023,.106,.199):rivet(x0+u,y,-1.16,.0065)
        for lo,hi in [(-.046,-.018),(-.017,.016),(.018,.045)]:
            part.tube([[x0+.004,y+lo,-1.168],[x0+.004,y+hi,-1.168]],.009,12)
    for y in (1.98,3.13):strap(-4.211,y)
    x,y=-3.701,2.544
    # A hammered lozenge backs the pivot; the teardrop pull clears the planks.
    rows=[];coords=[]
    for h,w in [(-.054,.004),(-.044,.016),(-.024,.019),(.017,.018),(.042,.016),(.054,.004)]:
        rows.append([[x-w,y+h,-1.169],[x+w,y+h,-1.169],[x+w,y+h,-1.177],[x-w,y+h,-1.177]])
        coords.append([[0,h*9],[1,h*9],[1,h*9],[0,h*9]])
    part.rows(rows,coords,cap=True)
    for h in [-.035,.037]:rivet(x,y+h,-1.166,.006)
    # The two staple legs enter the backplate. Its closed outer bend passes
    # around the top of the hanging ring, in a plane perpendicular to the ring.
    cap=np.linspace(-np.pi/2,np.pi/2,17)
    staple=[[x,y+.009,-1.179],[x,y+.009,-1.144]]
    staple.extend(np.column_stack((np.full_like(cap,x),y+.022+.013*np.sin(cap),-1.125+.013*np.cos(cap))))
    staple.extend([[x,y+.035,-1.144],[x,y+.035,-1.179]])
    part.tube(staple,.0045,12)
    a=np.linspace(0,2*np.pi,47)
    hoop=np.column_stack((x+.035*np.sin(a)*(1.10-.26*np.cos(a)),y-.031+.049*np.cos(a),-1.125-.014*(1-np.cos(a))-.003*np.sin(a)))
    part.tube(hoop,.0048+.0014*(1-np.cos(a))*.5,12)


def shutters(part):
    front=[2.450,2.522,2.594,2.672,2.744,2.816,2.888,2.954,3.026,3.104,3.170,3.230,3.296,3.362]
    for j,(l,r) in enumerate([(-6.543,-6.003),(-5.883,-5.356)]):
        for i,y in enumerate(front):
            part.timber([l,y+.018,-1.207],[r,y+.016,-1.207],.057,.014,[0,-.85,.52],i*3+j,(.127*i+.33*j)%1,.001)
    for j,(l,r) in enumerate([(-2.550,-3.074),(-3.194,-3.730)]):
        for i,y in enumerate([2.522,2.603,2.684,2.756,2.832,2.907,2.977,3.056,3.132,3.213,3.293,3.365]):
            part.timber([-.713,y+.017,l],[-.713,y+.019,r],.058,.013,[.52,-.85,0],i+1+j,(.219*i+.15*j)%1,.001)


def post_surface():
    from embreex.rtcore_scene import EmbreeScene
    from embreex.mesh_construction import TriangleMesh
    path=ROOT/'Models/Nha_La_LOD.glb'
    with path.open('rb') as handle:
        size=struct.unpack_from('<I',handle.read(20),12)[0]; doc=json.loads(handle.read(size));handle.read(8);binary=handle.read()
    def array(i,width):
        a=doc['accessors'][i];v=doc['bufferViews'][a['bufferView']];dt=np.dtype({5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']])
        return np.ndarray((a['count'],width),dt,binary,v.get('byteOffset',0)+a.get('byteOffset',0),(v.get('byteStride',width*dt.itemsize),dt.itemsize))
    prim=doc['meshes'][0]['primitives'][0]
    scene=EmbreeScene()
    mesh=TriangleMesh(scene,(array(prim['attributes']['POSITION'],3)*8+ORIGIN).astype('f4'),array(prim['indices'],1).reshape(-1,3).astype('i4'))
    def ray(origin,direction):
        dist=scene.run(np.ascontiguousarray(origin,dtype='f4'),np.ascontiguousarray(direction,dtype='f4'),query='DISTANCE')
        return origin+dist[:,None]*direction
    return ray


def ties_and_pegs(ties,pegs,ray):
    for x,y,z,turns in [(-.837,3.066,-.220,4.10),(-4.378,3.093,-.133,3.20)]:
        theta=np.linspace(.28,turns*2*np.pi+.28,round(turns*56))
        row=np.column_stack((np.cos(theta),np.zeros_like(theta),np.sin(theta)))
        center=np.column_stack((x+np.zeros_like(theta),y+(theta-theta[0])*.00146,z+np.zeros_like(theta)))
        origin=center+row*.21
        surface=ray(origin,-row)
        runs=[]
        for h,off in [(-.0038,.0007),(-.0036,.0031),(.0029,.0036),(.004,.0014)]:
            runs.append(surface+row*off+np.array([0,h,0]))
        coords=np.zeros((len(theta),4,2))
        coords[:,:,0]=(theta*.11)[:,None]
        coords[:,:,1]=[.17,.173,.183,.185]
        ties.rows(np.stack(runs,axis=1),coords,cap=True)
    for x,y in [(-.844,3.266),(-.823,3.427),(-4.395,3.282),(-7.126,3.246),
                (-.854,2.983),(-4.373,3.010),(-7.126,2.992)]:
        surface=ray(np.array([[x,y,.45]]),np.array([[0.,0.,-1.]]))[0]
        r=.011 if y>3.15 else .008
        pegs.tube([surface+[0,0,-.004],surface+[0,0,.004],surface+[0,0,.005]],[r*.93,r,r*.86],9)


def main(out):
    scene=Scene();wood,iron,cane,end=materials(scene)
    leaf,hinges,louvers,ties,pegs=(Part() for _ in range(5))
    edges=[-4.214,-4.080,-3.930,-3.771,-3.615]
    for i,(a,b) in enumerate(zip(edges,edges[1:])):
        center=(a+b)/2
        leaf.timber([center,1.744,-1.199],[center+.0015*np.sin(i),3.398,-1.196],b-a-.0036,.029,[1,0,0],i*2,.038+i*.141,.0015)
    hardware(hinges)
    shutters(louvers)
    ties_and_pegs(ties,pegs,post_surface())
    for part,name,mat in [(leaf,'Cua_go_bon_tam',wood),(hinges,'Ban_le_ren_va_vong_keo',iron),(louvers,'Chop_cua_go_vat_canh',wood),
                          (ties,'May_buoc_mong_hien',cane),(pegs,'Chot_go_xuyen_mong',end)]:
        part.output(scene,name,mat)
    scene.save(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path)
    main(parser.parse_args().output)
