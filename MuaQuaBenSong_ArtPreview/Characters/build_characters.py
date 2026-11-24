"""Generate the four original character studies as glTF 2.0 binary files (metres, +Y up, +Z forward)."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import math
import struct
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'Source'))
from costume_surfaces import finish, CHAR_MATERIALS
PI = math.pi


def add(a, b):
    return tuple(i + j for i, j in zip(a, b))


def sub(a, b):
    return tuple(i - j for i, j in zip(a, b))


def mul(a, n):
    return tuple(v * n for v in a)


def dot(a, b):
    return sum(i * j for i, j in zip(a, b))


def cross(a, b):
    x,y,z = a; X,Y,Z = b
    return (y*Z-z*Y, z*X-x*Z, x*Y-y*X)


def norm(a):
    length = math.sqrt(dot(a, a))
    return mul(a, 1/length) if length > 1e-12 else (0., 1., 0.)


def mix(a,b,t):
    return add(mul(a,1-t),mul(b,t))


def quat(degrees):
    # XYZ local Euler, applied in X then Y then Z order.
    x,y,z = (math.radians(a)/2 for a in degrees)
    cx,cy,cz = map(math.cos,(x,y,z)); sx,sy,sz = map(math.sin,(x,y,z))
    return (sx*cy*cz-cx*sy*sz,cx*sy*cz+sx*cy*sz,cx*cy*sz-sx*sy*cz,cx*cy*cz+sx*sy*sz)


def qrot(q,v):
    uv=cross(q[:3],v); uuv=cross(q[:3],uv)
    return add(v,mul(add(mul(uv,q[3]),uuv),2))


def qmul(a,b):
    return (*add(add(mul(b[:3],a[3]),mul(a[:3],b[3])),cross(a[:3],b[:3])),a[3]*b[3]-dot(a[:3],b[:3]))


def inverse(q):
    return (-q[0],-q[1],-q[2],q[3])


def aim(a,b):
    a,b=norm(a),norm(b); t=1+dot(a,b)
    if t<1e-8: return (*norm(cross(a,(0,0,1))),0.)
    return norm((*cross(a,b),t))


def smooth(a,b,time):
    x=min(1.,max(0.,(time-a)/(b-a)));return x*x*(3-2*x)


def envelope(keys,t):
    for a,b in zip(keys,keys[1:]):
        if t<=b[0]:return mix(a[1],b[1],smooth(a[0],b[0],t))
    return keys[-1][1]


DURATIONS={'Idle':3.6,'Walk':1.12,'Crouch':2.7,'Turn':1.45,'Escort':1.64,
           'AssistedRise':3.35,'RegainBalance':2.5,'HelpUp':3.35,'Guide':2.5,'OpenDoor':3.05}


def lincolor(c):
    def linear(v):
        v = v/255
        return v/12.92 if v < .04045 else ((v+.055)/1.055)**2.4
    return [linear(int(c[i:i+2],16)) for i in (0,2,4)] + [1.]


class Character:
    def __init__(self, kind):
        self.kind=kind
        self.woman=kind=='civil_female'
        self.team=kind in ('teammate','first_person_arms')
        self.fp=kind=='first_person_arms'
        self.scale=.966 if self.woman else 1.014 if self.team else .995
        self.joints={}; self.parents={}; self.materials={}; self.geometry=defaultdict(list)
        self.clips={}
        base={'skin':'BA8465','skinShade':'A16C56','cheek':'BC8068','lip':'A35F54','lipLight':'C48773',
              'hair':'292724','hairShine':'413B32','brow':'45372E','eye':'3E3029','sclera':'DED1B6',
              'light':'F4DFBF','teeth':'E2D2B4','shoe':'413D32','sole':'35342D','edge':'726853',
              'button':'A69E86','stitch':'B6AD94','nail':'CC9B82','scarf':'A9A08A','plaid':'464C47',
              'brass':'8D754F','bag':'746B4B','bagTrim':'544F3A','hairTie':'796C5A'}
        if self.woman:
            base.update(skin='C69575',skinShade='A8735B',cheek='C68D75',lip='A56760',lipLight='CB9180',
                        cloth='785356',clothLight='89666A',seam='65494B',hem='9B7873',
                        pants='4A4744',pFold='59514D',pDark='3E3A38',sash='6E5F57')
        elif self.team:
            base.update(cloth='373B3A',clothLight='484C49',seam='303432',hem='595B55',
                        pants='383B37',pFold='4B4C45',pDark='2D302D',sash='574F3F',scarf='B8AF94',plaid='454745',
                        hat='626747',hatBrim='737858',hatBand='50553F')
        else:
            base.update(skin='AE7D5F',skinShade='91664F',cheek='B17C60',lip='966557',lipLight='BC8770',
                        cloth='687A7B',clothLight='7B8B89',seam='516568',hem='98A19A',pants='514940',
                        pFold='65584A',pDark='443D36',sash='605A46')
        self.materials=base

    def bone(self,name,parent,pos):
        self.joints[name]=pos; self.parents[name]=parent

    def shape(self,mat,verts,tris,joint):
        # Joint assignments can be one string, a two-joint blend, or a per-vertex function.
        ws=[joint(p) for p in verts] if callable(joint) else [joint]*len(verts)
        ns=[(0,0,0) for p in verts]
        indices=[]
        for a,b,c in tris:
            n=cross(sub(verts[b],verts[a]),sub(verts[c],verts[a]))
            if dot(n,n)<1e-22: continue
            for i in (a,b,c): ns[i]=add(ns[i],n)
            indices.extend((a,b,c))
        self.geometry[mat].append((verts,[norm(n) for n in ns],ws,indices))

    def loft(self,mat,rings,joint,sides=16):
        # Each row has y, cx, cz, horizontal half-width and depth.
        verts=[]; tris=[]
        for y,cx,cz,rx,rz in rings:
            for i in range(sides):
                t=2*PI*i/sides
                ripple=0.; lift=0.
                if mat=='cloth' and rx>.10:
                    side=math.sin(t)**2
                    ripple=side*(.0050*math.sin(7*t+9*y)+.003*math.cos(11*t-15*y))
                    ripple*=min(1,max(0,(1.30-y)/.30))
                    lift=.0032*math.sin(5*t+.3)*max(0,1-abs(y-.851)*24)
                elif mat=='pants':
                    # Compress the trouser fabric near the knee; angle the folds mildly across the leg.
                    knee=math.exp(-((y-.475)/.072)**2)
                    ripple=.0028*math.cos(5*t+6*y)+knee*.0034*math.sin(3*t+42*y)
                    lift=.006*knee*math.sin(2*t+.9)
                verts.append((cx+(rx+ripple)*math.sin(t),y+lift,cz+(rz+ripple)*math.cos(t)))
        for r in range(len(rings)-1):
            for i in range(sides):
                a=r*sides+i; b=r*sides+(i+1)%sides; c=a+sides; d=b+sides
                tris.extend(((a,b,c),(b,d,c)))
        for i in range(1,sides-1):
            tris.append((0,i+1,i))
            k=(len(rings)-1)*sides; tris.append((k,k+i,k+i+1))
        self.shape(mat,verts,tris,joint)

    def ell(self,mat,c,r,joint,side=14,ring=8):
        x,y,z=c; a,b,d=r
        rows=[]
        for j in range(ring+1):
            t=-PI/2+j*PI/ring; s=max(.002,math.cos(t))
            rows.append((y+b*math.sin(t),x,z,a*s,d*s))
        self.loft(mat,rows,joint,side)

    def link(self,mat,a,b,r1,r2,joint,sides=8,wide=1.0):
        d=norm(sub(b,a)); ref=(0,0,1) if abs(d[2])<.92 else (0,1,0)
        u=norm(cross(d,ref)); v=norm(cross(u,d))
        verts=[]
        for c,rad in ((a,r1),(b,r2)):
            for i in range(sides):
                t=2*PI*i/sides; verts.append(add(c,add(mul(u,math.sin(t)*rad*wide),mul(v,math.cos(t)*rad))))
        tris=[]
        for i in range(sides):
            j=(i+1)%sides
            # Geometry winds around the axis; orient side faces using a radial reference.
            for tri in ((i,j,i+sides),(j,j+sides,i+sides)):
                aa,bb,cc=(verts[k] for k in tri); outward=cross(sub(bb,aa),sub(cc,aa))
                tris.append(tri if dot(outward,sub(aa,a))>0 else (tri[0],tri[2],tri[1]))
        for i in range(1,sides-1):
            for tri,direction in (((0,i+1,i),mul(d,-1)),((sides,sides+i,sides+i+1),d)):
                aa,bb,cc=(verts[k] for k in tri)
                tris.append(tri if dot(cross(sub(bb,aa),sub(cc,aa)),direction)>0 else (tri[0],tri[2],tri[1]))
        self.shape(mat,verts,tris,joint)

    def line(self,mat,points,r,joint,n=6):
        for a,b in zip(points,points[1:]):
            self.link(mat,a,b,r,r,joint,n)

    def patch(self,mat,points,joint):
        # Badges, panels and creases wrap the surface and use two-sided material.
        self.shape(mat,points,[(0,k,k+1) for k in range(1,len(points)-1)],joint)

    def rig(self):
        self.bone('Root',None,(0,0,0))
        self.bone('Hips','Root',(0,.91,0))
        self.bone('Spine','Hips',(0,1.027,0))
        self.bone('Chest','Spine',(0,1.245,0))
        self.bone('Neck','Chest',(0,1.438,0))
        self.bone('Head','Neck',(0,1.483,0))
        for side,s in [('L',1),('R',-1)]:
            def B(n,p,x,y,z): self.bone(n+'.'+side,p,(s*x,y,z))
            B('Thigh','Hips',.089,.912,0); B('Shin','Thigh.'+side,.099,.475,.011)
            B('Foot','Shin.'+side,.101,.085,-.012); B('Toe','Foot.'+side,.103,.045,.105)
            B('Clavicle','Chest',.035,1.384,0)
            B('UpperArm','Clavicle.'+side,.176 if self.woman else .195,1.381,0)
            B('Forearm','UpperArm.'+side,.228 if self.woman else .244,1.115,.010)
            B('Hand','Forearm.'+side,.237 if self.woman else .249,.884,.021)
            hx=self.joints['Hand.'+side][0]*s
            B('Grip','Hand.'+side,hx-.010,.838,.035)
            for name,offset,length in [('Index',.027,.069),('Middle',.009,.077),('Ring',-.009,.071),('Pinky',-.025,.056)]:
                B(name,'Hand.'+side,hx-.002,.813,.021+offset)
                B(name+'Tip',name+'.'+side,hx-.004,.813-length*.54,.021+offset)
            B('Thumb','Hand.'+side,hx-.004,.858,.049)
            B('ThumbTip','Thumb.'+side,hx-.016,.834,.064)

    def arms(self):
        for side,s in [('L',1),('R',-1)]:
            up='UpperArm.'+side; lo='Forearm.'+side; hand='Hand.'+side
            ux=self.joints[up][0]; ex=self.joints[lo][0]; hx=self.joints[hand][0]
            def arm_w(p):
                y=p[1]
                if y<1.22: return up
                k=min(.62,max(0.,(y-1.325)*7.))
                return ((up,1.-k),('Clavicle.'+side,k))
            self.loft('cloth',[(1.079,ex,.010,.045,.047),(1.112,ex,.011,.053,.052),
                (1.139,ex-.002*s,.011,.056,.053),(1.151,ex-.006*s,.011,.050,.052),
                (1.19,ex-.009*s,0,.058,.059),(1.24,mix((ux,0,0),(ex,0,0),.63)[0],-.002,.063,.066),
                (1.310,ux+.019*s,0,.070,.071),(1.358,ux+.006*s,.005,.073,.075),
                (1.388,ux-.003*s,.001,.065,.072),(1.407,ux-.012*s,0,.045,.055)],arm_w)
            # Rolled cuffs catch the light and have a darker folded edge.
            self.loft('clothLight',[(1.071,ex,.010,.051,.053),(1.079,ex,.010,.057,.057),
                (1.088,ex,.011,.054,.057),(1.098,ex,.010,.058,.059),(1.114,ex,.010,.054,.056)],up)
            self.loft('hem',[(1.080,ex,.010,.054,.055),(1.083,ex,.01,.055,.056)],up)
            self.line('seam',[(ux+s*.056,1.36,.032),(ux+s*.062,1.29,.031),(ex+s*.044,1.136,.029)],.0017,up)
            def elbow_weight(p):
                t=max(0,min(1,(p[1]-1.07)/.055))
                return ((lo,1.-t),(up,t)) if t else lo
            self.loft('skin',[(.866,hx,.021,.025,.029),(.90,hx,.02,.029,.032),
                (.943,hx,.018,.032,.035),(1.029,ex+.003*s,.014,.045,.044),
                (1.076,ex,.01,.046,.046),(1.12,ex,.01,.040,.043)],elbow_weight)
            self.loft('skin',[(.807,hx,.02,.018,.032),(.817,hx,.02,.022,.04),
                (.847,hx+.001*s,.02,.025,.041),(.872,hx,.021,.023,.033),(.891,hx,.02,.023,.027)],hand)
            for name,offset,length,rad in [('Index',.027,.069,.0105),('Middle',.009,.077,.011),
                                          ('Ring',-.009,.071,.010),('Pinky',-.025,.056,.0089)]:
                j=name+'.'+side; jt=name+'Tip.'+side; start=self.joints[j]; mid=self.joints[jt]
                end=(hx-.013*s,.813-length,.021+offset+.001)
                self.link('skin',start,mid,rad,rad*.94,j,10)
                self.ell('skin',mid,(rad,rad,rad),jt,10,5)
                self.link('skin',mid,end,rad*.96,rad*.76,jt,9)
                self.ell('skin',end,(rad*.79,rad*.83,rad*.79),jt,10,6)
                self.ell('nail',(end[0]+s*rad*.72,end[1]+.002,end[2]),(.0012,.005,.0048),jt,8,5)
                # Raised knuckle and a low tendon ridge across the back of the moving hand.
                self.ell('skin',(hx+s*.015,start[1]+.006,start[2]),(.0075,.008,.0067),hand,10,6)
                self.line('skin',[(hx+s*.017,.821,start[2]),(hx+s*.023,.843,start[2]*.72+.006),
                                  (hx+s*.018,.872,start[2]*.52+.009)],.0018,hand)
            base=self.joints['Thumb.'+side]; ttip=self.joints['ThumbTip.'+side]
            self.link('skin',base,ttip,.014,.012,'Thumb.'+side,10)
            te=add(ttip,(-s*.008,-.022,.005))
            self.link('skin',ttip,te,.012,.009,'ThumbTip.'+side,10)
            self.ell('skin',te,(.009,.009,.009),'ThumbTip.'+side,10,5)
            self.line('skinShade',[(hx-s*.019,.850,.003),(hx-s*.024,.844,.014),
                                    (hx-s*.023,.838,.030)],.00085,hand,5)

    def body(self):
        f=.93 if self.woman else 1.
        def clothweight(p):
            y=p[1]
            if y<1.0: return 'Hips'
            if y<1.08:
                a=(y-1.)/.08;return (('Hips',1-a),('Spine',a))
            if y<1.23:
                a=(y-1.08)/.15;return (('Spine',1-a),('Chest',a))
            return 'Chest'
        rings=[(.851,0,.002,.185,.130),(.871,0,.001,.184,.129),(.920,0,0,.171,.122),
               (.974,0,0,.154,.110),(1.033,0,.004,.132 if self.woman else .145,.097),
               (1.103,0,.001,.14,.093),(1.166,0,.004,.148,.096),
               (1.221,0,.008,.160,.108),(1.278,0,.003,.173,.108),
               (1.332,0,-.002,.187,.104),(1.373,0,-.003,.192,.091),
               (1.396,0,-.003,.166,.081),(1.412,0,-.002,.123,.068),(1.425,0,0,.073,.060)]
        self.loft('cloth',[(y,x,z,rx*f,rz) for y,x,z,rx,rz in rings],clothweight,24)
        def face_z(x,y):
            k=0
            while k<len(rings)-2 and rings[k+1][0]<y: k+=1
            a,b=rings[k:k+2];t=max(0,min(1,(y-a[0])/(b[0]-a[0])))
            rx=f*(a[3]*(1-t)+b[3]*t);rz=a[4]*(1-t)+b[4]*t
            return a[2]*(1-t)+b[2]*t+math.sqrt(max(.01,1-(x/rx)**2))*rz+.002
        def surface(x,y,z=0): return (x,y,face_z(x,y)+z)
        # A narrow stitched placket, pressed collar and individually raised buttons.
        placket=.017 if self.woman else .011
        xs=.025 if self.woman else 0
        for a,b in zip(rings,rings[1:]):
            y0,y1=a[0],b[0]
            self.patch('clothLight',[surface(xs-placket/2,y0),surface(xs+placket/2,y0),
                        surface(xs+placket/2,y1),surface(xs-placket/2,y1)],clothweight)
        for y in [1.372,1.301,1.229,1.156,1.083,1.010,.937,.879]:
            self.ell('button',surface(xs,y,.0025),(.0048,.005,.0026),clothweight,8,4)
        for s in (-1,1):
            # A creased lapel follows the convex shirt surface in a fan of small triangles.
            lapel=[surface(s*.060,1.417,.004),surface(s*.079,1.410,.004),surface(s*.087,1.401,.004),
                   surface(s*.065,1.378,.004),surface(s*.043,1.356,.004),surface(s*.028,1.374,.005),
                   surface(s*.014,1.390,.005),surface(s*.038,1.406,.005)]
            cen=surface(s*.052,1.394,.008)
            self.shape('clothLight',[cen]+lapel,[(0,1+k,1+(k+1)%len(lapel)) for k in range(len(lapel))],'Chest')
            folds=[surface(s*.115,.872),surface(s*.121,.883),surface(s*.111,.917)]
            self.patch('seam',folds,'Hips')
            self.line('seam',[surface(s*.130,1.105),surface(s*.135,1.152),surface(s*.134,1.184)],.0015,clothweight)
        if not self.woman:
            sx=.087; p=[surface(sx-.028,1.321,.002),surface(sx+.027,1.321,.002),surface(sx+.026,1.266,.003),
                surface(sx,1.254,.004),surface(sx-.026,1.266,.003)]
            self.patch('clothLight',p,'Chest');self.line('hem',p[:2],.0022,'Chest')
        self.loft('skin',[(1.394,0,-.005,.051,.048),(1.43,0,-.006,.053,.051),
                (1.46,0,-.003,.049,.045),(1.505,0,.005,.052,.052)],'Neck',18)
        for side,s in [('L',1),('R',-1)]:
            thigh='Thigh.'+side;shin='Shin.'+side;foot='Foot.'+side;toe='Toe.'+side
            x=.099*s
            def leg_w(p):
                y=p[1]
                if y>.84:
                    v=min(.95,(y-.84)/.12)
                    return ((thigh,1-v),('Hips',v))
                v=max(0,min(1,(y-.422)/.105))
                return ((shin,1-v),(thigh,v))
            fold_y=.10 if self.team else 0
            self.loft('pants',[(.176+fold_y,.101*s,-.006,.054,.056),(.195+fold_y,.100*s,-.007,.061,.061),
                (.217+fold_y*.92,.100*s,-.006,.058,.059),(.245+fold_y*.82,.099*s,-.005,.063,.066),
                (.305+fold_y*.44,.099*s,-.004,.064,.067),(.369+fold_y*.18,.099*s,-.004,.068,.072),
                (.414,.099*s,.002,.063,.070),(.450,.099*s,.012,.071,.077),(.478,.099*s,.014,.067,.073),
                (.504,.098*s,.01,.071,.077),(.586,.095*s,.006,.076,.085),(.70,.09*s,.003,.084,.091),
                (.800,.083*s,0,.080,.083),(.842,.074*s,0,.074,.075),
                (.878,.064*s,-.001,.062,.065),(.916,.061*s,0,.057,.061)],leg_w)
            self.loft('pFold',[(.174+fold_y,x,-.005,.054,.055),(.181+fold_y,x,-.006,.060,.061),
                 (.193+fold_y,x,-.006,.061,.063),(.205+fold_y,x,-.006,.061,.062)],shin)
            self.patch('pFold',[(x+s*.05,.439,.048),(x+s*.008,.453,.083),(x-s*.031,.462,.077),
                                 (x+s*.011,.449,.084)],leg_w)
            self.loft('skin',[(.061,x,-.005,.031,.033),(.08,x,-.006,.034,.036),
                 (.125,x,-.007,.033,.035),(.19,x,-.007,.039,.043),
                 (.192+fold_y,x,-.007,.045,.048)],shin)
            self.ell('skin',(x,.057,.042),(.041,.039,.100),foot,16,8)
            self.ell('skin',(x,.04,.107),(.046,.027,.050),toe,16,6)
            self.ell('sole',(x,.018,.051),(.048,.015,.118),foot,18,6)
            self.ell('edge',(x,.022,.051),(.047,.007,.116),foot,18,5)
            for i in range(5):
                px=x+s*(i-2)*.014;z=.140-abs(i-1.1)*.006
                self.ell('skin',(px,.043,z),(.009 if i else .012,.010,.020),toe,8,5)
            for z in [.017,.085]:
                self.line('shoe',[(x-.041,.042,z+.014),(x-.029,.070,z+.009),
                     (x,.087 if z<.04 else .069,z),(x+.025,.072 if z<.04 else .062,z-.009),
                     (x+.043,.041,z-.018)],.0065,foot)
            self.line('shoe',[(x-.038,.052,.005),(x-.034,.078,-.046),
                   (x+.028,.078,-.051),(x+.037,.058,-.005)],.0055,foot)

    def face(self):
        j='Head'; f=.94 if self.woman else 1.
        profile=[(1.479,.010,.028,.037),(1.486,.032,.037,.045),(1.506,.056,.024,.065),
                 (1.529,.070,.013,.080),(1.555,.078,.006,.090),(1.580,.082,.004,.094),
                 (1.607,.083,.003,.094),(1.628,.084,.003,.096),(1.650,.085,.001,.094),
                 (1.676,.078,-.001,.086),(1.698,.059,-.006,.062),(1.710,.023,-.009,.033)]
        self.loft('skin',[(y,0,z,x*f,rz) for y,x,z,rz in profile],j,30)
        def skinz(x,y):
            k=0
            while k<len(profile)-2 and profile[k+1][0]<y: k+=1
            a,b=profile[k:k+2];t=max(0,min(1,(y-a[0])/(b[0]-a[0])))
            w=(a[1]*(1-t)+b[1]*t)*f
            return a[2]*(1-t)+b[2]*t+math.sqrt(max(.01,1-(x/w)**2))*(a[3]*(1-t)+b[3]*t)
        def front(x,y,n=.001):return (x,y,skinz(x,y)+n)
        for s in (-1,1):
            self.ell('skin',(s*.080*f,1.565,.003),(.016,.032,.018),j,12,8)
            self.ell('skinShade',(s*.091*f,1.566,.008),(.0065,.018,.010),j,10,6)
            self.line('skin',[(s*.091*f,1.582,.001),(s*.095*f,1.576,.009),(s*.093*f,1.566,.014)],.0027,j)
            cy=1.592; mid=.0335*f*s; width=.023*f
            # Eye contour projects onto the cheek and forehead profile.
            lids=[]; bot=[]
            for i in range(9):
                t=i/8; x=mid+s*(2*t-1)*width; base=cy+.0024*(2*t-1)
                lids.append(front(x,base+.0056*math.sin(PI*t),.0028+.0018*math.sin(PI*t)))
                bot.append(front(x,base-.0039*math.sin(PI*t),.0026+.0011*math.sin(PI*t)))
            verts=[];tri=[]
            for a,b in zip(bot,lids):verts.extend((a,b))
            for k in range(8):tri.extend(((2*k,2*k+2,2*k+1),(2*k+1,2*k+2,2*k+3)))
            self.shape('sclera',verts,tri,j)
            # Narrow almond-shaped iris follows the local curvature, visible between lids.
            self.ell('eye',front(mid,cy,.0052),(.0069,.0051,.0022),j,14,7)
            self.ell('hair',front(mid,cy,.0067),(.0035,.0041,.001),j,10,5)
            self.ell('light',front(mid-.0019,cy+.0015,.0076),(.0009,.0010,.00055),j,7,4)
            self.line('brow',lids,.00155 if self.woman else .0014,j)
            self.line('skinShade',bot[1:8],.00105,j)
            self.line('skinShade',[front(mid+s*(2*t-1)*width,cy+.004+.006*math.sin(PI*t),.002) for t in (.17,.33,.5,.67,.83)],.00115,j)
            px=[.011,.025,.039,.053,.061]
            top=[1.611,1.617,1.619,1.617,1.611];low=[1.606,1.610,1.612,1.6115,1.610]
            self.patch('brow',[front(s*x*f,y,.002) for x,y in zip(px,top)]+
                       [front(s*x*f,y,.002) for x,y in reversed(list(zip(px,low)))],j)
        nr=[(1.550,0,.094,.009,.004),(1.555,0,.099,.015,.008),
            (1.561,0,.101,.015,.011),(1.568,0,.099,.011,.012),(1.582,0,.095,.009,.009),
            (1.600,0,.094,.006,.006),(1.612,0,.094,.004,.004)]
        self.loft('skin',nr,j,12)
        for s in (-1,1):
            self.ell('skin',(s*.012,1.555,.098),(.007,.006,.010),j,10,6)
            self.ell('skinShade',(s*.011,1.5533,.105),(.0038,.0018,.0015),j,8,5)
        mx=.025 if self.woman else .024; my=1.529
        self.patch('lip',[front(-mx,my,.002),front(-.012,my+.0033,.003),front(-.005,my+.0051,.0045),
                      front(0,my+.0037,.005),front(.005,my+.0051,.0045),front(.012,my+.003,.004),
                      front(mx,my,.002),front(0,my-.0006,.0055)],j)
        self.patch('lipLight',[front(-mx,my,.002),front(0,my-.0012,.005),
                   front(mx,my,.002),front(.012,my-.0043,.0046),front(0,my-.0058,.0048),front(-.011,my-.004,.0046)],j)
        self.line('lip',[front(-mx,my,.0023),front(-.01,my-.0004,.005),front(0,my-.001,.0056),
                           front(.01,my-.0003,.005),front(mx,my,.0023)],.0008,j)
        hs=40; verts=[]; tris=[]
        for row in range(9):
            t=row/8
            for i in range(hs):
                a=i*2*PI/hs
                # Fringe high at the front, hair continues naturally into the nape.
                h0=1.601+.048*math.cos(a)-.020*math.sin(a)**2
                fringe=.012 if self.woman else .021
                h0+=fringe*math.sin(2*a+(.61 if self.woman else -.48))*max(0,math.cos(a))
                y=h0+(1.732-h0)*math.sin(t*PI/2)
                # Follow actual skull cross-section to avoid clipping broad temples.
                k=0
                while k<len(profile)-2 and profile[k+1][0]<y:k+=1
                p,q=profile[k:k+2]
                v=max(0,min(1,(y-p[0])/(q[0]-p[0])))
                w=(p[1]*(1-v)+q[1]*v)*f+.0055; rz=p[3]*(1-v)+q[3]*v+.006
                if y>1.680:
                    crown=min(1,(y-1.680)/.052)
                    w=.081*f*math.sqrt(max(.00001,1-crown*crown))
                    rz=.090*math.sqrt(max(.00001,1-crown*crown))
                z=p[2]*(1-v)+q[2]*v
                # Suppress the covered portion of the coif inside the fabric hat.
                tuck=min(1,max(0,(y-1.631)/.024)) if self.team else 0
                verts.append((w*(1-.21*tuck)*math.sin(a),y-.015*tuck,
                              z+rz*(1-.22*tuck)*math.cos(a)))
        for row in range(8):
            for i in range(hs):
                a=row*hs+i;b=row*hs+(i+1)%hs
                tris.extend(((a,b,a+hs),(b,b+hs,a+hs)))
        self.shape('hair',verts,tris,j)
        if not self.team:
            # Curvilinear fillets run from the visible hairline to the crown in the direction of the part.
            for strand in range(24):
                angle=(strand/24)*hs
                path=[]
                for row in range(7):
                    phase=(angle+((3.2 if self.woman else 4.6)*row/6))%hs
                    i=int(phase);p=mix(verts[row*hs+i],verts[row*hs+(i+1)%hs],phase-i)
                    radial=norm((p[0],max(0,p[1]-1.644)*.9,p[2]+.006))
                    path.append(add(p,mul(radial,.00060)))
                for k in range(len(path)-1):
                    self.link('hairShine',path[k],path[k+1],.0009*(1-.075*k),.0008*(1-.075*k),j,6)
        if self.woman:
            self.ell('hair',(0,1.563,-.079),(.070,.061,.055),j,18,11)
            self.ell('hairTie',(0,1.537,-.109),(.044,.028,.026),j,14,7)
            self.ell('hair',(0,1.526,-.121),(.048,.043,.040),j,20,10)
            for s in (-1,1):
                self.line('hair',[(s*.064,1.634,.063),(s*.074,1.611,.042),
                                   (s*.080,1.584,.021),(s*.078,1.572,.017)],.0035,j,7)
        else:
            # Asymmetric swept part. Tapered locks soften the forehead silhouette.
            for i in range(7):
                x=(i-3)*.011
                self.patch('hair',[front(x-.014,1.655,.002),front(x+.002,1.664,.004),
                           front(x+.020,1.655,.002),front(x+.011,1.643+.003*abs(i-4),.003)],j)
        for s in (-1,1):
            self.patch('hair',[(s*.073*f,1.625,.046),(s*.082*f,1.627,.021),
                         (s*.084*f,1.585,.018),(s*.081*f,1.574,.028),(s*.078*f,1.601,.044)],j)

    def accessories(self):
        if self.team:
            rings=[(1.414,0,0,.069,.059),(1.424,0,0,.072,.062),(1.438,0,-.001,.065,.061),
                   (1.452,0,-.003,.056,.057)]
            self.loft('scarf',rings,'Neck',20)
            for y,rz in [(1.424,.064),(1.438,.063)]:
                self.loft('plaid',[(y,0,-.001,.071,rz),(y+.003,0,-.001,.071,rz)],'Neck',20)
            for i in range(18):
                a=i*2*PI/18
                self.line('plaid',[(.070*math.sin(a),1.424,.064*math.cos(a)),
                           (.065*math.sin(a),1.438,.061*math.cos(a))],.0014,'Neck',4)
            for s in (-1,1):
                def fabric(u,v):
                    xx=s*(.018+.035*v+.005*math.sin(2*PI*v))+(.037-.007*v)*(u-.5)
                    yy=1.425-(.126 if s>0 else .147)*v+.003*math.sin(PI*u)*v
                    zz=.065+.050*math.sin(v*PI*.57)+.0045*math.cos(u*PI*2+v*1.6)+.0015*s
                    return (xx,yy,zz)
                scarf=[fabric(i/6,j/16) for j in range(17) for i in range(7)]
                triangles=[]
                for jrow in range(16):
                    for i in range(6):
                        k=jrow*7+i;triangles.extend(((k,k+7,k+1),(k+1,k+7,k+8)))
                self.shape('scarf',scarf,triangles,'Chest')
                for i in range(10):
                    a=fabric((i+.3)/10,1);self.link('scarf',a,add(a,(.0012*math.sin(i),-.006-.002*(i%2),.001)),.0006,.0004,'Chest',5)
            if self.fp: return
            # Circular asymmetric crushed cotton brim and fabric crown.
            j='Head';verts=[];tris=[];n=34
            for row,(rx,rz,h) in enumerate([(.077,.086,1.642),(.104,.114,1.645),(.135,.142,1.636),
                                           (.138,.145,1.641),(.109,.119,1.651),(.085,.097,1.652)]):
                for i in range(n):
                    t=2*PI*i/n
                    wig=(max(0,row==2 or row==3)*(.006*math.cos(3*t+.3)+.003*math.sin(5*t)))
                    verts.append((rx*math.sin(t),h+wig,rz*math.cos(t)-.004))
            for k in range(5):
                for i in range(n):
                    a=k*n+i;b=k*n+(i+1)%n;tris.extend([(a,b,a+n),(b,b+n,a+n)])
            self.shape('hatBrim',verts,tris,j)
            self.loft('hat',[(1.644,0,-.001,.090,.103),(1.665,0,0,.093,.105),
                 (1.683,0,-.002,.089,.100),(1.704,.004,-.006,.082,.090),
                 (1.731,-.003,-.008,.064,.069),(1.738,.000,-.011,.037,.047)],j,24)
            self.loft('hatBand',[(1.650,0,-.001,.093,.105),(1.663,0,0,.095,.107)],j,24)
            for theta in (.35,1.88,3.43,4.91):
                self.line('hatBrim',[(a*math.sin(theta),h,b*math.cos(theta)+z)
                          for a,b,h,z in [(.092,.105,1.664,0),(.090,.102,1.681,-.002),(.083,.092,1.703,-.006),
                                      (.065,.070,1.730,-.008)]],.0013,j,5)
            strap=[(-.14,1.409,.031),(-.112,1.373,.084),(-.068,1.301,.110),
                (.022,1.193,.115),(.088,1.105,.087),(.133,1.041,.052),(.153,1.005,.031)]
            def strap_w(p):return 'Chest' if p[1]>1.2 else 'Spine'
            for a,b in zip(strap,strap[1:]):
                self.patch('bag',[add(a,(-.012,-.004,.002)),add(a,(.013,.005,.002)),
                           add(b,(.013,.005,.002)),add(b,(-.012,-.004,.002))],strap_w)
            backstrap=[(-.14,1.409,.031),(-.128,1.404,-.032),(-.111,1.374,-.079),
                (-.084,1.312,-.101),(-.025,1.223,-.097),(.051,1.133,-.093),(.112,1.061,-.064),(.153,1.005,-.027)]
            for a,b in zip(backstrap,backstrap[1:]):
                self.patch('bag',[add(a,(-.012,-.006,-.001)),add(a,(.012,.006,-.001)),
                                 add(b,(.012,.006,-.001)),add(b,(-.012,-.006,-.001))],strap_w)
            self.loft('bag',[(.837,.150,.014,.041,.074),(.850,.154,.016,.047,.083),
                 (.934,.153,.017,.051,.081),(.985,.151,.016,.046,.078),(.997,.145,.016,.037,.067)],'Hips',12)
            # Side flap curls over the pouch with a stitched lower edge and a small brass clasp.
            flap=[];faces=[]
            for row in range(7):
                t=row/6
                for col in range(11):
                    u=col/10;angle=(u-.5)*2.34
                    flap.append((.155+(.049+.008*math.sin(PI*t))*math.cos(angle),
                                 .983-.077*t+.010*(2*u-1)**4*t,
                                 .016+(.078+.005*math.sin(PI*t))*math.sin(angle)))
            for row in range(6):
                for col in range(10):
                    k=row*11+col;faces.extend(((k,k+11,k+1),(k+11,k+12,k+1)))
            self.shape('bagTrim',flap,faces,'Hips');self.line('bag',flap[-11:],.0014,'Hips')
            self.ell('brass',(.211,.920,.016),(.003,.005,.006),'Hips',12,5)
        elif self.woman:
            # Textile pocket contains a folded cloth, used as a small identity cue.
            points=[(-.112,1.012,.069),(-.054,1.019,.097),(-.054,.963,.110),(-.083,.950,.099),(-.117,.962,.081)]
            self.patch('seam',points,'Hips')
            self.line('hem',points[:2],.002,'Hips')
        else:
            self.patch('pFold',[(.135,.725,.081),(.157,.721,.056),(.159,.677,.054),(.130,.684,.083)],'Thigh.L')

    def pose(self,name,t):
        e={}; slides={}
        def r(b,x=0,y=0,z=0): e[b]=(x,y,z)
        def hands(side,curl):
            s=1 if side=='L' else -1
            for finger,n in [('Index',.91),('Middle',1.),('Ring',1.03),('Pinky',1.10)]:
                r(finger+'.'+side,0,0,-s*curl*n)
                r(finger+'Tip.'+side,0,0,-s*curl*n*.87)
            r('Thumb.'+side,curl*.27,0,-s*curl*.28)
        phase=t/DURATIONS[name]*2*PI
        r('Spine',2); r('Chest',-1); r('Head',-1)
        for side,s in [('L',1),('R',-1)]:
            r('UpperArm.'+side,-5,0,2*s);r('Forearm.'+side,-9)
            if self.fp:r('UpperArm.'+side,-34,0,3*s);r('Forearm.'+side,-49)
            hands(side,16)
        if name=='Idle':
            r('Spine',2+.85*math.sin(phase))
            r('Chest',-1.3-.55*math.sin(phase),.7*math.sin(phase))
            r('Head',-.4-.9*math.sin(phase),(-1.5 if self.woman else 1.5)*math.sin(phase))
            slides['Hips']=(.0014*math.sin(phase),.0017*(1-math.cos(phase)),0)
        if name in ('Walk','Escort','Turn'):
            guide=name=='Escort';tw=name=='Turn'
            if tw: r('Root',0,86*smooth(.08,1.38,t),0)
            wave=math.cos(phase)
            for side,s in [('L',1),('R',-1)]:
                cyc=phase+(0 if s==1 else PI); swing=math.cos(cyc)
                amount=14 if guide else 24
                thigh=-amount*swing-3
                knee=7+max(math.sin(cyc-PI*.84),0)**1.2*(27 if guide else 50)
                if tw: thigh*=.55;knee*=.66
                ankle=-.63*(thigh+knee)+7*math.sin(cyc)
                r('Thigh.'+side,thigh,0,0)
                r('Shin.'+side,knee)
                r('Foot.'+side,ankle)
                r('Toe.'+side,9*max(0,-swing))
                aa=11 if guide else 20
                if self.fp:r('UpperArm.'+side,-40+aa*.26*swing,0,3*s);r('Forearm.'+side,-42+4*swing)
                else:
                    r('UpperArm.'+side,aa*swing-5,2*s*swing,s*(4+(11 if guide and self.woman else 0)))
                    r('Forearm.'+side,-13-6*max(0,-swing))
            r('Hips',0,-3.5*wave,1.6*math.sin(phase))
            r('Chest',4 if guide else 3,4*wave,-1.5*math.sin(phase));r('Head',1.6,(-7 if self.woman and guide else 0)-wave)
        if name in ('Crouch','AssistedRise','HelpUp'):
            if name=='Crouch':
                crouch=smooth(.10,.95,t)*(1-smooth(1.72,2.67,t)); reach=0.
            elif name=='AssistedRise':
                crouch=(1-smooth(.98,2.54,t))+.05*math.sin(PI*smooth(2.54,3.17,t))
                reach=smooth(.12,.68,t)*(1-smooth(2.46,3.25,t))
            else:
                crouch=.80*smooth(.04,.72,t)*(1-smooth(.98,2.54,t))
                reach=smooth(.12,.68,t)*(1-smooth(2.46,3.25,t))
            low=67 if name=='AssistedRise' else 50
            for side,s in [('L',1),('R',-1)]:
                r('Thigh.'+side,-crouch*low,0,0);r('Shin.'+side,crouch*(low+46));r('Foot.'+side,-crouch*46)
                if self.fp:
                    r('UpperArm.'+side,-34-17*crouch,0,3*s)
                    r('Forearm.'+side,-49+9*crouch)
                else:
                    r('UpperArm.'+side,-5-51*crouch,s*2*crouch,s*(2+5*crouch))
                    r('Forearm.'+side,-9-22*crouch)
            r('Chest',crouch*13);r('Spine',2+crouch*23);r('Head',-4-18*crouch,5*reach)
            if name=='AssistedRise':
                r('UpperArm.L',-18-28*crouch-31*reach,-6,5)
                r('Forearm.L',-15-14*crouch-18*reach)
                hands('L',17+13*reach)
            if name=='HelpUp':
                r('UpperArm.L',-25-38*reach,2,7);r('Forearm.L',-19-17*reach);hands('R',16+42*reach)
        if name=='RegainBalance':
            k=math.sin(t/DURATIONS[name]*2*PI)*math.sin(t/DURATIONS[name]*PI)**1.4
            r('Hips',0,1.5*k,-4*k);r('Spine',5,0,6*k);r('Head',-4,4*k)
            for side,s in [('L',1),('R',-1)]:
                r('UpperArm.'+side,-16-4*s*k,0,s*(7+15*abs(k)))
                r('Forearm.'+side,-19-7*abs(k))
        if name=='Guide':
            k=smooth(.07,.73,t)*(1-smooth(1.73,2.43,t))
            r('UpperArm.L',-5-74*k,24*k,2+15*k)
            r('Forearm.L',-9-12*k); r('Head',-1,29*k);r('Chest',0,9*k)
            hands('L',16+32*k);r('Index.L',0,0,-16*(1-k));r('IndexTip.L',0,0,-14*(1-k))
        if name=='OpenDoor':
            k=smooth(.74,1.07,t)*(1-smooth(2.20,2.56,t))
            hands('R',15+52*k)
            r('UpperArm.L',-33-7*k,-6,4)
            r('Forearm.L',-47-9*k)
        rotations={k:quat(v) for k,v in e.items()}
        if name in ('Crouch','AssistedRise','HelpUp','Walk','Escort','Turn'):
            # Pin the lowest sole to its bind floor, accounting for the knee and ankle.
            positions,qs=self.fk(rotations,{})
            floor=1e9
            for sn in ('L','R'):
                b='Foot.'+sn
                for z in (-.047,.118):
                    p=add(positions[b],qrot(qs[b],(0,-.077,z)))
                    floor=min(floor,p[1])
            dz=0
            if name in ('Crouch','AssistedRise','HelpUp'):
                dz=(self.joints['Foot.L'][2]-positions['Foot.L'][2])
            slides['Hips']=(0,.008-floor,dz)
        return rotations,slides

    def export(self,partner):
        joints=list(self.joints); joint_ids={j:i for i,j in enumerate(joints)}
        materials=[m for m in self.materials if m in self.geometry]
        binary=bytearray();views=[];acc=[]
        def accessor(data,fmt,arity,component,kind,bounds=False,target=None):
            while len(binary)%4:binary.append(0)
            off=len(binary); pack=struct.Struct('<'+fmt*arity)
            for row in data:binary.extend(pack.pack(*row))
            v={'buffer':0,'byteOffset':off,'byteLength':len(binary)-off}
            if target:v['target']=target
            views.append(v)
            out={'bufferView':len(views)-1,'componentType':component,'count':len(data),'type':kind}
            if bounds:
                out.update(min=[min(col) for col in zip(*data)],max=[max(col) for col in zip(*data)])
            acc.append(out);return len(acc)-1
        prims=[];vcount=tcount=0
        for mat in materials:
            points=[];ns=[];ji=[];jw=[];indices=[]
            for shape_verts,normals,assign,tri in self.geometry[mat]:
                base=len(points)
                points.extend(shape_verts);ns.extend(normals);indices.extend((base+i,) for i in tri)
                for w in assign:
                    w=((w,1.),) if isinstance(w,str) else w
                    ids=[joint_ids[v[0]] for v in w];vals=[v[1] for v in w]
                    ids+=([0]*(4-len(ids)));vals+=([0.]*(4-len(vals)))
                    ji.append(ids);jw.append(vals)
            attributes={'POSITION':accessor(points,'f',3,5126,'VEC3',True,34962),
                        'NORMAL':accessor(ns,'f',3,5126,'VEC3',False,34962),
                        'JOINTS_0':accessor(ji,'B',4,5121,'VEC4',False,34962),
                        'WEIGHTS_0':accessor(jw,'f',4,5126,'VEC4',False,34962)}
            prims.append({'attributes':attributes,'indices':accessor(indices,'H',1,5123,'SCALAR',False,34963),
                          'material':materials.index(mat),'mode':4})
            vcount+=len(points);tcount+=len(indices)//3
        matrices=[]
        for x,y,z in self.joints.values():
            matrices.append((1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.,-x,-y,-z,1.))
        ibm=accessor(matrices,'f',16,5126,'MAT4')
        root=0
        nodes=[{'name':'Character','scale':[self.scale]*3,'children':[1,2]},
               {'name':'CostumeAndBody','mesh':0,'skin':0}]
        idle,idle_t=self.pose('Idle',0)
        for j in joints:
            parent=self.parents[j]
            p=self.joints[j]
            local=sub(p,self.joints[parent]) if parent else p
            entry={'name':j,'translation':list(add(local,idle_t.get(j,(0,0,0))))}
            if j in idle:entry['rotation']=list(idle[j])
            kids=[2+joint_ids[k] for k in joints if self.parents[k]==j]
            if kids:entry['children']=kids
            nodes.append(entry)
        names=['Idle','Walk','Crouch','OpenDoor','HelpUp'] if self.fp else [
            'Idle','Walk','Crouch','Turn','Escort']+(['Guide','HelpUp'] if self.team else ['AssistedRise','RegainBalance'])
        names=['Idle','Walk','Crouch','OpenDoor','HelpUp'] if self.fp else names
        animations=[]
        for name in names:
            duration=DURATIONS[name];count=round(duration*24)
            times=[duration*i/count for i in range(count+1)]
            frames=[self.baked(name,t,partner) for t in times]
            anim={'name':name,'samplers':[],'channels':[]}
            time_accessors={}
            for j in joints:
                if self.fp and j.startswith(('Thigh','Shin','Foot','Toe','Neck','Head')):continue
                for path in ['rotation','translation']:
                    if path=='rotation':
                        ident=(0.,0.,0.,1.)
                        values=[a.get(j,ident) for a,b in frames]
                        default=idle.get(j,ident)
                    else:
                        if not any(j in b for a,b in frames):continue
                        p=self.joints[j];pr=self.parents[j];base=sub(p,self.joints[pr]) if pr else p
                        values=[add(base,b.get(j,(0,0,0))) for a,b in frames]
                        default=add(base,idle_t.get(j,(0,0,0)))
                    if all(max(abs(a-b) for a,b in zip(v,default))<1e-7 for v in values):continue
                    if path=='rotation':
                        for i in range(1,len(values)):
                            if dot(values[i-1],values[i])<0:values[i]=mul(values[i],-1)
                    # Retain transition boundaries, collapse long holds for animation importers.
                    def same(a,b):return max(abs(x-y) for x,y in zip(a,b))<1e-7
                    keep=tuple(i for i in range(len(values)) if i==0 or i==len(values)-1 or not (
                        same(values[i-1],values[i]) and same(values[i],values[i+1])))
                    if keep not in time_accessors:
                        time_accessors[keep]=accessor([(times[i],) for i in keep],'f',1,5126,'SCALAR',True)
                    n=4 if path=='rotation' else 3
                    out=accessor([values[i] for i in keep],'f',n,5126,'VEC'+str(n))
                    anim['channels'].append({'sampler':len(anim['samplers']),'target':{'node':2+joint_ids[j],'path':path}})
                    anim['samplers'].append({'input':time_accessors[keep],'output':out,'interpolation':'LINEAR'})
            animations.append(anim)
        gltf={'asset':{'version':'2.0','generator':'Mua Qua Ben Song | original character studies'},
              'scene':0,'scenes':[{'nodes':[0]}],'nodes':nodes,'meshes':[{'name':self.kind,'primitives':prims}],
              'skins':[{'name':'RiverbankRig','inverseBindMatrices':ibm,'skeleton':2,
                        'joints':[2+i for i in range(len(joints))]}],'animations':animations,
              'materials':[{'name':m,'doubleSided':True,'pbrMetallicRoughness':{
                  'baseColorFactor':lincolor(self.materials[m]),'metallicFactor':.25 if m=='brass' else 0,
                  'roughnessFactor':.38 if m in ('eye','sclera') else .84}} for m in materials],
              'accessors':acc,'bufferViews':views,'buffers':[{'byteLength':len(binary)}],
              'extras':{'unit':'m','forward':'+Z','captureFps':24,'style':'original stylized character study',
                        'handContactNodes':['Grip.R','Grip.L']}}
        jdata=json.dumps(gltf,separators=(',',':')).encode()
        jdata+=b' '*(-len(jdata)%4);binary.extend(b'\x00'*(-len(binary)%4))
        out=struct.pack('<4sII',b'glTF',2,28+len(jdata)+len(binary))+struct.pack('<I4s',len(jdata),b'JSON')+jdata
        out+=struct.pack('<I4s',len(binary),b'BIN\x00')+bytes(binary)
        path=HERE/(self.kind+'.glb');path.write_bytes(out)
        return {'file':path.name,'vertices':vcount,'triangles':tcount,'joints':len(joints),
                'materials':len(materials),'animations':{n:DURATIONS[n] for n in names}}

    def fk(self,rotations,slides):
        pos={};qs={};idq=(0,0,0,1)
        for j,p in self.joints.items():
            parent=self.parents[j]
            off=sub(p,self.joints[parent]) if parent else p
            off=add(off,slides.get(j,(0,0,0)))
            if parent:
                pos[j]=add(pos[parent],qrot(qs[parent],off))
                qs[j]=qmul(qs[parent],rotations.get(j,idq))
            else:pos[j]=off;qs[j]=rotations.get(j,idq)
        return pos,qs

    def reach(self,rotations,slides,side,point):
        # Two-link analytic solve. Keep the elbow outside the torso, the palm at the prop.
        up='UpperArm.'+side;lo='Forearm.'+side;hand='Hand.'+side;grip='Grip.'+side
        parent=self.parents[up];s=1 if side=='L' else -1
        rotations[hand]=(0,0,0,1)
        pos,qs=self.fk(rotations,slides)
        target=sub(point,pos[up]);v=norm(target); d=math.sqrt(dot(target,target))
        vA=sub(self.joints[lo],self.joints[up]);vB=sub(self.joints[grip],self.joints[lo])
        a=math.sqrt(dot(vA,vA));b=math.sqrt(dot(vB,vB))
        d=max(abs(a-b)+.0005,min(a+b-.0005,d))
        pole=(s*.56,-.78,-.20)
        perp=norm(sub(pole,mul(v,dot(pole,v))))
        parallel=(a*a+d*d-b*b)/(2*d)
        elbow=add(mul(v,parallel),mul(perp,math.sqrt(max(0,a*a-parallel*parallel))))
        shoulderq=aim(vA,elbow);lowerq=aim(vB,sub(mul(v,d),elbow))
        rotations[up]=qmul(inverse(qs[parent]),shoulderq)
        rotations[lo]=qmul(inverse(shoulderq),lowerq)

    def baked(self,name,t,partner=None):
        rotations,slides=self.pose(name,t)
        if name=='OpenDoor':
            grasp=(-.18,1.22,.48);hinge=(.49,1.22,.48);start=(-.20,1.064,.270)
            angle=math.radians(-28)*smooth(1.30,2.20,t)
            arc=(hinge[0]-.67*math.cos(angle),1.22,hinge[2]+.67*math.sin(angle))
            pt=mix(start,grasp,smooth(.04,.90,t)) if t<1.30 else arc
            pt=mix(pt,(-.22,1.086,.254),smooth(2.35,3.03,t))
            self.reach(rotations,slides,'R',mul(pt,1/self.scale))
        if name=='HelpUp' and partner:
            cr,cs=partner.pose('AssistedRise',t);p,q=partner.fk(cr,cs)
            # The woman is 0.70 m forward, facing the player. Contact is 4.5 cm up her forearm.
            mark=add(p['Hand.L'],mul(norm(sub(p['Forearm.L'],p['Hand.L'])),.045))
            mark=mul(mark,partner.scale)
            pt=(-mark[0],mark[1],.70-mark[2])
            pos,q=self.fk(rotations,slides)
            w=smooth(.03,.73,t)*(1-smooth(2.46,3.28,t))
            self.reach(rotations,slides,'R',mix(pos['Grip.R'],mul(pt,1/self.scale),w))
            leftmark=mul(mix(p['Forearm.R'],p['UpperArm.R'],.36),partner.scale)
            leftpoint=(-leftmark[0],leftmark[1],.70-leftmark[2])
            self.reach(rotations,slides,'L',mix(pos['Grip.L'],mul(leftpoint,1/self.scale),w))
        return rotations,slides


def build():
    partner=Character('civil_female');partner.rig()
    catalog=[]
    for species in ['civil_female','civil_male','teammate','first_person_arms']:
        fig=Character(species);fig.rig();fig.arms()
        if not fig.fp:
            fig.body(); fig.face(); fig.accessories()
        rec=fig.export(partner);finish(HERE/rec['file'],CHAR_MATERIALS);catalog.append(rec)
        print(json.dumps(rec),flush=True)
    return catalog


if __name__=='__main__':
    build()
