"""Metric heightfield and land-cover masks. Coordinates are X east, Z riverward, Y up."""
import numpy as np

X0, X1, Z0, Z1 = -29., 30., -23., 29.
HOUSE_X, HOUSE_Z, HOUSE_HEIGHT = -4., -3., 1.02
RIVER_WATER, PADDY_WATER = 0., .39
PUDDLES=[(-9.69,1.97,1.04,.30,-.20),(-4.94,2.38,.48,.18,.15),
         (-1.28,3.27,.99,.21,.19),(-.36,3.49,.28,.12,-.09),
         (2.17,5.31,.16,.74,-.21),(6.43,2.05,.52,.16,-.23)]


def smooth(a, b, x):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


def near_bank(x):
    bend=10.7*smooth(12.,45.,x)-8.8*smooth(13.,47.,-x)
    scallops=.24*np.sin(x*1.70+.54*np.sin(x*.91))+.14*np.sin(x*3.9+.4)+.073*np.sin(6.6*x-.41)
    return 7.4 + 1.22*np.sin(x*.25+.4) + .62*np.sin(x*.51-1.2) + .22*np.cos(x*.97)+bend+scallops


def far_bank(x):
    bend=10.7*smooth(12.,45.,x)-8.8*smooth(13.,47.,-x)
    return 19.1 + 1.72*np.sin(x*.19+.73) + .58*np.sin(x*.43-.4)+bend+.22*np.sin(x*1.07)


def ditch_center(z):
    return 8.0 + 1.27*np.sin(z*.28+.5) + .38*np.sin(z*.69)


def path_distance(x,z):
    main = np.abs(z-(2.47+.67*np.sin(x*.30+1.12)+.26*np.sin(x*.58-.2)))
    walk = np.hypot(x - np.clip(-3.80+(z-.25)*.14,-3.8,-3.43), np.maximum(np.maximum(.25-z,z-3.1),0))
    dock = np.hypot(x - (1.7+.47*np.sin(np.clip(z-2.6,0,5)*.72)),np.maximum(np.maximum(2.6-z,z-8.55),0))
    return np.minimum(main,np.minimum(walk,dock))


def paddy_distance(x,z):
    # Low irregular polygonal field plots, separated by dry, slightly curved dykes.
    u=x+.13*z+.23*np.sin(z*.45)+.09*np.sin(z*.99)
    v=z-.12*x+.14*np.sin(x*.82)
    def box(a,b,c,d):
        return np.minimum(np.minimum(u-a,b-u),np.minimum(v-c,d-v))
    return np.maximum.reduce([box(2.5,6.1,-16.4,-3.4),box(6.85,15.2,-15.2,-3.52),
                              box(15.87,25.,-17.5,-3.2),box(-22.,-13.,-16.,-.6)])


def base_height(x,z):
    x,z=np.broadcast_arrays(x,z)
    near,far=near_bank(x),far_bank(x)
    land=np.maximum(near-z,z-far)
    ridge=.94+.13*np.sin(x*.31+z*.26)+.14*np.sin(z*.42+x*.1)+.04*np.cos(x*1.3-z*.7)
    ridge+=.28*smooth(1.,9.,z-far)
    h=-1.35+(ridge+1.35)*smooth(-2.12,1.63,land)
    # Soft accretion shelves alternate with channels cut into the higher banks.
    masking=smooth(-1.90,-.38,land)*smooth(2.05,.21,land)
    cuts=.18*np.sin(x*1.41+.56*z)+.095*np.cos(z*4.08+x*2.14)+.074*np.sin(z*2.73-x*4.26)
    h+=masking*cuts
    erosion=.071*np.sin(4.9*x+1.8*z+.71*np.sin(x*2.6-z*.7))+.050*np.sin(5.7*z-3.6*x)
    h+=masking*erosion
    tongues=smooth(-.42,.76,np.sin(.61*x-.51)+.33*np.sin(1.03*x))
    shelf=-.055+.065*land+.04*np.sin(1.25*x+z*1.82)
    shelfmask=.68*tongues*smooth(-1.42,-.26,land)*smooth(.74,.06,land)
    h=h*(1-shelfmask)+shelf*shelfmask
    # Long meandering drain has its own shallow gradient up towards flooded fields.
    creek_width=.50+.16*np.sin(z*.55)
    drain_floor=-.21+.41*smooth(5.8,-5.,z)
    influence=smooth(creek_width+1.12,creek_width-.34,np.abs(x-ditch_center(z)))
    influence*=smooth(-13.,-8.,z)*smooth(near+.4,near-1.2,z)
    h=h*(1-influence)+drain_floor*influence
    pd=paddy_distance(x,z)
    field=smooth(-.18,.68,pd)
    h=h*(1.-field)+field*(.24+.035*np.sin(x*2.4+z*.5)+.012*np.sin(z*3.15))
    # A well-walked crown is gently tamped and lower than the adjoining grassy ground.
    track=smooth(1.18,.28,path_distance(x,z))*smooth(1.4,2.31,land)*(1-influence)*(1-field)
    h-=track*(.065+.021*np.cos(z*2.41+x*.8))
    centerline=z-(2.47+.67*np.sin(x*.30+1.12)+.26*np.sin(x*.58-.2))
    rut=np.exp(-((centerline-.26-.09*np.sin(.93*x))/.235)**2)
    h-=.053*track*rut
    h+=.036*np.sin(x*2.31+z*.42)*np.sin(z*1.55+x*.45)*(1.-field*.8)
    # A level earth pad, blending back into the site outside the house footprint.
    pad=smooth(1.0,0.,np.maximum(abs(x-HOUSE_X)-3.9,abs(z-HOUSE_Z)-3.27))
    return h*(1.-pad)+HOUSE_HEIGHT*pad


def pool_radius(x,z,pool):
    cx,cz,sx,sz,theta=pool
    ax=x-cx;az=z-cz
    u=(ax*np.cos(theta)+az*np.sin(theta))/sx
    v=(-ax*np.sin(theta)+az*np.cos(theta))/sz
    v+=.28*np.sin(3.54*u+cx)+.12*np.sin(6.72*u+.25*cz)
    return np.hypot(u,v)+.16*np.sin(3.4*u+2.3*v)+.13*np.cos(5.2*u-1.4*v)+.075*np.sin(8.66*u+3.61*v)


POOL_LEVELS=[float(base_height(p[0],p[1]))-.047 for p in PUDDLES]


def height(x,z):
    h=base_height(x,z)
    for p,level in zip(PUDDLES,POOL_LEVELS):
        # Most scalar plant evaluations lie outside the small path depressions.
        if np.ndim(x)==0 and np.ndim(z)==0 and (abs(x-p[0])>1.9 or abs(z-p[1])>1.6):continue
        radius=pool_radius(x,z,p)
        bank=smooth(1.39,.49,radius)
        h=h*(1-bank)+(level-.026+.012*radius)*bank
    return h


def cover(x,z):
    h=height(x,z);pd=paddy_distance(x,z);road=path_distance(x,z)
    wav=.14*np.sin(x*2.5+.75*z)+.11*np.sin(z*3.05-x*.78)+.10*np.sin(3.81*x+.82*z)
    path=smooth(1.29,.35,road+wav)
    yard=smooth(1.55,-.48,np.maximum(abs(x-HOUSE_X)-3.27,abs(z-HOUSE_Z)-3.07)+wav)
    path=np.maximum(path,yard*.9)
    wet=np.maximum(smooth(.69,.10,h),.88*smooth(-.13,.60,pd))
    texture=.46*np.sin(.67*x+.92*z+.97*np.sin(z*.73))+.32*np.sin(1.73*z-.46*x)+.20*np.cos(2.78*x+.82*z)+.09*np.sin(4.3*z+x*2.53)
    wet=np.maximum(wet,path*(.19+.39*smooth(-.55,.82,texture)))
    for pool in PUDDLES:
        wet=np.maximum(wet,.83*smooth(1.75,.52,pool_radius(x,z,pool)))
    # Grass grows in islands around worn soil and decomposed litter beneath the eaves.
    grasspatch=.14+.70*smooth(-.60,.81,texture+.21*np.cos(.32*x-.44*z))
    porch_dist=np.hypot((x+.40)*.65,(z+.63)*1.11)
    grasspatch*=.51+.49*smooth(1.30,4.42,porch_dist)
    grass=(1.-path*.975)*(1.-wet*.95)*grasspatch
    return np.clip(grass,0,1),np.clip(wet,0,1),path
