"""Public drawing constants used by the six perception tasks."""
import math
from types import MappingProxyType

VERSION = "brush-io-v3"

def runtime_globals(contract):
    if contract.get('version')!=VERSION:raise ValueError('Unsupported output contract version')
    values={'BACKGROUND':(0,0,0)};task=contract['task']
    if task=='semantic':values['PALETTE']=MappingProxyType({k:tuple(v) for k,v in contract['palette'].items()})
    if task=='instance':
        palette=tuple(tuple(c) for c in contract['instance_palette'])
        def instance_color(index):
            if type(index)!=int or not 1<=index<=len(palette):raise ValueError('Instance ID must be an integer in 1..'+str(len(palette)))
            return palette[index-1]
        values.update(INSTANCE_PALETTE=palette,instance_color=instance_color)
    if task in ('referring','reasoning'):values['FOREGROUND']=(255,255,255)
    if task=='depth':
        def depth_color(d):
            d=float(d)
            if not math.isfinite(d) or not 0<=d<=1:raise ValueError('Relative inverse depth must be finite and in [0,1]')
            return (round(255*d),)*3
        values['depth_color']=depth_color
    if task=='normals':
        def normal_color(x,y,z):
            v=tuple(float(a) for a in (x,y,z));length=math.hypot(*v)
            if not all(math.isfinite(a) for a in v) or not math.isfinite(length) or length<=1e-12:raise ValueError('Normal must be a finite nonzero vector')
            return tuple(round((a/length+1)*127.5) for a in v)
        values.update(normal_color=normal_color,NORMAL_FRONT=normal_color(0,0,1),NORMAL_AXES=MappingProxyType(contract['normal_axes']))
    return values
