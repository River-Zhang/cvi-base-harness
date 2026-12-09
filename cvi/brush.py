"""Deterministic flat brush renderer. No perception, learned models or scene templates."""
import math,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageChops
MAX_STROKES=50000
class Canvas:
 def __init__(self,width,height,base=None):
  self.width,self.height=width,height
  self.base=base
  self.strokes=[]; self.clips={}
 def clip(self,name,points,holes=None):
  self.clips[str(name)]={'points':[[float(x),float(y)] for x,y in points],'holes':holes or []}
  return str(name)
 def stroke(self,points,color,width=1,opacity=1,clip=None):
  if len(self.strokes)>=MAX_STROKES:raise ValueError(f'{MAX_STROKES:,} stroke limit exceeded')
  pts=[[float(x),float(y)] for x,y in points]
  if len(pts)<2:raise ValueError('stroke needs two points')
  if not all(math.isfinite(v) and abs(v)<1e6 for xy in pts for v in xy):raise ValueError('invalid coordinates')
  if not math.isfinite(float(width)) or not 0<width<=4096:raise ValueError('invalid width')
  if not 0<=opacity<=1:raise ValueError('invalid opacity')
  c=[int(round(max(0,min(255,float(v))))) for v in color]
  if len(c)!=3:raise ValueError('color needs RGB values')
  if clip is not None and str(clip) not in self.clips:raise ValueError('unknown clip')
  self.strokes.append({'points':pts,'color':c,'width':float(width),'opacity':float(opacity),'clip':clip})
 def polygon(self,points,color,opacity=1):
  # Generic shape convenience: exactly replayable scanline brush strokes, clipped to polygon.
  points=list(points)
  if len(points)<3:return
  name=self.clip('poly_'+str(len(self.clips)),points)
  x0=max(0,math.floor(min(x for x,y in points)));x1=min(self.width-1,math.ceil(max(x for x,y in points)))
  y0=max(0,math.floor(min(y for x,y in points)));y1=min(self.height-1,math.ceil(max(y for x,y in points)))
  for y in range(y0,y1+1):self.stroke([(x0,y),(x1,y)],color,1,opacity,name)
 def ellipse(self,cx,cy,rx,ry,color,opacity=1):
  self.polygon([(cx+rx*math.cos(t*math.tau/96),cy+ry*math.sin(t*math.tau/96)) for t in range(96)],color,opacity)
 def save(self,path):
  Path(path).write_text(json.dumps({'schema':'flat-brush/v1','width':self.width,'height':self.height,'base':'input' if self.base else 'black','clips':self.clips,'strokes':self.strokes},separators=(',',':')))
def render(data,input_path=None):
 w,h=data['width'],data['height']
 im=Image.open(input_path).convert('RGB').resize((w,h)) if data['base']=='input' else Image.new('RGB',(w,h),(0,0,0))
 masks={}
 for k,v in data['clips'].items():
  m=Image.new('L',(w,h),0);d=ImageDraw.Draw(m);d.polygon([tuple(p) for p in v['points']],fill=255)
  for hole in v['holes']:d.polygon([tuple(p) for p in hole],fill=0)
  masks[k]=m
 for s in data['strokes']:
  pts=[tuple(p) for p in s['points']];bw=s['width'];pad=bw/2+2
  x0=max(0,math.floor(min(x for x,y in pts)-pad));y0=max(0,math.floor(min(y for x,y in pts)-pad))
  x1=min(w,math.ceil(max(x for x,y in pts)+pad));y1=min(h,math.ceil(max(y for x,y in pts)+pad))
  if x1<=x0 or y1<=y0:continue
  mask=Image.new('L',(x1-x0,y1-y0),0);d=ImageDraw.Draw(mask);ps=[(x-x0,y-y0) for x,y in pts];a=round(s['opacity']*255)
  d.line(ps,fill=a,width=max(1,round(bw)),joint='curve')
  if bw>1:
   r=(bw-1)/2
   for x,y in ps:d.ellipse((x-r,y-r,x+r,y+r),fill=a)
  if s['clip'] is not None:mask=ImageChops.multiply(mask,masks[str(s['clip'])].crop((x0,y0,x1,y1)))
  im.paste(tuple(s['color']),(x0,y0,x1,y1),mask)
 return im
