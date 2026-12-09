"""Pixel-identical flat-brush replay with at most eight full-canvas clip masks cached.
Only the creative pipeline imports this module; the original renderer stays frozen.
"""
import math
from collections import OrderedDict
from PIL import Image,ImageDraw,ImageChops
def render(data,input_path=None):
 w,h=data['width'],data['height']
 im=Image.open(input_path).convert('RGB').resize((w,h)) if data['base']=='input' else Image.new('RGB',(w,h),(0,0,0))
 masks=OrderedDict()
 def clip_mask(key):
  if key in masks:
   masks.move_to_end(key)
   return masks[key]
  v=data['clips'][key]
  m=Image.new('L',(w,h),0);d=ImageDraw.Draw(m);d.polygon([tuple(p) for p in v['points']],fill=255)
  for hole in v['holes']:d.polygon([tuple(p) for p in hole],fill=0)
  masks[key]=m
  if len(masks)>8:masks.popitem(last=False)
  return m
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
  if s['clip'] is not None:mask=ImageChops.multiply(mask,clip_mask(str(s['clip'])).crop((x0,y0,x1,y1)))
  im.paste(tuple(s['color']),(x0,y0,x1,y1),mask)
 return im
