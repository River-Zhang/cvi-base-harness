"""Extract model-written Python; accept an omitted closing Markdown fence.
Never complete, rewrite, or repair Python syntax.
"""
import re

def extract_program(text):
 blocks=re.findall(r'```(?:python|py)?\s*\n(.*?)```',text,re.S)
 if blocks:return max(blocks,key=len)
 t=text.strip()
 if re.match(r'^```(?:python|py)?\s*\n',t):return t.split('\n',1)[1].removesuffix('```').rstrip()
 return t
