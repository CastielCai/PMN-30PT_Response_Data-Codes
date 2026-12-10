"""Present archived reconstruction slices used in Fig. R15."""
from pathlib import Path
import base64,json,shutil
from PIL import Image
root=Path(__file__).resolve().parent
parts=['<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Specimen drift correction</title><style>body{font-family:Arial;max-width:1300px;margin:30px auto}img{width:100%;height:auto}section{margin-bottom:40px}</style><h1>Effect of specimen drift and its correction</h1><p>Archived comparison of reconstruction slices. Left: without correction. Right: with correction.</p>']
records=[]
for name,title in [('Pb_layer_comparison.png','Pb atomic layer'),('B_site_layer_comparison.png','B-site atomic layer')]:
    p=root/'input'/name
    with Image.open(p) as im:im.verify()
    with Image.open(p) as im:records.append(dict(file=name,width=im.width,height=im.height))
    encoded=base64.b64encode(p.read_bytes()).decode()
    parts.append(f'<section><h2>{title}</h2><img src="data:image/png;base64,{encoded}"></section>')
(root/'slice_comparison.html').write_text(''.join(parts)+'</html>',encoding='utf-8')
(root/'slice_inventory.json').write_text(json.dumps({'scope':'Archived reconstruction-slice presentation; full upstream reconstruction is outside this module.','images':records},indent=2),encoding='utf-8')
shutil.copyfile(root/'input/Fig_R15.svg',root/'Fig_R15.svg')
