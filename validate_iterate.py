import sys,time
sys.path.insert(0,'workspace/drawing-vector-prototype/app')
import server, engine
from pathlib import Path
c=server.app.test_client(); checks=[]
def check(name,cond,detail=''):
    checks.append(cond); print(name,'OK' if cond else 'NG',detail,flush=True)
check('no file 400',c.post('/api/convert',data={}).status_code==400)
check('bad job 404',c.get('/api/jobs/nope/download.svg').status_code==404)
pdf=list(Path('workspace/browser_downloads/sess-2203399193').glob('*to39-z.pdf'))[0]
r=c.post('/api/convert',data={'original':(open(pdf,'rb'),'water.pdf'),'detail':'simple','use_ocr':'false','use_auto_labels':'false'},content_type='multipart/form-data')
check('pdf convert',r.status_code==200,str(r.status_code))
orig='workspace/drawing-vector-prototype/demo_drawings/04_病院_1階平面図.png'; ins='workspace/drawing-vector-prototype/demo_drawings/07_病院_指示図_色分け.png'
r=c.post('/api/convert',data={'original':(open(orig,'rb'),'h.png'),'instruction':(open(ins,'rb'),'i.png'),'detail':'standard','use_ocr':'false','use_auto_labels':'true'},content_type='multipart/form-data')
check('instruction convert',r.status_code==200)
if r.status_code==200:
    d=r.get_json(); check('auto labels >=1',d['stats'].get('auto_label_count',0)>=1,str(d['stats'].get('auto_label_count')))
    dxf=c.get(f"/api/jobs/{d['job_id']}/download.dxf").data.decode('utf-8','ignore')
    check('dxf mm units','$INSUNITS' in dxf)
t=time.time(); r=engine.convert(Path(orig).read_bytes(),detail='standard',use_ocr=True,replace_text_with_ocr=True,use_auto_labels=False)
check('ocr labels',len(r.ocr_labels)>0,f"{len(r.ocr_labels)}件 {round(time.time()-t,1)}秒")
print('OCR sample',[x['text'] for x in r.ocr_labels[:20]],flush=True)
files=[('originals',(open(f'workspace/drawing-vector-prototype/demo_drawings/{n}','rb'),n)) for n in ['01_戸建住宅_平面図.png','02_マンション_基準階平面図.png']]
r=c.post('/api/batch',data=dict(files,detail='simple',use_ocr='false',use_auto_labels='false'),content_type='multipart/form-data')
check('batch zip',r.status_code==200 and r.data[:2]==b'PK',str(len(r.data)))
print('SUMMARY',sum(checks),'/',len(checks))
