"""Read ONLY the required public KITTI synced left-colour PNG members; verify ZIP CRC, encode local clips."""
import concurrent.futures as cf, hashlib, io, json, struct, tempfile, zipfile, zlib, os
from pathlib import Path
import cv2,numpy as np,requests,time,threading
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
R=Path(__file__).resolve().parent
DRIVES=('0027','0028','0029','0032'); FIRST=0

def make(k):
    if (R/f'{k}_source.json').is_file():return
    session=requests.Session();session.trust_env=False;session.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=.4)))
    drive=f'2011_09_26_drive_{k}';url=f'https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/{drive}/{drive}_sync.zip'
    local=threading.local();cache=R.parent/'data'/'chunks'/k;cache.mkdir(parents=True,exist_ok=True)
    def fetch(spec):
        c=cache/(spec+'.bin');mark=cache/(spec+'.txt')
        if c.is_file() and mark.is_file():return c.read_bytes(),mark.read_text()
        if not hasattr(local,'s'):
            local.s=requests.Session();local.s.trust_env=False
        for attempt in range(8):
            try:
                with local.s.get(url,headers={'Range':f'bytes={spec}'},timeout=(12,24)) as res:
                    res.raise_for_status();assert res.status_code==206;block=res.content;cr=res.headers['Content-Range'];assert len(block)==int(res.headers['Content-Length']);c.write_bytes(block);mark.write_text(cr);return block,cr
            except requests.RequestException:
                if attempt==7:raise
                time.sleep(min(attempt+1,4))
    tail,cr=fetch('-1048576');total=int(cr.split('/')[-1]); ofs=total-len(tail)
    # zipfile can parse the central directory from a tail slice; its offsets are then relative to that slice.
    with zipfile.ZipFile(io.BytesIO(tail)) as z:
        N=sum('/image_02/data/' in n and n.endswith('.png') for n in z.namelist())
        members=[z.getinfo(f'2011_09_26/{drive}_sync/image_02/data/{i:010d}.png') for i in range(FIRST,FIRST+N)]
    groups=[]
    for z in sorted(members,key=lambda q:q.header_offset):
        a=ofs+z.header_offset;b=a+30+len(z.filename.encode())+len(z.extra)+128+z.compress_size
        if not groups or a-groups[-1][1]>100000 or b-groups[-1][0]>3500000:groups.append([a,b,[z]])
        else:groups[-1][1]=max(b,groups[-1][1]);groups[-1][2].append(z)
    print(drive,'chunks',len(groups),'MB',round(sum(b-a for a,b,_ in groups)/1e6,1),flush=True); images={}; hash_acc=hashlib.sha256()
    if (R/f'{k}_source.json').exists():return
    with cf.ThreadPoolExecutor(7) as workers:
        blocks=list(workers.map(lambda g:fetch(f'{g[0]}-{g[1]-1}'),groups))
    for (a,b,items),(block,marker) in zip(groups,blocks):
        assert marker==f'bytes {a}-{b-1}/{total}'
        for z in items:
            at=ofs+z.header_offset-a; assert block[at:at+4]==b'PK\x03\x04';n,x=struct.unpack_from('<HH',block,at+26);off=at+30+n+x;data=block[off:off+z.compress_size]
            if z.compress_type==zipfile.ZIP_DEFLATED:data=zlib.decompress(data,-15)
            else:assert z.compress_type==zipfile.ZIP_STORED
            assert zlib.crc32(data)==z.CRC and len(data)==z.file_size; images[int(Path(z.filename).stem)]=data
    out=R/f'KITTI_{k}.mp4'
    with tempfile.TemporaryDirectory() as tmp:
        file=Path(tmp)/'clip.mp4';w=None
        try:
            for i in range(FIRST,FIRST+N):
                data=images[i];hash_acc.update(data);im=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR);h,wi=im.shape[:2]
                # mp4v needs even dimensions: pad by at most one pixel; do not crop or stretch the original camera image.
                im=cv2.copyMakeBorder(im,0,h%2,0,wi%2,cv2.BORDER_REPLICATE)
                if w is None: w=cv2.VideoWriter(str(file),cv2.VideoWriter_fourcc(*'mp4v'),10.,(im.shape[1],im.shape[0]));assert w.isOpened()
                w.write(im)
        finally:
            if w is not None:w.release()
        cap=cv2.VideoCapture(str(file));assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==N;cap.release();out.write_bytes(file.read_bytes())
    (R/f'{k}_source.json').write_text(json.dumps(dict(drive=drive,source=url,member='image_02/data',frames=[FIRST,FIRST+N-1],fps=10,original_size=[wi,h],source_pngs_sha256=hash_acc.hexdigest(),mp4_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),license='CC BY-NC-SA 3.0',attribution='Geiger, Lenz, Stiller, Urtasun: Vision meets Robotics: The KITTI Dataset. IJRR 2013.'),indent=2),encoding='utf8');print('verified',out.name,flush=True)
if __name__=='__main__':
    with cf.ThreadPoolExecutor(2) as pool:list(pool.map(make,DRIVES))




