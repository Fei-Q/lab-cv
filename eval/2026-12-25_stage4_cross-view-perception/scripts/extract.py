"""Safely extract one split, preserving all archive paths. Never purge by default."""
from util import *
import argparse, zipfile, stat
def extract(root,split,remove=False):
    root=root.resolve(); archive=root/f'videos_tpv_{split}.zip'; dest=root/split
    need(archive.is_file(),f'Missing {archive}')
    need(not dest.exists(),f'{dest} already exists; refusing overwrite')
    tmp=root/f'.{split}.extracting';need(not tmp.exists(),f'Partial extraction exists at {tmp}; inspect/remove it manually before retry')
    with zipfile.ZipFile(archive) as z:
        entries=z.infolist();seen=set(); total=0
        for x in entries:
            p=pathlib.PurePosixPath(x.filename)
            need(not p.is_absolute() and '..' not in p.parts and '\\' not in x.filename and p.parts,'Unsafe path '+x.filename)
            need(not stat.S_ISLNK(x.external_attr>>16),'Symlink in ZIP: '+x.filename)
            need(p not in seen,'Duplicate ZIP path: '+x.filename);seen.add(p)
            if not x.is_dir():total+=x.file_size
        check_space(root,total)
        print(f'{split}: {len(entries)} entries, {total/2**30:.2f} GiB uncompressed',flush=True)
        tmp.mkdir()
        done=0
        for x in entries:
            p=safe_child(tmp,x.filename)
            if x.is_dir():p.mkdir(parents=True,exist_ok=True);continue
            p.parent.mkdir(parents=True,exist_ok=True)
            with z.open(x) as f,p.open('xb') as g:shutil.copyfileobj(f,g,8<<20)
            need(p.stat().st_size==x.file_size,'Extracted size mismatch '+str(p))
            done+=x.file_size
            print(f'{done/2**30:.2f}/{total/2**30:.2f} GiB {x.filename}',flush=True)
    # ZipExtFile verifies CRC when fully read. All archive entries succeeded.
    tmp.rename(dest)
    receipt={'archive':str(archive),'archive_bytes':archive.stat().st_size,'archive_sha256':sha(archive),'uncompressed_bytes':total,'entries':len(entries),'destination':str(dest),'crc_verified':True}
    write(root/f'{split}.extraction.json',receipt)
    if remove:archive.unlink()
    print('Verified extraction:',dest,'archive removed' if remove else 'archive retained')
if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=pathlib.Path,default=pathlib.Path(CFG['tpv']));p.add_argument('--split',choices=['train','valid','test'],required=True);p.add_argument('--remove-archive',action='store_true',help='Only after verified extraction; retain a backup externally');a=p.parse_args();extract(a.root,a.split,a.remove_archive)
