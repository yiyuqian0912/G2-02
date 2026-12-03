#!/usr/bin/env python3
"""Build the small self-contained updater; no dependency archives are retransferred."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import tarfile
import zlib

PHASE1=Path(__file__).resolve().parents[1]
DEFAULT=PHASE1.parent/'Phase4_Multi_Source_3D/data/packages'
NAMES={'PACKAGE_MANIFEST.json','setup.sh','benchmark_rind3d_256.sh','verify_package.py','run_256.sh',
       'run_all.sh','pipeline_100k.py','pipeline_checks.py','performance_monitor.py','H20_8GPU_AUDIT.zh-CN.md',
       'pack_256_view.sh','SERVER_README.zh-CN.md','reuse_server_deps.py','H20_NUMERICS_VALIDATION.json'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package',type=Path,default=DEFAULT/'RIND3D_Update.tar.gz')
    parser.add_argument('--out',type=Path,default=DEFAULT/'RIND3D_Path_Update.py')
    args=parser.parse_args();files={}
    with tarfile.open(args.package,'r|gz') as tar:
        for member in tar:
            name=member.name.split('/',1)[-1]
            if name in NAMES and member.isfile():files[name]=tar.extractfile(member).read().decode()
    if set(files)!=NAMES:raise RuntimeError('Missing patch entries: '+str(NAMES-set(files)))
    encoded=base64.b85encode(zlib.compress(json.dumps(dict(files=files)).encode(),9)).decode()
    source=(PHASE1/'tools/rind3d_path_update.py').read_text().replace('PAYLOAD = ""','PAYLOAD = '+repr(encoded),1)
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(source);args.out.chmod(0o755)
    checksum=hashlib.sha256(source.encode()).hexdigest()
    args.out.with_name(args.out.name+'.sha256').write_text(checksum+'  '+args.out.name+'\n')
    print(json.dumps(dict(path=str(args.out),bytes=args.out.stat().st_size,sha256=checksum)))


if __name__=='__main__':main()
