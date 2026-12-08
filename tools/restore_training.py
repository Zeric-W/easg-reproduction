"""Restore a verified prepared dataset to a new directory. Both label sets use one image tree."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
from verify_assets import entries, digest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',type=Path); p.add_argument('destination',type=Path)
    args=p.parse_args(); dest=args.destination.absolute(); stage=args.stage.resolve()
    archive_name='assets/training/spatial-sft.tar.zst'
    if dest.exists():p.error(f'Destination already exists: {dest}')
    with (stage/archive_name).open('rb') as f:
        if digest(f)!=dict(entries(stage/'SHA256SUMS'))[archive_name]:
            raise ValueError('Prepared archive checksum mismatch')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        data=Path(work)/'restored'; data.mkdir()
        subprocess.run(['tar','--zstd','--no-same-owner','-xf',str(stage/archive_name),'-C',str(data)],check=True)
        for branch in ('frame','tcp'):
            (data/branch/'images').symlink_to('../shared/images', target_is_directory=True)
        for rel, sha in entries(stage/'manifests/prepared.sha256'):
            with (data/rel).open('rb') as f:
                if digest(f)!=sha: raise ValueError(rel)
        os.rename(data,dest)
    print(dest)

if __name__=='__main__':main()
