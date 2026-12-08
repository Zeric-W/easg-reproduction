"""Verify a transferred stage against its root file manifest and optional inner tar manifests."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tarfile

def entries(manifest):
    for line in manifest.read_text().splitlines():
        checksum, path = line.split('  ', 1)
        yield path, checksum

def digest(stream):
    return hashlib.file_digest(stream, 'sha256').hexdigest()

def verify_members(archive, manifest):
    expected = dict(entries(manifest))
    with subprocess.Popen(['zstd', '-qdc', str(archive.resolve())], stdout=subprocess.PIPE) as decoder:
        with tarfile.open(fileobj=decoder.stdout, mode='r|') as tar:
            for member in tar:
                if member.isdir(): continue
                if not member.isfile() or member.name not in expected:
                    raise ValueError(f'Unexpected member {member.name} in {archive}')
                with tar.extractfile(member) as stream:
                    if digest(stream) != expected.pop(member.name):
                        raise ValueError(f'Content mismatch: {member.name}')
        # Drain the decoder to avoid SIGPIPE from trailing tar padding.
        while decoder.stdout.read(1 << 20): pass
        if decoder.wait() != 0 or expected:
            raise ValueError(f'Incomplete archive: {archive}')
    print('Verified archived files in', archive.name, flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',type=Path)
    parser.add_argument('--deep',action='store_true')
    args=parser.parse_args()
    for name, sha in entries(args.stage/'SHA256SUMS'):
        with (args.stage/name).open('rb') as f:
            if digest(f)!=sha: raise ValueError(f'Checksum mismatch: {name}')
    print('Stage file checksums verified')
    if args.deep:
        pairs=[('training/spatial-raw','raw-hdf5'),('training/spatial-sft','prepared')]
        pairs.extend((f'evaluation/rollouts-{b}',f'rollouts-{b}') for b in ('frame','tcp','official'))
        for name,inner in pairs:
            verify_members(args.stage/'assets'/(name+'.tar.zst'),args.stage/'manifests'/(inner+'.sha256'))

if __name__=='__main__': main()
