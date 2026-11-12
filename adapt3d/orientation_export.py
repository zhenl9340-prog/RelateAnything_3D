"""Copy completed diagnostic assets into the existing loopback-only static site."""
import argparse
import json
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--web',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    args=p.parse_args()
    data=json.loads((args.run/'summary.json').read_text())
    if len(data['scenes']) != 6 or 'seconds' not in data:
        raise ValueError('Only a complete six-scene diagnostic may be published')
    target=args.web/'orientation'
    target.mkdir(parents=True,exist_ok=True)
    for scene in data['scenes']:
        if set(scene['angles']) != {'0','90','-90'}:
            raise ValueError('Incomplete angle comparison')
        shutil.copytree(args.run/scene['scene_id']/'frames',target/scene['scene_id']/'frames',dirs_exist_ok=True)
    shutil.copy2(args.run/'summary.json',target/'data.json')
    for suffix in ['html','css','js']:
        shutil.copy2(args.source/f'orientation.{suffix}',target/('index.html' if suffix=='html' else f'orientation.{suffix}'))
    shutil.copy2(args.source/'index.html',args.web/'index.html')
    print(target)


if __name__=='__main__':
    main()
