"""Inspect the three reconstructed props on the NERO table, entirely offline."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from . import lemon_demo

ASSET = Path(__file__).resolve().parents[1] / 'assets/plastic_produce'
MOTION = {
    'banana': dict(closed=.036, offset=(0, 0, -.003), lift=.216),
    'carrot': dict(closed=.028, offset=(.008, 0, -.003), lift=.216),
}


def scene():
    root = lemon_demo.lemon_scene()
    root.set('model', 'NERO / banana, carrot and lemon')
    assets, world = root.find('asset'), root.find('worldbody')
    table = world.find("geom[@name='grasp_table']")
    height = float(table.get('pos').split()[2]) + float(table.get('size').split()[2])
    lemon = world.find("body[@name='lemon']")
    lemon.set('pos', '-.575 .05 ' + lemon.get('pos').split()[2])
    for name in MOTION:
        prop = ET.parse(ASSET/f'{name}.xml')
        for asset in prop.find('asset'):
            if 'file' in asset.attrib:
                asset.set('file', str(ASSET/asset.get('file')))
            assets.append(asset)
        body = prop.find('worldbody/body')
        x, y, z = map(float, body.get('pos').split())
        body.set('pos', f'{x-.41} {y} {height+z}')
        world.insert(0, body)
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', choices=MOTION, default='banana')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--video', type=Path)
    modes.add_argument('--view', action='store_true', help='B banana, C carrot, Space play/pause, R reset')
    args = parser.parse_args()
    if args.view:
        lemon_demo.preview(scene(), MOTION, args.target)
    else:
        print(json.dumps(lemon_demo.run(args.video, root=scene(), target=args.target,
                                        **MOTION[args.target]), indent=2))
