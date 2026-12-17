"""Parametric reconstruction of the two props in IMG_5634. Dimensions in mm."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull


# Planar centre and half-width, sampled normal to the centreline at 2.7 s.
# The origin is in the thick part, with +X towards the stem.
BANANA = [
    (-114, 52, 0), (-112, 50, 4.5), (-106, 45, 9.2), (-101, 41, 12),
    (-91, 34, 15.6), (-79, 26.7, 17.5), (-68, 20.4, 18.4), (-56, 14.6, 19),
    (-43, 9.5, 19.5), (-31, 5.4, 19.6), (-18, 2, 19.9), (-5, .3, 20.4),
    (8, .15, 20.8), (15, .8, 21), (22, 2.2, 21), (34, 6.6, 21),
    (46, 13, 20.5), (52, 17.7, 19.5), (56, 22, 18.6), (59.5, 27, 16.4),
    (63, 33, 13.3), (66.5, 38.5, 10.3), (70, 44.3, 8.6), (73, 50.2, 8.9),
    (76, 56, 9.6), (79, 62, 10.1), (82, 68, 9.7), (86, 73, 5.7), (87.5, 75, 0),
]
CARROT = [
    (-82, 3.8, 0), (-81, 3.6, 3.4), (-78, 3, 5.1), (-70, 1.8, 7.4),
    (-58, .1, 10.9), (-46, -.9, 13.9), (-34, -1, 15.4), (-20, -.2, 15.9),
    (-6, .4, 15.6), (6, .7, 15.8), (21, .2, 17.6), (35, -.2, 19.6),
    (49, 0, 21), (61, .4, 21.7), (69, .7, 21.3), (75, .9, 20),
    (79, 1, 17), (81, 1, 14), (82, 1, 0),
]


def sweep(name, n, sectors, detail):
    path = np.array(BANANA if name == 'banana' else CARROT)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
    t = np.linspace(0, 1, n+1)
    center = CubicSpline(arc, path[:, :2])
    xy = center(t*arc[-1])
    direction = center(t*arc[-1], 1)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    radius = np.sqrt(PchipInterpolator(arc, path[:, 2]**2)(t*arc[-1]).clip(0))[:, None]
    radius[[0, -1]] = 0
    s = t[:, None]
    a = np.arange(sectors) * (2*np.pi/sectors)
    rng = np.random.default_rng(5634)

    def noise(length, width):
        v = gaussian_filter(rng.normal(size=(len(t), sectors)), (length, width),
                            mode=('reflect', 'wrap'))
        return v/v.std()

    seam = np.exp(-(np.sin(a)/.036)**2)
    if name == 'banana':
        shape = 1 + .015*np.cos(5*a + s) + .008*np.sin(3*a-4*s)
        # Rounded neck, slightly raised tip and a parting line on the plastic.
        height = 3*np.exp(-s*12) + 2*np.exp((s-1)*9)
        if detail:
            shape += .0017*noise(3, 1.5) + .005*seam - .029*np.exp(-((s-.84)/.004)**2)
            tone = .014*noise(11, 4) + .005*noise(1, 1) + .014*np.cos(5*a+s)
            color = [248, 225, 18] + tone[..., None]*[125, 190, 75]
    else:
        shape = 1 + .016*np.sin(3*a + 7*s) + .009*np.cos(5*a - 4*s)
        height = .7*np.cos(4*np.pi*s)
        if detail:
            folds = noise(4.5, 1.2)
            rings = np.zeros_like(folds)
            for loc in [.06, .105, .16, .23, .29, .42, .55, .76]:
                rings += np.exp(-((s-loc-.007*np.sin(a+loc*30))/.005)**2)
            shape += .016*folds + .006*noise(1.8, .85) - .022*rings + .009*seam
            tone = .027*folds + .014*noise(1.2, 1.2) + .025*noise(13, 4) - .055*rings
            color = [240, 128, 38] + tone[..., None]*[155, 220, 130]
    radial = radius*shape
    if not detail:
        radial *= 1.009 if name == 'banana' else 1.022
    x = xy[:, 0:1] - direction[:, 1:2]*radial*np.cos(a)
    y = xy[:, 1:2] + direction[:, 0:1]*radial*np.cos(a)
    z = height + radial*np.sin(a)*(1 if name == 'banana' else .94)
    if name == 'carrot':
        # Broad shoulders dip towards the stem socket.
        x -= 4.5*np.exp(-((s-1)/.018)**2 - (radius/8)**2)
    return np.stack([x, y, z], axis=-1), color if detail else None


def leaf(length, spread, lift, twist, index):
    """A thin folded blade with a raised midrib and serrated edges."""
    s = np.linspace(0, 1, 81)[:, None]
    a = np.arange(32)*np.pi/16
    u = np.cos(a)
    width = np.interp(s, [0, .08, .2, .5, .72, .94, 1], [0, 1, 3, 10, 9, 3, 0])
    width *= 1 + .068*np.sin(32*np.pi*s + index)
    lateral = width*u
    depth = (.42*np.sin(a) + .18*width*np.abs(u) + .7*np.exp(-(u/.15)**2))
    depth[[0, -1]] = 0
    tilt = twist + .35*s
    x = 74 + length*s + 1.4*u*np.sin(np.pi*s)**2
    y = 1 + spread*s + lateral*np.cos(tilt) - depth*np.sin(tilt)
    z = lift*s + 5*np.sin(s*np.pi) + lateral*np.sin(tilt) + depth*np.cos(tilt)
    vein = np.exp(-(u/.13)**2) + .32*np.exp(-(np.sin(17*s-2*abs(u))/.13)**2)
    shade = 1 + .09*np.cos(5*s+index) + .14*vein + .045*np.cos(4*a)
    color = shade[..., None]*[105, 157, 53]
    return np.stack([x, y, z], axis=-1), color


def visual(folder, name, scale):
    parts = [sweep(name, 200, 96, True)]
    if name == 'carrot':
        for i, spec in enumerate([(73, -10, 18, .2), (62, 15, 11, -.7),
                                  (49, -18, -6, .65), (50, 8, -11, .1)]):
            parts.append(leaf(*spec, i))
    # One UV atlas per object. Close each surface at the poles and wrap its seam.
    textures = []
    with (folder/f'{name}.obj').open('w') as out:
        out.write(f'# metres, +X points towards stem\nmtllib {name}.mtl\nusemtl skin\ns 1\n')
        vbase = uvbase = 1
        for k, (xyz, color) in enumerate(parts):
            n, m = xyz.shape[:2]
            xyz = np.vstack((xyz[0, :1], xyz[1:-1].reshape(-1, 3), xyz[-1, :1]))
            np.savetxt(out, xyz*scale*.001, fmt='v %.8f %.8f %.8f')
            ids = np.arange(1, len(xyz)-1).reshape(n-2, m)
            ids = np.pad(ids, ((1, 1), (0, 0)), constant_values=(0, len(xyz)-1))
            ids = np.column_stack([ids, ids[:, 0]]).ravel()
            uv = np.mgrid[:n, :m+1].reshape(2, -1).T/[n-1, m]
            uv[:, 0] = (k + .01 + .98*uv[:, 0])/len(parts)
            np.savetxt(out, uv, fmt='vt %.7f %.7f')
            base = np.arange(len(ids)).reshape(n, m+1)[:-1, :-1].ravel()
            faces = np.vstack([base[m:, None]+[0, 1, m+1], base[:-m, None]+[1, m+2, m+1]])
            pairs = np.stack([ids[faces]+vbase, faces+uvbase], axis=-1)
            np.savetxt(out, pairs.reshape(-1, 6), fmt='f %d/%d %d/%d %d/%d')
            vbase += len(xyz)
            uvbase += len(uv)
            image = color.transpose(1, 0, 2)
            textures.append(cv2.resize(image, (256, 128), interpolation=cv2.INTER_LINEAR))
    atlas = np.hstack(textures).clip(0, 255).astype(np.uint8)
    if not cv2.imwrite(str(folder/f'{name}.png'), atlas[::-1, :, ::-1]):
        raise OSError('Texture export failed')
    (folder/f'{name}.mtl').write_text(
        f'newmtl skin\nKd 1 1 1\nKs .35 .35 .35\nNs 68\nmap_Kd {name}.png\n')


def build(folder, name, mass_g, scale):
    if name not in ('banana', 'carrot') or not all(np.isfinite(v) and v > 0 for v in (mass_g, scale)):
        raise ValueError('Expected banana or carrot with positive, finite mass and scale')
    folder.mkdir(exist_ok=True, parents=True)
    visual(folder, name, scale)
    root = ET.Element('mujoco', model=f'Plastic {name}')
    assets = ET.SubElement(root, 'asset')
    ET.SubElement(assets, 'mesh', name=name, file=f'{name}.obj', smoothnormal='true', maxhullvert='64')
    ET.SubElement(assets, 'texture', name=name, type='2d', file=f'{name}.png')
    ET.SubElement(assets, 'material', name=name, texture=name, specular='.48', shininess='.55')
    xyz = sweep(name, 60, 16, False)[0]*scale*.001
    y = -.070 if name == 'banana' else .055
    body = ET.SubElement(ET.SubElement(root, 'worldbody'), 'body', name=name,
                         pos=f'0 {y} {.001-xyz[:, :, 2].min():.8f}')
    ET.SubElement(body, 'freejoint', name=f'{name}_free')
    ET.SubElement(body, 'geom', name=f'{name}_visual', type='mesh', mesh=name, material=name,
                  mass='0', contype='0', conaffinity='0', rgba='.5 .5 .5 1')
    # Adjacent convex sections share just one ring. A single hull would fill the bend.
    cuts = [0, 10, 21, 29, 36, 43, 50, 60] if name == 'banana' else [0, 25, 41, 60]
    sections = [xyz[a:b+1].reshape(-1, 3) for a, b in zip(cuts, cuts[1:])]
    hulls = [ConvexHull(section) for section in sections]
    volume = sum(h.volume for h in hulls)
    for i, hull in enumerate(hulls):
        key = f'{name}_contact_{i}'
        vertices = ' '.join(f'{x:.7f}' for x in hull.points[hull.vertices].ravel())
        ET.SubElement(assets, 'mesh', name=key, vertex=vertices)
        ET.SubElement(body, 'geom', name=key, type='mesh', mesh=key,
                      mass=f'{.001*mass_g*hull.volume/volume:.10g}', group='3', rgba='0 0 0 0',
                      contype='4', conaffinity='13', condim='6', friction='.65 .001 .00025',
                      solref='.006 1')
    ET.indent(root)
    ET.ElementTree(root).write(folder/f'{name}.xml', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for prop in ('banana', 'carrot'):
        parser.add_argument(f'--{prop}-g', type=float, default=20)
        parser.add_argument(f'--{prop}-scale', type=float, default=1)
    args = vars(parser.parse_args())
    for prop in ('banana', 'carrot'):
        build(Path(__file__).resolve().parent, prop, args[f'{prop}_g'], args[f'{prop}_scale'])
