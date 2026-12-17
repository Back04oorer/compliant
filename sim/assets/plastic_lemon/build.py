"""Generate the plastic prop in metres from the IMG_5604 silhouette."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull


# Fractional tip-to-stem distance and projected diameter / widest diameter.
# Smooth the few pixels at the stem and both poles. Interpolate squared radii
# to keep round ends even where the slope of the radius tends to infinity.
PROFILE = np.array([
    (0, 0), (.005, .10), (.01, .127), (.02, .169), (.03, .201), (.05, .249),
    (.07, .312), (.09, .388), (.12, .552), (.16, .715), (.20, .806),
    (.24, .864), (.28, .907), (.32, .943), (.36, .968), (.40, .984),
    (.46, .997), (.51, 1), (.58, .995), (.65, .967), (.70, .941),
    (.75, .906), (.80, .854), (.85, .767), (.90, .632), (.93, .523),
    (.95, .448), (.97, .341), (.98, .271), (.99, .15), (.995, .065), (1, 0),
])
RADIUS_SQ = PchipInterpolator(PROFILE[:, 0], PROFILE[:, 1]**2)


def surface(n, sectors, size, detailed):
    # Long axis along X, pointed end at -X. One vertex per pole.
    s = .5 - .5 * np.cos(np.linspace(0, np.pi, n+1))[:, None]
    a = np.arange(sectors) * (2*np.pi / sectors)
    r = np.sqrt(RADIUS_SQ(s).clip(0))
    radius = r * (1 + .009*np.cos(3*a + 4*s) + .005*np.cos(5*a - 5*s))
    if detailed:
        rng = np.random.default_rng(5604)
        def noise(sigma):
            v = gaussian_filter(rng.normal(size=radius.shape), sigma, mode=('reflect', 'wrap'))
            return v / v.std()

        # Moulded pits and a narrow longitudinal parting line, visual only.
        pits = np.maximum(noise(1.2) - .65, 0)
        seam = np.exp(-(np.sin(a - 1.66) / .022)**2)
        radius += r * (.0027*noise(2.8) + .0016*noise(.65) - .007*pits + .010*seam)
        # Albedo contains no fixed specular highlights or cast shadows.
        tone = (.022*noise(6) + .009*noise(1) - .029*pits + .016*seam)
        rgb = np.array([250, 205, 21]) + tone[..., None]*[105, 235, 125]
        rgb = rgb.clip(0, 255).astype(np.uint8)
    y = radius*np.cos(a) + .022*np.sin(2*np.pi*(s-.53))
    z = radius*np.sin(a)
    xyz = np.stack(np.broadcast_arrays(s, y, z), axis=-1)
    points = np.vstack([xyz[0, :1], xyz[1:-1].reshape(-1, 3), xyz[-1, :1]])
    lo = points.min(axis=0)
    points = ((points-lo)/np.ptp(points, axis=0)-.5)*size
    if not detailed:
        return points

    # Vertex indices wrap at the seam, UV indices do not.
    idx = np.arange(1, len(points)-1).reshape(n-1, sectors)
    idx = np.pad(idx, ((1, 1), (0, 0)), constant_values=(0, len(points)-1))
    idx = np.column_stack([idx, idx[:, 0]]).ravel()
    uv = np.mgrid[0:n+1, 0:sectors+1].reshape(2, -1).T / [n, sectors]
    corners = np.arange(len(idx)).reshape(n+1, sectors+1)[:-1, :-1].ravel()
    first = corners[sectors:, None] + [0, 1, sectors+1]
    second = corners[:-sectors, None] + [1, sectors+2, sectors+1]
    faces = np.vstack((first, second))
    return points, uv, faces, idx[faces], rgb


def write_mesh(path, points, triangles, uv=None, textures=None):
    with path.open('w', encoding='ascii') as out:
        out.write('# metres, tip at -X\n')
        np.savetxt(out, points, fmt='v %.8f %.8f %.8f')
        if uv is None:
            np.savetxt(out, triangles+1, fmt='f %d %d %d')
        else:
            np.savetxt(out, uv, fmt='vt %.6f %.6f')
            out.write('mtllib lemon.mtl\nusemtl peel\ns 1\n')
            pairs = np.stack([triangles, textures], axis=-1).reshape(-1, 6)
            np.savetxt(out, pairs+1, fmt='f %d/%d %d/%d %d/%d')


def build(directory, dimensions, mass):
    if not all(np.isfinite(v) and v > 0 for v in (*dimensions, mass)):
        raise ValueError('Expected positive finite dimensions (mm) and mass (g)')
    size = np.array(dimensions) * .001
    directory.mkdir(exist_ok=True, parents=True)
    points, uv, textures, triangles, rgb = surface(144, 192, size, True)
    write_mesh(directory/'lemon.obj', points, triangles, uv, textures)
    if not cv2.imwrite(str(directory/'peel.png'), rgb.transpose(1, 0, 2)[::-1, :, ::-1]):
        raise OSError('Could not write peel texture')
    (directory/'lemon.mtl').write_text(
        'newmtl peel\nKd 1 1 1\nKs 0.32 0.32 0.32\nNs 70\nmap_Kd peel.png\n')
    coarse = surface(22, 24, size, False)
    hull = ConvexHull(coarse)
    tri = hull.simplices.copy()
    a, b, c = coarse[tri].transpose(1, 0, 2)
    reverse = (np.cross(b-a, c-a)*hull.equations[:, :3]).sum(axis=1) < 0
    tri[reverse] = tri[reverse, ::-1]
    used, indices = np.unique(tri.ravel(), return_inverse=True)
    write_mesh(directory/'contact.obj', coarse[used], indices.reshape(-1, 3))
    (directory/'lemon.xml').write_text(f"""<mujoco model="Plastic lemon">
  <asset>
    <mesh name="peel" file="lemon.obj" smoothnormal="true" maxhullvert="64"/>
    <mesh name="lemon_hull" file="contact.obj"/>
    <texture name="peel_color" type="2d" file="peel.png"/>
    <material name="lemon_yellow" texture="peel_color" specular=".46" shininess=".64"/>
  </asset>
  <worldbody>
    <body name="lemon" pos="0 0 {size[2]/2+.001:.8f}">
      <freejoint name="lemon_free"/>
      <geom name="lemon_visual" type="mesh" mesh="peel" material="lemon_yellow"
            rgba=".5 .5 .5 1" mass="0" contype="0" conaffinity="0"/>
      <geom name="lemon_contact" type="mesh" mesh="lemon_hull" mass="{mass*.001:.8g}"
            rgba="0 0 0 0" group="3" contype="4" conaffinity="9"
            condim="6" friction=".65 .001 .00025" solref=".006 1"/>
    </body>
  </worldbody>
</mujoco>
""")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size-mm', type=float, nargs=3, default=(88, 61, 60))
    parser.add_argument('--mass-g', type=float, default=20)
    args = parser.parse_args()
    build(Path(__file__).resolve().parent, args.size_mm, args.mass_g)
