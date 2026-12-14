"""Initialize the 40 mm black cube from aligned RGB-D in the calibrated reset area."""
import cv2
import numpy as np


def depth_support(transform, depth, K):
    center = transform[:3, 3]
    pix = K @ center
    u, v = np.rint(pix[:2]/pix[2]).astype(int)
    if not (4 <= u < depth.shape[1]-4 and 4 <= v < depth.shape[0]-4):
        raise ValueError("方块中心已离开画面")
    patch = depth[v-4:v+5, u-4:u+5]
    if np.count_nonzero((patch > center[2]-.043) & (patch < center[2]-.005)) < 25:
        raise ValueError("目标处的深度与方块不符")


class BlackCubeSearch:
    def __init__(self, area, K):
        self.area, self.K = area, K
        self.last_pixel = None
        self.matches = 0

    def candidate(self, image, depth):
        area, K = self.area, self.K
        # Include the whole silhouette when its center is on the workspace edge.
        center_z = np.linalg.solve(area.base_from_camera, np.r_[area.center, 1.])[2]
        center_side = .040 * K[0, 0] / center_z
        # Across the 30 cm square a cube's apparent size changes substantially.
        # Project its centre plane at each contour rather than using a single depth.
        wide = max(area.half_span) > .10
        margin = 1.5*center_side if wide else center_side
        corners = area.pixels[:4]
        x, y = np.maximum(0, np.floor(corners.min(axis=0)-margin)).astype(int)
        xmax, ymax = np.minimum(image.shape[1::-1], np.ceil(corners.max(axis=0)+margin)).astype(int)
        if xmax <= x or ymax <= y:
            return None
        dark = cv2.inRange(image[y:ymax, x:xmax], (0, 0, 0), (85, 85, 85))
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = None
        for contour in contours:
            bx, by, w, h = cv2.boundingRect(contour)
            side = center_side
            if wide:
                ray = np.linalg.solve(K, [x+bx+w/2, y+by+h/2, 1.])
                transform = area.base_from_camera
                dz = transform[2, :3] @ ray
                if dz >= -1e-6:
                    continue
                side = .040*K[0, 0]*dz / (area.center[2]-transform[2, 3])
            if not (.75*side <= min(w, h) and max(w, h) <= 1.85*side):
                continue
            if bx == 0 or by == 0 or bx+w == dark.shape[1] or by+h == dark.shape[0]:
                continue
            # A rotated square seen from above can fill just half of its
            # axis-aligned bounds. Require a solid convex silhouette instead.
            size = cv2.contourArea(contour)
            if wide and (size < .48*w*h or size < .90*cv2.contourArea(cv2.convexHull(contour))):
                continue
            if not wide and size < .62*w*h:
                continue
            region = np.zeros((h, w), np.uint8)
            cv2.drawContours(region, [contour-(bx, by)], -1, 1, cv2.FILLED)
            v, u = np.nonzero(region)
            v, u = v+y+by, u+x+bx
            z = depth[v, u]
            valid = np.isfinite(z) & (z > 0)
            if valid.sum() < .45*len(z):
                continue
            v, u, z = v[valid], u[valid], z[valid]
            camera = np.stack(((u-K[0,2])*z/K[0,0], (v-K[1,2])*z/K[1,1], z))
            base = area.base_from_camera[:3,:3] @ camera + area.base_from_camera[:3,3:4]
            # Most returns should lie on cube faces, with a visible top 20 mm above center.
            height = base[2]-area.center[2]
            if (np.mean((height > -.023) & (height < .032)) < .75
                    or not .010 <= np.percentile(height, 75) <= .032):
                continue
            if np.any(abs(np.median(base[:2], axis=1)-area.center[:2]) > area.half_span+.008):
                continue
            if mask is not None:
                return None
            mask = np.zeros(depth.shape, np.uint8)
            mask[y+by:y+by+h, x+bx:x+bx+w] = region
        return mask.astype(bool) if mask is not None else None

    def find(self, image, depth):
        mask = self.candidate(image, depth)
        pixel = np.mean(np.nonzero(mask), axis=1) if mask is not None else None
        if pixel is None or self.last_pixel is None or np.linalg.norm(pixel-self.last_pixel) > 5:
            self.matches = 0
        self.last_pixel = pixel
        if pixel is not None:
            self.matches += 1
        if self.matches < 3:
            return None
        self.matches = 0
        return mask

    def verify(self, transform, mask, depth):
        depth_support(transform, depth, self.K)
        base = self.area.base_from_camera @ transform[:, 3]
        pix = self.K @ transform[:3, 3]
        u, v = np.rint(pix[:2]/pix[2]).astype(int)
        if (not mask[v, u] or np.any(abs(base[:2]-self.area.center[:2]) > self.area.half_span)
                or abs(base[2]-self.area.center[2]) > .018):
            raise ValueError("配准中心与黄框内的黑块不匹配")
