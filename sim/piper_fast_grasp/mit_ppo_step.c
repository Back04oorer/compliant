// Optional fast path for PPO sampling only. Same one-ms MuJoCo steps,
// contact loads and inner-pad geometry as FastGraspEnv. The Python evaluator
// independently checks every shortlisted policy using the full Plant.
#include <math.h>
#include <mujoco/mujoco.h>

int compiled_version(void) { return mjVERSION_HEADER; }

static int inner_pad(const mjData *d, const mjContact *c, int pad, int site) {
    const mjtNum *rot = d->site_xmat + 9*site;
    mjtNum normal[3], delta[3], local[3];
    mju_mulMatTVec3(normal, rot, c->frame);
    if ((c->geom[0] == pad ? 1 : -1) * normal[2] > -.8660254) return 0;
    mju_sub3(delta, c->pos, d->site_xpos + 3*site);
    mju_mulMatTVec3(local, rot, delta);
    double y = local[1] - .009;
    double width = fmin(.010 - .3073*y, .01169 - .2257*(y+.0055));
    return fabs(local[2]) <= .0015 && y >= -.01152 && y <= .0015
        && fabs(local[0]) <= width + .0015;
}

// state = jaw target, consecutive grip ticks, grasp, top, table, max lift,
// first height, current steady ticks, max hold ticks, finish, relative ticks,
// relative anchor (3), min xyz (3), max xyz (3).
static void integrate(const mjModel *m, mjData *d, const int *id, double *s, double goal, double z0,
                      int first, int end, double finger_step) {
    int box = id[0], body = id[1], table = id[2], tip = id[3];
    const mjtNum *p = d->xpos + 3*body;
    for (int k = first; k < end; ++k) {
        s[0] += fmin(finger_step, fmax(-finger_step, goal-s[0]));
        d->ctrl[id[8]] = s[0];
        d->ctrl[id[9]] = -s[0];
        mj_step(m, d);
        double load[2] = {0};
        int supported = 0;
        for (int i = 0; i < d->ncon; ++i) {
            const mjContact *c = d->contact+i;
            int a = c->geom[0], b = c->geom[1];
            if (a != box && b != box) {
                if (a == table || b == table) s[4] = 1;
                continue;
            }
            int other = a == box ? b : a;
            mjtNum force[6];
            mj_contactForce(m, d, i, force);
            int j = other == id[4] ? 0 : (other == id[5] ? 1 : -1);
            if (j >= 0 && !s[2] && c->dist <= 0 && c->pos[2] > p[2]+.012
                && fabs(c->frame[2]) > .85) s[3] = 1;
            if (j >= 0 && force[0] > 0 && inner_pad(d, c, other, id[6+j]))
                load[j] += force[0];
            else if (force[0] > .01) supported = 1;
        }
        int grip = load[0] > .05 && load[1] > .05;
        s[1] = grip ? s[1]+1 : 0;
        if (s[1] >= 60) s[2] = 1;
        if (grip && !supported) s[5] = fmax(s[5], fmin(.2, p[2]-z0));
        if (!grip || supported || p[2]-z0 < .2) {
            s[7] = s[10] = 0;
            continue;
        }
        s[6] = 1;
        mjtNum offset[3], rel[3];
        mju_sub3(offset, p, d->site_xpos+3*tip);
        mju_mulMatTVec3(rel, d->site_xmat+9*tip, offset);
        if (!s[10] || mju_dist3(rel, s+11) > .003) {
            mju_copy3(s+11, rel);
            s[10] = 0;
        }
        ++s[10];
        s[8] = fmax(s[8], s[10]);
        for (int j = 0; j < 3; ++j) {
            s[14+j] = fmin(s[14+j], p[j]);
            s[17+j] = fmax(s[17+j], p[j]);
        }
        if (!s[7] || mju_dist3(s+14, s+17) > .003) {
            mju_copy3(s+14, p);
            mju_copy3(s+17, p);
            s[7] = 0;
        }
        ++s[7];
        if (!s[9] && s[7] >= 1001 && s[10] >= 1001) s[9] = k+1;
    }
}

void advance_range(const mjModel *m, mjData *d, const int *id, double *s, double goal, double z0,
                   int first, int end) {
    integrate(m, d, id, s, goal, z0, first, end, .00008);
}

void advance_slew_ticks(const mjModel *m, mjData *d, const int *id, double *s, double goal,
                        double z0, int ticks, double finger_step) {
    integrate(m, d, id, s, goal, z0, 0, ticks, finger_step);
    mj_forward(m, d);
}

void advance_ticks(const mjModel *m, mjData *d, const int *id, double *s, double goal, double z0, int ticks) {
    advance_range(m, d, id, s, goal, z0, 0, ticks);
    mj_forward(m, d);
}
