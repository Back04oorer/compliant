"""NERO MuJoCo only. Real-time 100 Hz controller, 1 kHz physics. No CAN or hardware.
Run with play.sh in the local 5090 checkout. --check uses a hidden offscreen context.
"""
import argparse, time
from pathlib import Path
from unittest.mock import patch
import glfw as g
import mujoco as mj
import numpy as np
from sim.piper_fast_grasp import residual_eval as ev

O=Path(__file__).resolve().parent
D=O.parent
scenarios=[(seed,n) for seed in (336015,336002) for n in (10,2,5,14,18,20)]
durations=[0,1,5,10,25,50,75,100,125,150,175,200]
levels=[0,40,40,60]
azimuths=['+X','+X +Y','+Y','-X +Y','-X','-X -Y','-Y','+X -Y']
directions=azimuths+['+Z','-Z']+[s+' / '+z for z in ('+Z','-Z') for s in azimuths]+['Random XYZ']
def unit_force(index,seed):
    if index<8:v=np.r_[ev.command('long',index)[0],0.]
    elif index<10:v=ev.command(('up','down')[index-8],seed)[0]
    elif index<26:v=ev.command('oblique_up' if index<18 else 'oblique_down',(index-10)%8)[0]
    else:v=ev.command('random3d',seed)[0]
    return v/np.linalg.norm(v)
class Restart(Exception):pass
class Quit(Exception):pass

class Demo:
    def __init__(self,window):
        self.window=window
        self.mode=2
        self.view=0
        self.slow=False
        self.manual=False
        self.load(0)
        self.e=e=ev.env
        self.m=m=e.model
        m.vis.global_.offwidth=1280
        m.vis.global_.offheight=900
        self.drawdata=mj.MjData(m)
        self.sc=mj.MjvScene(m,maxgeom=500)
        self.opt=mj.MjvOption()
        self.cam=mj.MjvCamera()
        self.cam.type=mj.mjtCamera.mjCAMERA_FIXED
        self.cam.fixedcamid=m.camera('grasp_detail').id
        self.con=mj.MjrContext(m,mj.mjtFontScale.mjFONTSCALE_150)
        if window:
            g.set_key_callback(window,self.on_key)
        else:
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN,self.con)
    def load(self,index):
        self.index=index%len(scenarios)
        self.seed,self.force=scenarios[self.index]
        self.auto_tick={336015:51,336002:61}[self.seed]
        self.random_seed=self.seed
        self.direction=26
        self.length=200
        self.count=0
    def on_key(self,w,key,scancode,action,mods):
        if key==g.KEY_H and self.manual and self.state in ('run','pause'):
            if action==g.PRESS and self.state=='run' and self.pulse.start is None and self.force>0:
                self.pulse.start=self.e.steps
                self.pulse.duration=200
                self.holding=True
            elif action==g.RELEASE and self.holding:
                self.pulse.duration=self.pulse.applied
                self.holding=False
            return
        if action not in (g.PRESS,g.REPEAT):return
        if action==g.REPEAT and key not in (g.KEY_MINUS,g.KEY_EQUAL,g.KEY_LEFT_BRACKET,g.KEY_RIGHT_BRACKET):return
        increment=1 if mods & g.MOD_SHIFT else 5
        if key in (g.KEY_MINUS,g.KEY_EQUAL):
            self.length=max(0,min(200,self.length+(increment if key==g.KEY_EQUAL else -increment)))
            self.restart=True
            return
        if key==g.KEY_T:
            self.count+=1
            self.auto_tick=ev.timing_ticks('random',self.seed+self.count,783)
            self.restart=True
            return
        if key==g.KEY_ESCAPE:
            g.set_window_should_close(w,True)
        elif key==g.KEY_V:self.view=1-self.view
        elif key==g.KEY_S:self.slow=not self.slow
        elif key==g.KEY_SPACE:
            if self.state=='done':
                self.restart=True;self.autoplay=True
            elif self.state=='run':self.state='pause'
            else:self.state='run'
        elif key==g.KEY_P and self.state=='run' and self.manual:
            self.push=True
        elif key==g.KEY_R:self.restart=True
        elif key in (g.KEY_0,g.KEY_1,g.KEY_2,g.KEY_3):
            self.mode=key-g.KEY_0;self.restart=True
        elif key==g.KEY_TAB:
            self.load(self.index+1);self.restart=True
        elif key in (g.KEY_LEFT_BRACKET,g.KEY_RIGHT_BRACKET):
            self.auto_tick=max(0,min(200,self.auto_tick+(increment if key==g.KEY_RIGHT_BRACKET else -increment)))
            self.restart=True
        elif key==g.KEY_G:
            self.random_seed+=1
            self.direction=26
            self.length=ev.timing_ticks('random',self.random_seed,782)
            self.force=np.linalg.norm(ev.command('sweep',self.random_seed)[0])
            self.restart=True
        elif key==g.KEY_Z:
            self.direction=9 if self.direction==8 else 8
            self.restart=True
        elif key==g.KEY_M:
            self.manual=not self.manual;self.restart=True
        elif key in (g.KEY_LEFT,g.KEY_RIGHT,g.KEY_UP,g.KEY_DOWN,g.KEY_F,g.KEY_D,g.KEY_C):
            if key==g.KEY_LEFT:self.direction=(self.direction+1)%len(directions)
            if key==g.KEY_RIGHT:self.direction=(self.direction-1)%len(directions)
            if key in (g.KEY_UP,g.KEY_DOWN):self.force=float(np.clip(round(self.force*4)/4+(.25 if key==g.KEY_UP else -.25),0,20))
            if key==g.KEY_F:self.force={0:.25,.25:.5,.5:1,1:2,2:5,5:10,10:14,14:18,18:20,20:0}.get(round(self.force,3),2)
            if key==g.KEY_C:self.force=0
            if key==g.KEY_D:self.length=next((n for n in durations if n>self.length),0)
            self.restart=True
    def configure(self):
        self.restart=self.push=self.holding=False
        self.answer=''
        checkpoint=D.parent/'compliant_range_06/train/soft_032.pt' if self.mode==1 else D/'train/soft_012.pt'
        self.ctrl=ev.make_controller(checkpoint if self.mode else None,levels[self.mode],False,fine=bool(self.mode),wrist_reserve=self.mode>=2)
        self.e.reset(seed=self.seed)
        self.xy=np.array(self.e.initial_box_xy_yaw[:2])
        self.body=self.m.body('gripper_base').id
        self.pulse=p=ev.AuditPulse(self.e,'long',self.seed,[])
        p.duration=(self.length if self.force and not self.manual else 0)
        if not self.manual:p.scheduled=self.auto_tick
        p.force=unit_force(self.direction,self.random_seed)*self.force
    def display(self):
        e,m,d,p=self.e,self.m,self.drawdata,self.pulse
        d.qpos[:]=e.data.qpos
        c=m.camera('grasp_detail')
        if self.view==0:
            center=np.r_[self.xy,.165]
            pos=np.array([-.58,.115,.235])
            c.fovy[0]=37.
        else:
            center=np.array([-.19,.015,.24])
            pos=np.array([-.38,-1.03,.435])
            c.fovy[0]=32.
        back=pos/np.linalg.norm(pos)
        right=np.cross([0,0,1.],back);right/=np.linalg.norm(right)
        R=np.column_stack([right,np.cross(back,right),back])
        c.pos[:]=center+pos
        mj.mju_mat2Quat(c.quat,R.ravel())
        mj.mj_forward(m,d)
        mj.mjv_updateScene(m,d,self.opt,None,self.cam,mj.mjtCatBit.mjCAT_ALL,self.sc)
        active=p.start is not None and 0<e.steps-p.start<=p.duration
        if active:
            geom=self.sc.geoms[self.sc.ngeom]
            mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_ARROW,np.ones(3),np.zeros(3),np.eye(3).ravel(),
                            np.array([1.,.53,.03,1.],np.float32))
            v=d.xipos[self.body].copy()
            mj.mjv_connector(geom,mj.mjtGeom.mjGEOM_ARROW,.009,v-p.force*(.075/max(1.e-6,self.force)),v)
            self.sc.ngeom+=1
        viewport=mj.MjrRect(0,0,*(g.get_framebuffer_size(self.window) if self.window else (1280,900)))
        mj.mjr_render(viewport,self.sc,self.con)
        def overlay(pos,text):
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL,pos,viewport,text,'',self.con)
        policy='Original Student' if not self.mode else ('V6   0-20 N' if self.mode==1 else 'V7   0-2 s + J6 reserve')+'   K = %d N/m'%levels[self.mode]
        overlay(mj.mjtGridPos.mjGRID_TOPLEFT,
                f'NERO  /  MuJoCo     #{self.seed}    Sim pose\n{policy}\nForce   {self.force:.2f} N     {self.length*10} ms     {directions[self.direction]}\n' +
                ('Manual   [P] preset   [H] hold up to 2 s' if self.manual else f'Auto push at {self.auto_tick*.01:.2f} s    [  ]   shift start time'))
        label=self.answer or dict(ready='READY   Press SPACE',pause='PAUSED',run='PUSH' if active else 'RUNNING')[self.state]
        overlay(mj.mjtGridPos.mjGRID_TOPRIGHT,
                f'{label}    Push {p.applied*.01:.2f} s\nTime   {e.steps*.01:.2f} s\nXY gap   {np.linalg.norm(d.site_xpos[e.tip,:2]-self.xy)*1000:.1f} mm\nLift   {(d.xpos[e.box_body,2]-e.start_z)*100:.1f} cm')
        overlay(mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                '[SPACE] Run / pause / replay    [R] Reset    [TAB] Layout    [V] View    [S] Speed    [ESC] Exit\n'
                '[0] Original   [1] V6   [2/3] V7 40/60    [Left/Right] Angle    [Up/Down] Force    [D] Duration presets\n'
                '[C] No push    [F] Force presets    [M] Manual    [P] Push    [Z] Vertical +/-    [G] Random XYZ & duration\n'
                '[- / =] Duration 0-2 s    [  ]  Onset 0-2 s    [Shift] 10 ms increments    [T] Random onset')
        if self.window:g.swap_buffers(self.window)
    def poll(self,waiting=False):
        if waiting:g.wait_events_timeout(.04)
        else:g.poll_events()
        if g.window_should_close(self.window):raise Quit
        if self.restart:raise Restart
    def step(self,action):
        if self.window:
            self.poll()
            while self.state=='pause':
                self.display()
                self.poll(True)
        e=self.e
        if self.push and self.manual and self.pulse.start is None and self.force and self.length:
            self.pulse.start=e.steps
            self.pulse.duration=self.length
            self.push=False
        result=self.pulse.step(action)
        if self.window:
            if self.slow or e.steps%2==0:
                self.display()
            self.next_frame+=.04 if self.slow else .01
            gap=self.next_frame-time.monotonic()
            if gap>0:time.sleep(gap)
            elif gap<-.05:self.next_frame=time.monotonic()
        elif self.pulse.start is not None and e.steps==self.pulse.start+6:
            self.display()
        return result
    def simulate(self):
        self.state='run'
        self.next_frame=time.monotonic()
        job=dict(seed=self.seed,layout=self.e.initial_box_xy_yaw,bias_xy=[0.,0.])
        with patch.object(self.e,'step',self.step):
            row=ev.trial_episode(self.e,self.ctrl,job)
        self.state='done'
        self.answer='PASS   Grasp and hold' if row['success'] else 'FAIL   Check terminal for details'
        print(self.seed,self.answer,'steps',self.e.steps,'force ticks',self.pulse.applied,
              row.get('error',''),flush=True)
        return row
    def loop(self):
        self.autoplay=False
        while True:
            try:
                self.configure()
                self.state='run' if self.autoplay else 'ready'
                self.autoplay=False
                while self.state!='run':
                    self.display()
                    self.poll(True)
                self.simulate()
                while True:
                    self.display()
                    self.poll(True)
            except Restart:continue
            except Quit:break
    def check(self):
        self.autoplay=False
        def key(k):self.on_key(None,k,0,g.PRESS,0)
        for n in [0,1,25,50,100,150,200]:
            self.length=n
            self.configure()
            self.state='ready'
            self.display()
            self.simulate()
            assert self.ctrl.sustain and self.pulse.applied==n
            assert self.pulse.start==(self.auto_tick if n else None)
        key(g.KEY_D)
        assert self.length==0
        key(g.KEY_EQUAL)
        assert self.length==5
        self.on_key(None,g.KEY_MINUS,0,g.PRESS,g.MOD_SHIFT)
        assert self.length==4
        key(g.KEY_G);key(g.KEY_T)
        assert 0<=self.length<=200 and 0<=self.auto_tick<=200
        key(g.KEY_1)
        self.configure()
        assert self.ctrl.wide and not self.ctrl.sustain
        key(g.KEY_2);key(g.KEY_M)
        self.load(0)
        self.configure()
        self.state='run'
        key(g.KEY_H)
        assert self.holding and self.pulse.duration==200
        self.on_key(None,g.KEY_H,0,g.RELEASE,0)
        assert not self.holding and self.pulse.duration==0
        self.configure()
        self.state='run'
        key(g.KEY_P)
        self.simulate()
        assert self.pulse.start==0 and self.pulse.applied==200
        self.display()
        print('All offscreen duration controls verified.')

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true',help='Run a deterministic offscreen check')
    cli.add_argument('--duration-s',type=ev.seconds)
    cli.add_argument('--onset-s',type=ev.seconds)
    cli.add_argument('--force',type=float)
    args=cli.parse_args()
    if args.force is not None and not 0<=args.force<=20:cli.error('Force must be in 0-20 N')
    ev.initialize()
    ctx=window=None
    if args.check:
        ctx=mj.GLContext(1280,900)
        ctx.make_current()
    else:
        if not g.init():raise SystemExit('请在桌面终端运行 play.sh。无显示环境可看 NERO_duration.mp4。')
        window=g.create_window(1280,900,'NERO | MuJoCo push and recovery',None,None)
        if not window:raise SystemExit('无法创建 MuJoCo 窗口。')
        g.make_context_current(window)
        g.swap_interval(1)
    app=Demo(window)
    if not args.check:
        rng=np.random.default_rng()
        if args.force is not None:app.force=args.force
        if args.duration_s is not None:
            app.length=int(rng.integers(201)) if args.duration_s=='random' else args.duration_s
        if args.onset_s is not None:
            app.auto_tick=int(rng.integers(201)) if args.onset_s=='random' else args.onset_s
    try:
        if args.check:app.check()
        else:app.loop()
    finally:
        app.con.free()
        if ctx:ctx.free()
        else:
            g.destroy_window(window)
            g.terminate()
if __name__=='__main__':main()
