"""Open-field demo of the 2-D velocity interface. No checkpoint required."""
import argparse
from collections import deque
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import pybullet as p

from _project import ROOT
from affine_null_mappo.control import minimum_covers
from affine_null_mappo.env import make_env
from robot_rl.controllers.formation import AffineFormation
from robot_rl.tasks.formation_navigation.config import EnvironmentConfig


DURATION = 20
FPS = 20
STAGES = [(4, "直线前进"), (9, "转动队形"), (13, "横向收窄"), (18, "展开回正"), (20, "减速停车")]
LEAD, FOLLOW = "#E57619", "#087DA3"


def smooth(t, start, end):
    u = np.clip((t-start)/(end-start), 0., 1.)
    return u*u*(3-2*u)


def shape(t):
    angle = .75*(smooth(t, 4, 9)-smooth(t, 13, 18))
    width = 1-.32*(smooth(t, 9, 13)-smooth(t, 13, 17))
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s], [-s*width, c*width]])


def proposals(t, dt, env):
    # Per-leader desired planar velocities in the common task frame.
    k = env.n_leaders
    offset = env.formation.nominal[:k]
    v = offset @ ((shape(t+dt)-shape(t))/dt)
    v[:, 0] += .51*smooth(t, 0, 1.5)*(1-smooth(t, 18, 19.6))
    # A local steering request deliberately outside the affine subspace.
    v[1, 1] += .21*np.sin(2*np.pi*(t-1)/3) if 1 < t < 4 else 0.
    return (v/env.task.leader_speed).ravel()


def error(env, xy):
    k = env.n_leaders
    e = xy[k:] - env.formation.follower_map @ xy[:k]
    return float(np.linalg.norm(e, axis=1).max())


def rgb(color):
    return [int(color[i:i+2], 16) / 255 for i in (1, 3, 5)]


def decorate(env, gui):
    client = env.world.client_id
    p.changeVisualShape(0, -1, textureUniqueId=-1, rgbaColor=[.87, .91, .95, 1], physicsClientId=client)
    if gui:
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)
    for i, robot in enumerate(env.world.robots):
        leader = i < env.n_leaders
        color = rgb(LEAD if leader else FOLLOW)
        p.changeVisualShape(robot.body, -1, rgbaColor=[*color, 1], physicsClientId=client)
        if gui:
            label = ("L" if leader else "F") + str(env.robot_order[i]+1)
            p.addUserDebugText(label, [0, 0, .47], [.05, .1, .16], 1.4,
                               parentObjectUniqueId=robot.body, physicsClientId=client)
    if gui:
        for x in range(-22, 9):
            p.addUserDebugLine([x,-9,.003], [x,9,.003], [.65,.72,.78], physicsClientId=client)
        for y in range(-9, 10):
            p.addUserDebugLine([-22,y,.003], [8,y,.003], [.65,.72,.78], physicsClientId=client)


def camera(env):
    center = env.world.robot_states()[0].mean(axis=0)
    p.resetDebugVisualizerCamera(7.7, 0, -65, [*center, .1], physicsClientId=env.world.client_id)


@lru_cache(None)
def font(size, bold=False):
    from PIL import ImageFont
    face = "msyhbd.ttc" if bold else "msyh.ttc"
    return ImageFont.truetype(str(Path("C:/Windows/Fonts") / face), size)


class Recording:
    """Record real physics states with an annotated TinyRenderer view."""
    W, H = 906, 720

    def __init__(self, env, directory):
        import imageio_ffmpeg
        self.env = env
        self.history = deque(maxlen=FPS*2)
        self.directory = directory
        self.frames = 0
        self.proj = p.computeProjectionMatrixFOV(48, self.W/self.H, .1, 40)
        self.writer = imageio_ffmpeg.write_frames(
            str(directory/"cover_demo.mp4"), (1280,720), fps=FPS,
            codec="libx264", quality=8, macro_block_size=1,
            output_params=["-movflags", "+faststart"])
        self.writer.send(None)

    def close(self):
        self.writer.close()

    def capture(self):
        from PIL import Image, ImageDraw
        env = self.env
        xy = env.world.robot_states()[0]
        self.history.append(xy.copy())
        t = self.frames/FPS
        center = xy.mean(axis=0)
        view = p.computeViewMatrixFromYawPitchRoll([*center, .14], 7.85, 0, -66, 0, 2)
        matrix = np.reshape(self.proj, (4,4)).T @ np.reshape(view, (4,4)).T

        def screen(points, z=.01):
            points = np.asarray(points)
            a = np.c_[points, np.full(len(points), z), np.ones(len(points))] @ matrix.T
            pixel = (1+a[:,:2]/a[:,3:] * [1,-1])*[self.W/2, self.H/2]
            return [tuple(v) for v in pixel.round().astype(int).tolist()]

        _, _, rgba, _, seg = p.getCameraImage(self.W, self.H, view, self.proj,
            lightDirection=[-3,-5,10], shadow=1, renderer=p.ER_TINY_RENDERER,
            physicsClientId=env.world.client_id)
        scene = Image.fromarray(np.frombuffer(bytes(rgba), dtype=np.uint8).reshape(self.H,self.W,4)[:,:,:3])
        img = Image.new("RGB", (1280,self.H), "#122437")
        img.paste(scene)
        d = ImageDraw.Draw(img, "RGBA")
        cx, cy = np.floor(center).astype(int)
        for x in range(cx-8, cx+9):
            d.line(screen([[x,cy-7],[x,cy+7]]), (48,86,111,42), 1)
        for y in range(cy-7,cy+8):
            d.line(screen([[cx-9,y],[cx+9,y]]), (48,86,111,42), 1)
        for i in range(len(xy)):
            if len(self.history)>1:
                d.line(screen([a[i] for a in self.history]), (*[int(255*x) for x in rgb(LEAD if i<env.n_leaders else FOLLOW)],150), 4)
        nodes = screen(xy,.19)
        for a,b in env._active_edges:
            d.line([nodes[a], nodes[b]], (14,50,76,130), 2)
        # Occlude the ground overlays with the actual robot meshes.
        img.paste(scene, (0,0), Image.fromarray((np.asarray(seg,dtype=np.int32).reshape(self.H,self.W)>0).astype("uint8")*255))
        d.rectangle((self.W,0,1279,719), fill="#102237")
        for i,(x,y) in enumerate(screen(xy,.4)):
            color = LEAD if i<env.n_leaders else FOLLOW
            d.ellipse((x-16,y-39,x+16,y-7), fill=color, outline="white", width=2)
            d.text((x,y-24),str(env.robot_order[i]+1),font=font(18,True),anchor="mm",fill="white")
        def text(x,y,s,n,color="#F1F7FC",bold=False):
            d.text((x,y),s,font=font(n,bold),fill=color,anchor="lt")
        d.rounded_rectangle((23,22,276,64),radius=9,fill="#102237")
        text(37,33,"PYBULLET    /    空场机动",17,"white",True)
        x = 938
        text(x,37,"AFFINE   /   07",17,"#83DBD4",True)
        text(x,78,"最小点覆盖编队",35,bold=True)
        text(x,138,"二维速度提案  ·  零空间投影",19,"#BCCDDD")
        for i, (label, ids, color) in enumerate([
                ("领导者",env.robot_order[:env.n_leaders],LEAD),
                ("跟随者",env.robot_order[env.n_leaders:],FOLLOW)]):
            y=201+48*i
            d.ellipse((x,y+3,x+16,y+19),fill=color)
            text(x+29,y,label,20)
            text(x+145,y,"   ".join(str(a+1) for a in ids),20,bold=True)
        text(x,299,"覆盖边  12 / 12     跟随者间边  0",17,"#B4C8DA")
        d.line((x,351,1245,351),fill="#385169")
        stage = next(i for i,(end,_) in enumerate(STAGES) if t<end)
        text(x,384,f"0{stage+1}    {STAGES[stage][1]}",28,bold=True)
        text(x,437,f"{t:04.1f}  /  20.0 s",20,"#83DBD4",True)
        d.rounded_rectangle((x,480,x+304,486),3,fill="#365068")
        d.rectangle((x,480,x+round(304*t/DURATION),486),fill="#83DBD4")
        text(x,529,"当前最大跟随误差",18,"#B4C8DA")
        text(x,568,f"{error(env,xy)*100:.2f} cm",34,bold=True)
        text(x,659,"预设速度输入   /   分布式跟随",17,"#94AEC5")
        if self.frames == 7*FPS:
            img.save(self.directory/"preview.png")
        self.writer.send(img.tobytes())
        self.frames += 1

def run(args):
    covers = minimum_covers(AffineFormation())
    ids = covers[args.cover-1]
    config = EnvironmentConfig(stage=1, walls=False, followers=True, max_steps=500,
                               follower_control="distributed", neighbor_velocity="command")
    env = make_env(config, leader_indices=ids, render_mode=None if args.headless else "human")
    recorder = None
    try:
        env.reset(seed=7)
        decorate(env, not args.headless)
        leaders = [i+1 for i in ids]
        followers = [i+1 for i in env.robot_order[env.n_leaders:]]
        print("Leaders", leaders, "Followers", followers, flush=True)
        assert all(min(a,b)<env.n_leaders for a,b in env._active_edges)
        assert not env.world.obstacle_ids and not env.world.wall_ids
        dt = env.task.physics_time_step * env.task.physics_substeps
        if args.record:
            args.record.mkdir(parents=True, exist_ok=True)
            recorder = Recording(env, args.record)
            # Record at a subset of control ticks without altering physics timing.
            tick_stride = round(1/(FPS*env.task.physics_time_step))
            assert tick_stride % env._control_stride == 0 and env.task.physics_substeps % tick_stride == 0
            advance = env.world.advance
            def observed_advance(substeps, stride, update):
                def observe(substep):
                    if substep % tick_stride == 0:
                        recorder.capture()
                    update(substep)
                return advance(substeps, stride, observe)
            env.world.advance = observed_advance
        if not args.headless:
            camera(env)
        initial = env.world.robot_states()[0].mean(axis=0)
        clock = time.perf_counter()
        peak, clearance = 0., np.inf
        for j in range(round(DURATION/dt)):
            if not p.isConnected(env.world.client_id):
                return
            _, _, done, timeout, info = env.step(proposals(j*dt, dt, env))
            if done or timeout:
                raise RuntimeError(info["reason"])
            xy = env.world.robot_states()[0]
            a,b = env._pair_indices
            clearance = min(clearance, float(np.linalg.norm(xy[a]-xy[b],axis=1).min()))
            peak = max(peak, error(env,xy))
            if not args.headless:
                camera(env)
                time.sleep(max(0., clock+(j+1)*dt-time.perf_counter()))
        summary = dict(leaders=leaders, followers=followers, duration_s=DURATION,
                       controller="scripted_2d_nullspace", peak_follow_error_m=peak,
                       min_center_distance_m=clearance, peak_affine_residual_mps=env.peak_residual,
                       centroid_displacement_m=float(np.linalg.norm(xy.mean(axis=0)-initial)),
                       follower_saturations=env.clips)
        if recorder:
            assert recorder.frames == DURATION*FPS
            (args.record/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        print(json.dumps(summary), flush=True)
    finally:
        if recorder:
            recorder.close()
        if p.isConnected(env.world.client_id):
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cover", type=int, choices=(1,2), default=1, help="Index of a minimum cover.")
    parser.add_argument("--headless", action="store_true", help="Run without the GUI.")
    parser.add_argument("--record", type=Path, help="Write annotated MP4 and metrics here in DIRECT mode.")
    args = parser.parse_args()
    if args.record:
        args.headless = True
    run(args)

