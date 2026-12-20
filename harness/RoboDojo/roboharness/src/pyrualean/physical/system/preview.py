"""RGB-only schematic candidate gripper overlays, not predicted observations."""
from itertools import product
import numpy as np
from PIL import Image, ImageDraw

from ...hosts import robodojo_kinematics as kin
from ...hosts import robodojo_sight as sight


def gripper_edges(pose, opening):
    """Approximate finger boxes in link6 coordinates, using existing X5 geometry."""
    opening = float(opening)
    if not np.isfinite(opening) or not 0 <= opening <= 1:
        raise ValueError('gripper opening must be finite in [0,1]')
    gap = sight.OWN_FINGER_INNER_M * opening
    edges = []
    for sign in (-1, 1):
        ys = sorted([sign*gap, sign*(gap+sight.OWN_FINGER_THICK_M)])
        points = np.array(list(product(sight.OWN_FINGER_X_M, ys, sight.OWN_FINGER_Z_M)))
        world = points @ pose[:3, :3].T + pose[:3, 3]
        for i in range(8):
            for bit in (1, 2, 4):
                if i < i ^ bit:
                    edges.append((world[i], world[i ^ bit]))
    # A schematic palm bridge. No claim of an exact collision mesh.
    bridge = np.array([[.10,-gap,0],[.10,gap,0]]) @ pose[:3,:3].T + pose[:3,3]
    edges.append(tuple(bridge))
    return edges


def render_preview(rgb, meta, arm, path, opening, plan_id):
    """Use the CURRENT camera pose even for wrists; never hallucinate a future view."""
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert('RGB')
    width, height = image.size
    shape = meta['shape']
    intrinsic = np.asarray(meta['intrinsic_matrix'], dtype=float).copy()
    intrinsic[0] *= width / shape[1]
    intrinsic[1] *= height / shape[0]
    view = sight.View(intrinsic, meta['extrinsic_matrix'], (height,width))
    overlay = Image.new('RGBA', image.size, (0,0,0,0))
    draw = ImageDraw.Draw(overlay)
    segments = 0
    def line(a,b,color,width=2):
        nonlocal segments
        r,c,d = view.project(np.asarray([a,b]))
        if not np.isfinite([r,c,d]).all() or np.any(d <= .005):
            return
        if max(c)<0 or min(c)>=image.width or max(r)<0 or min(r)>=image.height:
            return
        draw.line([(float(c[0]),float(r[0])),(float(c[1]),float(r[1]))],fill=color,width=width)
        segments += 1
    pose=kin.fk(arm,path[-1])
    for a,b in gripper_edges(pose,opening):
        line(a,b,(235,85,255,210),3)
    tcps=np.array([kin.tcp(kin.fk(arm,q)) for q in path])
    selected=np.unique(np.linspace(0,len(tcps)-1,min(64,len(tcps)),dtype=int))
    for a,b in zip(selected[:-1],selected[1:]):
        line(tcps[a],tcps[b],(40,215,255,160))
    tcp=kin.tcp(pose)
    r,c,d=view.project(tcp[None])
    visible=bool(d[0]>.005 and 0<=c[0]<width and 0<=r[0]<height)
    if visible:
        x,y=float(c[0]),float(r[0])
        draw.ellipse((x-4,y-4,x+4,y+4),outline=(255,255,90,255),width=2)
    composed=Image.alpha_composite(image.convert('RGBA'),overlay).convert('RGB')
    label=ImageDraw.Draw(composed)
    label.rectangle((0,0,width,59),fill=(20,20,25))
    label.text((5,4),'UNEXECUTED PLAN '+plan_id,fill='white')
    label.text((5,18),'Magenta: approximate target fingers | Cyan: TCP path',fill='white')
    label.text((5,32),'Current camera; no occlusion/contact or object-motion prediction',fill='white')
    label.text((5,46),'Target TCP: '+('in view' if visible else 'OUT OF VIEW'),fill='yellow')
    return np.asarray(composed), dict(target_tcp_visible=visible,drawn_segments=segments,
        target_tcp_rc=[float(r[0]),float(c[0])] if d[0]>.005 else None)
