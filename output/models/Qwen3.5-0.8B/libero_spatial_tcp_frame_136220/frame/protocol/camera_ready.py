import time
import numpy as np

def wait_for_rgbd(scene,deadline):
    start=time.monotonic()
    while True:
        ext=scene.camera.get_rgba()
        wrist=scene.wrist.get_rgba()
        depth=scene.wrist.get_depth()
        if (getattr(ext,"ndim",0)==3 and getattr(wrist,"ndim",0)==3
                and ext.shape[2]>=3 and wrist.shape[2]>=3 and depth is not None
                and np.any(np.isfinite(depth)&(depth>0))):
            print("Both RGB cameras and wrist depth ready after",round(time.monotonic()-start,3),"s",flush=True)
            return
        if time.monotonic()>=deadline:
            raise RuntimeError("No valid initial sensor frame before wall deadline")
        scene.world.render()
        time.sleep(.015)
