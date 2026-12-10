"""Plot recorded physical states in their native coordinates."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from analyze import out, native, repo, read

plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,"legend.frameon":False})
fig, axes=plt.subplots(1,3,figsize=(14,4.1),layout="constrained")
colors=["#145884","#D7852B","#537B60","#75758A"]
series=[(native/"close_drawer","Archived drawer policy"),(out/"drawer_open_grip","Drawer replay, jaws open"),
        (out/"banana_replay","Banana actions in drawer scene"),(out/"idle","Arm held still")]
for (folder,label),color,style in zip(series,colors,["-","--","-","-."]):
    data=read(folder/"telemetry.json")
    t=np.array([d["time"]-data[0]["time"] for d in data])
    axes[0].plot(t, [100*d["drawer_opening_m"] for d in data], color=color,ls=style,lw=1.8,label=label)
axes[0].axhspan(-.5,.5,color="#bbc5d3",alpha=.35)
axes[0].set(title="Drawer motion in physics controls",xlabel="Elapsed simulation time (s)",ylabel="Rail opening (cm)")
axes[0].legend(fontsize=8,loc="best")
positive=repo/"output/physics_diagnostics/pick_place_banana/regrasp_physics_placement"
handoff=out/"grasp_handoff"
state=read(handoff/"handoff_state.json")
t0=state["elapsed"]
for folder,label,color in [(positive,"Scripted continuation",colors[2]),(handoff,"TCP policy continuation",colors[0])]:
    data=read(folder/"telemetry.json")
    # Prefix equality is verified separately. The two continuations start after action 24.
    t=np.array([r["time"] for r in data]); p=np.array([r["block"] for r in data])
    assert np.max(np.abs(p[np.isclose(t,t0)][0]-state["result"]["final_block_position"]))<.002
    ix=t>=t0
    axes[1].plot(t[ix]-t0,100*(p[ix,2]-p[0,2]),color=color,label=label,lw=2)
    axes[2].plot(100*p[ix,0],100*p[ix,1],color=color,label=label,lw=2)
    axes[2].scatter(100*p[-1,0],100*p[-1,1],s=38,color=color,zorder=5)
axes[1].axhline(0,color="#a0a0a0",lw=.8)
axes[1].set(title="Banana height after handoff",xlabel="Simulation time since handoff (s)",ylabel="Lift above initial height (cm)")
axes[1].legend(fontsize=8)
axes[2].scatter(*np.array(state["result"]["goal_xy"])*100,marker="+",s=185,color="#151515",lw=1.7,label="Plate centre",zorder=6)
axes[2].scatter(*np.array(state["result"]["final_block_position"][:2])*100,marker="o",s=60,facecolors="none",edgecolors="#151515",lw=1.4,label="Handoff",zorder=6)
axes[2].set(title="Banana position after handoff",xlabel="World X (cm)",ylabel="World Y (cm)",aspect="equal")
axes[2].legend(fontsize=8,loc="upper left")
for ax in axes:
    ax.grid(alpha=.16)
    ax.xaxis.set_major_locator(MaxNLocator(6))
fig.savefig(out/"physical_traces.png",dpi=180)
