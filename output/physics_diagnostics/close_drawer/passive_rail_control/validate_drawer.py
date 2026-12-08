import sys
from pathlib import Path
import json
sys.path.insert(0, str(Path.cwd()/'script'))
from run import build_parser, configure_args, simulation_session, capture
parser=build_parser()
args=parser.parse_args()
template=configure_args(parser,args)
with simulation_session(args,template,use_client=False,metadata={"mode":"local_physics_diagnostic"}) as (scene,_):
    capture(scene,args.output/'initial')
    scene.step_seconds(1.5)
    idle=scene.evaluate()
    assert not idle['success'] and not idle['robot_drawer_contact_seen'] and abs(idle['final_opening_m']-.12)<.002, idle
    z=scene.config.workmat_top_m+.064+.095
    targets=[(-.19,z+.085),(-.19,z),(-.14,z),(-.105,z),(-.070,z),(-.035,z),(-.011,z),(.001,z),(-.12,z),(-.13,z+.1)]
    for x,h in targets:
        try: scene.controller.move_pose([x,0,h],[0,1,0,0],duration=1.1)
        except RuntimeError as exc:
            print('POSE FEEDBACK',str(exc),flush=True)
        scene.step_seconds(.15)
        print('DIAGNOSTIC POSE',x,h,scene.opening(),scene.contacts(),flush=True)
    scene.step_seconds(1.5)
    capture(scene,args.output/'final')
    result=scene.finish()
    print('IDLE',json.dumps(idle),'POSITIVE CONTROL',json.dumps(result),flush=True)
    if not result['success']: raise RuntimeError('Physical push did not pass.')
