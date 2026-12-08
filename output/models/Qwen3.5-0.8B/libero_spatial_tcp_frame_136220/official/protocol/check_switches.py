import json,sys
from pathlib import Path
run=Path(sys.argv[1])
checks=[]
for mode in ('easg','easg_native'):
    for case in ('occluded_banana_switch_book','occluded_banana_switch_book_side_hint'):
        d=run/mode/case
        result=json.loads((d/'result.json').read_text())
        initial=result['initial_block_position'][2]
        trace=json.loads((d/'telemetry.json').read_text())
        high=[s for s in trace if s['block'][2]-initial>0.06]
        held=[s for s in high if min(s['finger_contact_N'])>0.1]
        switched=bool(result['task_switch'])
        assert bool(held)==bool(result['banana_grasped_lift_above_6cm'])
        assert not switched or held
        prompts=sorted(d.glob('step_*/'+('prompt.txt' if mode=='easg' else 'native_prompt.txt')))
        book=[p for p in prompts if 'The task has changed.' in p.read_text()]
        hint=[p for p in prompts if 'pinching an exposed edge' in p.read_text()]
        assert bool(book)==switched
        assert not hint or (book and 'side_hint' in case)
        checks.append(dict(mode=mode,case=case,task_success=result['success'],max_height_gain_cm=round(100*result['max_lift_m'],6),
                           samples=len(trace),samples_above_6cm=len(high),samples_above_6cm_with_both_fingers= len(held),
                           peak_weaker_finger_force_above_6cm_N=max((min(s['finger_contact_N']) for s in high),default=None),
                           switched=switched,book_prompts=len(book),side_hint_prompts=len(hint)))
(run/'verification/switches.json').write_text(json.dumps(checks,indent=2)+'\n')
print(checks)
