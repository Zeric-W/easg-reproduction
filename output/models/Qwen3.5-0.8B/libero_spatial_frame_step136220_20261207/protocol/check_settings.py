import hashlib,json,sys
from pathlib import Path
r=Path(sys.argv[1])
prior=r.parent/'libero_spatial_lora_step15600_20261204'
keys=('task','object','goal_asset','book_occlusion','book_side_grasp_hint','instruction','enable_thinking',
      'max_tokens','temperature','top_p','top_k','presence_penalty','wall_limit_s','physics_config','position_randomization',
      'chat_connection_mode','chat_recent_turns','image_encoding','image_source_labels','evaluation_version')
audit={}
for p in sorted((r/'easg').glob('*/run_config.json')):
    old=prior/'easg'/p.parent.name
    before=json.loads((old/p.name).read_text());after=json.loads(p.read_text())
    dif={k:[before.get(k),after.get(k)] for k in keys if before.get(k)!=after.get(k)}
    for name in ('system_prompt.txt','prompt_template.txt'):
        a=old/name;b=p.parent/name
        if a.exists()!=b.exists() or a.exists() and a.read_bytes()!=b.read_bytes():dif[name]='changed'
    audit[p.parent.name]=dif
assert len(audit)==8
(r/'verification/direct_settings_vs_previous.json').write_text(json.dumps(audit,indent=2)+'\n')
print('Direct setting differences',[(k,v) for k,v in audit.items() if v])
