from pathlib import Path
import hashlib,json,shutil,sys
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText
base,snapshot,dst=map(Path,sys.argv[1:])
model=AutoModelForImageTextToText.from_pretrained(base,dtype=torch.bfloat16,local_files_only=True)
loaded=PeftModel.from_pretrained(model,snapshot,is_trainable=False)
blocks=[(n,mod) for n,mod in loaded.named_modules() if hasattr(mod,'lora_B') and 'default' in mod.lora_B]
n,m=next((n,m) for n,m in blocks if 'visual' not in n)
before=m.base_layer.weight.detach().clone()
expected=(before+m.get_delta_weight('default').to(before.dtype))
merged=loaded.merge_and_unload(safe_merge=True)
assert torch.equal(m.base_layer.weight,expected) and not torch.equal(before,expected)
dst.mkdir()
merged.save_pretrained(dst,safe_serialization=True)
for f in base.iterdir():
 if f.is_file() and f.name not in {'config.json','.gitattributes','README.md','LICENSE'} and not any(k in f.name for k in ('safetensors','.bin','index.json')):shutil.copy2(f,dst/f.name)
record=dict(adapter=str(snapshot),adapter_sha256=hashlib.sha256((snapshot/'adapter_model.safetensors').read_bytes()).hexdigest(),
            merged_lora_modules=len(blocks),vision_modules=sum('visual' in k for k,_ in blocks),validated_tensor=n,
            changed_tensor_elements=int(torch.count_nonzero(expected!=before)),base=str(base))
(dst.parent/'merge_verified.json').write_text(json.dumps(record,indent=2)+'\n')
print(record)
