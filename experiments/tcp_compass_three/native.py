"""Run the LIBERO checkpoint through its trained observation/action interface in Isaac."""
import json
import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from libero_policy import Policy
sys.path.insert(0,str(Path(__file__).resolve().parent/'suite'))
from evaluate import format_prompt_vector
from tcp_action import TCP_IN_HAND

def install(scene,client,args):
    root=Path(__file__).resolve().parent.parent
    from motion import PAPER_AXES_IN_HAND
    assert np.array_equal(TCP_IN_HAND, PAPER_AXES_IN_HAND)
    template=(Path(__file__).resolve().parent/'suite/prompt.txt').read_text()
    mode = os.environ.get("EASG_WRIST_VIEW", "raw")
    compass = mode in ("tcp-compass-three", "tcp-compass-two")
    if compass:
        from wrist_view import compass_order, draw_axes, isaac_projection, view_prompt
        order = compass_order(mode)
        template = view_prompt(template, mode)
    engine = Path(args.local_socket)
    policy=Policy(engine,list(json.loads((root/'protocol/alphabet.json').read_text()).values()))
    (args.output/'native_prompt_template.txt').write_text(template)
    cfg_path=args.output/'run_config.json'
    cfg=json.loads(cfg_path.read_text())
    cfg.update(native_pose_frame='Isaac world; grip centre position and hand orientation',
               policy_input_views=list(order) if compass else ['external','raw wrist'],policy_size=[128,128], image_encoding='png', image_source_labels=False,
               image_resize=True, wrist_view=os.environ.get('EASG_WRIST_VIEW', 'raw'),
               native_action_frame='paper_tcp_v1',temperature=0,top_p=1,top_k=None,presence_penalty=0,
               chat_connection_mode='separate',chat_recent_turns=0,max_tokens=128,
               constrained_decoding='TCP four-field signed decimals',native_action_on_task_state_one=True)
    cfg_path.write_text(json.dumps(cfg,indent=2))
    def chat(prompt,images,context_path,step_index):
        p=Path(context_path).parent
        info=json.loads((p/'observation.json').read_text())
        T=np.asarray(info['tcp_world']);g=np.clip(info['gripper_width_m']/scene.config.gripper_max_width_m,0,1)
        # The training proprioception reports orientation of the hand and position of its grip site.
        from motion import PAPER_AXES_IN_HAND
        R=T[:3,:3];hand=R@PAPER_AXES_IN_HAND.T
        q=Rotation.from_matrix(hand).as_quat()
        # Align the quaternion convention with MuJoCo's hand rest pose, positive x around pi.
        if q[0] < 0:q=-q
        den=np.linalg.norm(q[:3]);axisangle=q[:3]*(2*np.arccos(np.clip(q[3],-1,1))/den) if den>1e-9 else np.zeros(3)
        text=template.format(instruction=scene.instruction_for_step(args.instruction,step_index),active_arm='right',
                             current_gripper=f"{g:.2f}",current_ee_position=format_prompt_vector(T[:3,3]),
                             current_ee_axis_angle=format_prompt_vector(axisangle))
        (p/'native_prompt.txt').write_text(text)
        views=[p/'external.png',p/'wrist.png']
        arrays=[]
        for f in views:
            with Image.open(f) as img: arrays.append(np.asarray(img.convert('RGB').resize((128,128),Image.Resampling.BILINEAR)))
        if compass:
            projection = isaac_projection(info, (128, 128))
            arrays.insert(1, np.asarray(draw_axes(Image.fromarray(arrays[1]), projection)))
            arrays = arrays[:len(order)]
            views = [p / (slot + "_policy.png") for slot in order]
            for array, path in zip(arrays, views):
                Image.fromarray(array).save(path)
        context = {'current':{'images':[str(x) for x in views]}, 'native_prompt':'native_prompt.txt',
                   'source':'RGB and robot proprioception only'}
        if compass:
            context["current"]["images"] = [path.name for path in views]
            context.update(wrist_view=mode, compass_pixels=projection.tolist(), axis_length_m=0.025,
                           image_base="context file directory")
        Path(context_path).write_text(json.dumps(context))
        pred=policy.predict(text,arrays)
        (p/'native_prediction.json').write_text(json.dumps(pred))
        raw = pred["prediction"].strip()
        # Training labels completion after applying the action. Isaac judges the resulting physical state.
        out = "0|" + raw.split("|", 1)[1]
        client.usage.append(dict(backend='vllm_bf16_native_libero',model=args.model,seconds=pred['latency_s'],
                            usage=dict(prompt_tokens=pred['prompt_tokens'],completion_tokens=pred['output_tokens'],
                                       finish_reason=pred['finish_reason'],has_final_text=bool(raw),reasoning_chars=0)))
        (p/'model_message.json').write_text(json.dumps({'role':'assistant','content':raw}))
        return out
    client.chat=chat
