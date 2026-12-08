"""Use the merged BF16 checkpoint and the native action alphabet on a local vLLM server."""
import base64
import io
import json
import os
import time
from pathlib import Path
import http.client
import socket as unix_socket
from PIL import Image
class LocalConnection(http.client.HTTPConnection):
    def __init__(self,path):
        super().__init__("localhost",timeout=180)
        self.path=str(path)
    def connect(self):
        self.sock=unix_socket.socket(unix_socket.AF_UNIX,unix_socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


import sys
sys.path.insert(0, str(Path.cwd() / "libero-finetune-easg/scripts"))
from tcp_action import ACTION_PATTERN
ACTION = ACTION_PATTERN.replace("[0-9]+", "[0-9]{1,2}")
MODEL="Qwen3.5-0.8B-tcp-step79300"

class Policy:
    def __init__(self, socket, alphabet):
        self.client=LocalConnection(socket)
        self.alphabet=alphabet

    def predict(self,prompt,images):
        content=[]
        for image in images:
            buf=io.BytesIO()
            Image.fromarray(image).save(buf,"PNG",compress_level=1)
            b64=base64.b64encode(buf.getvalue()).decode('ascii')
            content.append({"type":"image_url","image_url":{"url":"data:image/png;base64,"+b64}})
        content.append({"type":"text","text":prompt})
        started=time.perf_counter()
        payload=dict(model=MODEL,messages=[dict(role="user",content=content)],max_tokens=128,temperature=0,
                     chat_template_kwargs={"enable_thinking":False},allowed_token_ids=self.alphabet,
                     structured_outputs={"regex":ACTION})
        # An Isaac motion may take longer than the inference server keep-alive.
        self.client.close()
        self.client.request("POST","/v1/chat/completions",body=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
        resp=self.client.getresponse();data=resp.read()
        if resp.status!=200:raise RuntimeError(f"{resp.status}: {data[:1000]}")
        d=json.loads(data);choice=d["choices"][0];text=choice["message"]["content"]
        return dict(prediction=text,prediction_raw=text,output_tokens=d["usage"]["completion_tokens"],
                    prompt_tokens=d["usage"]["prompt_tokens"],finish_reason=choice["finish_reason"],latency_s=time.perf_counter()-started)
