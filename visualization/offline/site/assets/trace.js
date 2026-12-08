'use strict';
const get = id => document.getElementById(id);
const slider = get('step'), model = get('tracemodel');
function draw() {
  const run = traceData[model.value], item = run.records[Number(slider.value) - 1];
  get('current').textContent = slider.value + ' / ' + run.n;
  get('prediction').textContent = item.prediction;
  get('action').textContent = item.action ? JSON.stringify(item.action) : '该回复未执行控制动作。';
  get('stepstatus').textContent = item.error ? '解析失败 · ' + item.error : item.success ? '环境确认任务成功。' : '控制动作已执行。';
  get('prompt').textContent = item.prompt; get('state').textContent = JSON.stringify(item.state, null, 2);
  get('rawlog').href = run.log;
}
model.addEventListener('change', () => { slider.max = traceData[model.value].n; slider.value = 1; draw(); });
get('first').addEventListener('click', () => { slider.value = 1; draw(); });
get('last').addEventListener('click', () => { slider.value = slider.max; draw(); });
slider.addEventListener('input', draw); draw();
