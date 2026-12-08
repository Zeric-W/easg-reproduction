'use strict';
const select = id => document.getElementById(id);
const taskRows = Array.from(select('taskrows').rows);
function chooseSeed(button) {
  const key = button.dataset.seed;
  const denom = key === 'all' ? 48 : 16;
  document.querySelectorAll('[data-seed]').forEach(b => b.setAttribute('aria-pressed', String(b === button)));
  experiment.seeds[key].forEach((values, i) => {
    const row = taskRows[i];
    values.forEach((value, j) => {
      const bar = row.cells[j + 1].querySelector('.barcell');
      bar.lastElementChild.textContent = value;
      bar.querySelector('i').style.width = (100 * value / denom) + '%';
    });
    const diff = values[0] - values[1];
    row.cells[4].textContent = (diff >= 0 ? '+' : '') + diff;
  });
  select('denom').textContent = '每项 ' + denom + ' 局 · 单元格为成功局数';
}
document.querySelectorAll('[data-seed]').forEach(b => b.addEventListener('click', () => chooseSeed(b)));
function chooseMovie(button) {
  const movie = experiment.movies[Number(button.dataset.movie)];
  const player = select('player');
  player.pause(); player.poster = movie.poster; player.src = movie.src; player.load();
  select('filmtitle').textContent = movie.title; select('filmdesc').textContent = movie.desc;
  const values = [movie.wall.toFixed(1)+' 秒', movie.sim.toFixed(1)+' 秒', movie.success?'成功':'失败'];
  select('filmstats').querySelectorAll('dd').forEach((dd,i) => {dd.textContent = values[i];});
  select('filmfile').href = movie.src; select('filmresult').href = movie.result;
  document.querySelectorAll('[data-movie]').forEach(b => b.setAttribute('aria-pressed', String(b === button)));
}
document.querySelectorAll('[data-movie]').forEach(b => b.addEventListener('click', () => chooseMovie(b)));
function showTrials() {
  const body = select('trials'); body.replaceChildren();
  for (const trial of experiment.trials) {
    if (trial.branch !== select('branch').value || trial.interface !== select('iface').value) continue;
    const row = body.insertRow(); const heading = document.createElement('th'); heading.scope = 'row';
    heading.textContent = trial.task; row.append(heading);
    const success = trial.success === 'True', out = document.createElement('span');
    out.className = success ? 'outcome yes' : 'outcome'; out.textContent = success ? '成功' : '失败'; row.insertCell().append(out);
    row.insertCell().textContent = Number(trial.elapsed_s).toFixed(1);
    row.insertCell().textContent = Number(trial.sim_s).toFixed(1);
    const result = document.createElement('a'), timing = document.createElement('a');
    result.href = 'data/' + trial.physical_result; result.textContent = '终态';
    timing.href = result.href.replace(/result\.json$/, 'trial_timing.json'); timing.textContent = '计时';
    row.insertCell().append(result, ' · ', timing);
  }
}
['branch','iface'].forEach(id => select(id).addEventListener('change', showTrials));
