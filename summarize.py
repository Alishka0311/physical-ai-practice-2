"""Сводная таблица и графики исключительно по сохранённым результатам."""
import csv
import json
from pathlib import Path
from shutil import copy2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from experiments import EXPERIMENTS, HYPOTHESIS

out = Path('results')
out.mkdir(exist_ok=True)
if not any(Path('logs').glob('*/training_summary.json')) and (out/'comparison.csv').exists():
    raise SystemExit('Нет исходных logs/; сохранённый экспорт results/ оставлен без изменений.')

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}

def fmt(v, digits=2):
    return '—' if v is None else f'{v:.{digits}f}'

def delta(v, b, digits=2):
    return '—' if v is None or b is None else f'{v-b:+.{digits}f}'

rows = []
curves = {}
for name, (iters, key, value) in EXPERIMENTS.items():
    log = Path('logs')/name
    t = read_json(log/'training_summary.json')
    e = read_json(log/'evaluation.json') if t else {}
    reward = None
    if t and list(log.glob('events.out.tfevents.*')):
        ea = EventAccumulator(str(log), size_guidance={'scalars': 0})
        ea.Reload()
        if 'Train/mean_reward' in ea.Tags()['scalars']:
            vals = sorted({p.step:p for p in ea.Scalars('Train/mean_reward') if p.step < iters}.values(), key=lambda p:p.step)
            if vals:
                curves[name] = [(p.step, p.value) for p in vals]
                reward = vals[-1].value
    n = e.get('episodes')
    sr = e.get('successes')/n*100 if n else None
    obs = log/'behavior.txt'
    behavior = obs.read_text(encoding='utf-8').strip().replace('\n',' ') if obs.exists() else ''
    if n:
        automatic = f"Захватов {e['grasps']}/{n}; среднее конечное расстояние {e['mean_final_distance_m']:.3f} м; среднее максимальное изменение углов {e['mean_max_joint_displacement_rad']:.3f} рад."
        behavior = (behavior + ' ' + automatic).strip()
    change = ('MAX_ITERS = 500' if name == 'max_iters_500' else
              f'env_cfg.reward_config.scales.{key} = {value}' if key else '—')
    if t and name=='baseline' and t['num_envs']!=4096:
        change = f"NUM_ENVS = {t['num_envs']} (общий адаптированный baseline)"
    row = dict(experiment=name, change=change, command='', mean_reward=reward,
               sr=f"{e['successes']}/{n}" if n else '', sr_pct=sr,
               time_sec=t.get('training_seconds'), behavior=behavior,
               num_envs=t.get('num_envs'), max_iters=t.get('max_iters'),
               checkpoint=e.get('checkpoint',''), resumes=t.get('resume_count'), status='готов' if reward is not None and n==10 else 'не завершён')
    rows.append(row)
    if t:
        evidence = out/'evidence'/name
        evidence.mkdir(parents=True, exist_ok=True)
        for p in list(log.glob('events.out.tfevents.*')) + [log/x for x in ('run_settings.json','training_summary.json','config.json','evaluation.json','preview.mp4','behavior.txt','train_console.txt','eval_console.txt','command.txt')]:
            if p.is_file(): copy2(p,evidence/p.name)
        if name in curves:
            with (evidence/'learning_curve.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.writer(f); w.writerow(['iteration','mean_reward']); w.writerows(curves[name])
base=rows[0]
for r in rows:
    r['delta_mean_reward'] = r['mean_reward']-base['mean_reward'] if r['mean_reward'] is not None and base['mean_reward'] is not None else None
    r['delta_sr_pp'] = r['sr_pct']-base['sr_pct'] if r['sr_pct'] is not None and base['sr_pct'] is not None else None
with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
if curves:
    fig,ax=plt.subplots(figsize=(10,5))
    for name,c in curves.items(): ax.plot(*zip(*c),label=name,linewidth=1.2)
    ax.set(xlabel='Итерация',ylabel='Train/mean_reward',title='Кривые обучения (награды с разными весами не сопоставимы напрямую)')
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(out/'learning_curves.png',dpi=150); plt.close(fig)
valid=[r for r in rows if r['sr_pct'] is not None]
if valid:
    fig,ax=plt.subplots(figsize=(9,4)); bars=ax.bar([r['experiment'] for r in valid],[r['sr_pct'] for r in valid]); ax.bar_label(bars,labels=[r['sr'] for r in valid]); ax.set(ylabel='SR, %',ylim=(0,110),title='Успешная доставка куба к цели'); ax.tick_params(axis='x',labelrotation=15); fig.tight_layout(); fig.savefig(out/'success_rate.png',dpi=150); plt.close(fig)
lines=['# Практика №2 — результаты', '', '## Таблица наблюдений', '', '| Эксперимент | Изменение в коде / настройки Colab | Команда запуска | mean_reward | SR | Время, с | Δ reward | Δ SR, п.п. | Поведение |', '|---|---|---|---:|---:|---:|---:|---:|---|']
for i,r in enumerate(rows):
    lines.append(f"| {r['experiment']} | {r['change']} |  | {fmt(r['mean_reward'])} | {r['sr'] or '—'} | {fmt(r['time_sec'],1)} | {delta(r['mean_reward'],base['mean_reward']) if i else '—'} | {delta(r['sr_pct'],base['sr_pct'],0) if i else '—'} | {r['behavior'].replace('|','/')} |")
lines += ['', 'Команда запуска оставлена пустой по шаблону Colab; фактически выполненные команды сохранены в `evidence/*/command.txt`. Δ SR — разность в процентных пунктах. Пропуски означают отсутствие данных, не нулевой результат.', '', '## Самостоятельный эксперимент: гипотеза', '', HYPOTHESIS, '', '## Сопоставление с гипотезой', '']
r=rows[-1]
if all(x is not None for x in (r['delta_mean_reward'],r['delta_sr_pp'])):
    lines += [f"- Δ mean_reward: {r['delta_mean_reward']:+.2f}; ожидаемое снижение {'подтвердилось' if r['delta_mean_reward']<0 else 'не подтвердилось'}.",f"- Δ SR: {r['delta_sr_pp']:+.0f} п.п.; ожидаемое снижение {'подтвердилось' if r['delta_sr_pp']<0 else 'не подтвердилось'}.", '- Интерпретация: изменение веса влияет на формирование сигнала награды; SR оценивает доставку независимо от обучающей награды.']
else: lines.append('Не завершено: нужны baseline и gripper_box_zero.')
lines += ['', '## Сравнение', '', f"Количество сред в baseline: {base['num_envs'] or '—'} (исходный GPU-дефолт: 4096). Число восстановлений указано в comparison.csv.", '']
if all(r['status']=='готов' for r in rows):
    max_delta = max(abs(r['delta_sr_pp']) for r in rows[1:4])
    strongest = [r for r in rows[1:4] if abs(r['delta_sr_pp']) == max_delta]
    if max_delta == 0:
        lines.append('Все три заданные модификации дали тот же SR, что и baseline; по SR нельзя выделить сильнейшую модификацию.')
    else:
        lines.append('Наибольшее абсолютное отклонение SR от baseline: ' + ', '.join(r['experiment'] for r in strongest) + f' ({max_delta:.0f} п.п.).')
    lines.append('Это описательное сравнение одного запуска на конфигурацию и 10 эпизодов. При изменении награды абсолютные mean_reward имеют разные шкалы.')
else: lines.append('Сравнение будет доступно после завершения всех запусков.')
(out/'AUTO_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('\n'.join(lines))
