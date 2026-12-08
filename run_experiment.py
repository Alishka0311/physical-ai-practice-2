"""Запуск одного эксперимента в отдельных процессах, чтобы освободить GPU между этапами."""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from experiments import EXPERIMENTS, HYPOTHESIS

parser=argparse.ArgumentParser()
parser.add_argument('name',choices=EXPERIMENTS)
parser.add_argument('--num-envs',type=int,default=1024)
parser.add_argument('--preview-episodes',type=int,default=2)
args=parser.parse_args()
name=args.name
iters,key,value=EXPERIMENTS[name]
folder=Path('logs')/name
folder.mkdir(parents=True,exist_ok=True)
Path('results').mkdir(exist_ok=True)
(Path('results')/'hypothesis.txt').write_text(HYPOTHESIS,encoding='utf-8')
# Не допускаем сравнение с baseline, обученным при другом масштабе.
for p in Path('logs').glob('*/run_settings.json'):
    settings=json.loads(p.read_text())
    if settings['num_envs']!=args.num_envs:
        raise SystemExit('Число сред отличается от предыдущих запусков. Используйте отдельную рабочую папку для нового baseline.')

def run(cmd, log):
    print(shlex.join(cmd),flush=True)
    with log.open('a',encoding='utf-8') as f:
        p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in p.stdout:
            f.write(line); f.flush()
            # Не выводить огромный журнал целиком в Colab.
            if any(k in line.lower() for k in ['learning iteration','mean reward:', 'error','traceback','завершено','success rate','/10:', 'видео','cuda','чекпоинт','итераций осталось','начинаю обучение','параллельных сред','конфиг сохранён']):
                print(line.rstrip(),flush=True)
        if p.wait()!=0:
            print('Последние строки:',flush=True)
            print(''.join(log.read_text(errors='replace').splitlines(keepends=True)[-40:]),flush=True)
            raise subprocess.CalledProcessError(p.returncode,cmd)

cmd=[sys.executable,'-u','train.py','--exp_name',name,'--num_envs',str(args.num_envs),'--max_iters',str(iters),'--seed','1','--device','cuda:0']
if key: cmd+=['--reward-key',key,'--reward-value',str(value)]
if not (folder/'training_summary.json').exists():
    checkpoints=sorted(folder.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1]))
    if checkpoints:
        import torch
        # Временные .tmp не участвуют. Если последний файл повреждён, берём предыдущий.
        valid = None
        for checkpoint in reversed(checkpoints):
            try:
                saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
                if int(saved['iter']) != int(checkpoint.stem.split('_')[-1]):
                    raise ValueError('Номер итерации не совпадает')
                valid = checkpoint
                break
            except Exception as exc:
                print(f'Повреждённый checkpoint {checkpoint}: {exc}', flush=True)
                checkpoint.rename(checkpoint.with_suffix('.broken'))
        if valid is not None:
            settings=json.loads((folder/'run_settings.json').read_text())
            expected=(args.num_envs,iters,key,value,1)
            actual=tuple(settings[k] for k in ('num_envs','max_iters','reward_key','reward_value','seed'))
            if expected != actual:
                raise RuntimeError('Настройки checkpoint не совпадают с планом')
            cmd += ['--resume',str(valid)]
            print('Продолжаю с',valid,flush=True)
    with (folder/'command.txt').open('a') as f: f.write(shlex.join(cmd)+'\n')
    run(cmd,folder/'train_console.txt')
else: print('Обучение уже завершено, повторно не запускается.')
checkpoints=sorted(folder.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1]))
if not checkpoints: raise RuntimeError('Нет чекпоинтов.')
checkpoint=checkpoints[-1]
if int(checkpoint.stem.split('_')[-1])!=iters-1: raise RuntimeError(f'Чекпоинт {checkpoint} не соответствует финальной итерации {iters-1}')
if not (folder/'evaluation.json').exists():
    eval_cmd=[sys.executable,'-u','evaluate.py','--checkpoint',str(checkpoint),'--episodes','10','--seed','42','--device','cuda:0','--preview-episodes',str(args.preview_episodes)]
    with (folder/'command.txt').open('a') as f:f.write(shlex.join(eval_cmd)+'\n')
    run(eval_cmd,folder/'eval_console.txt')
else: print('Инференс уже завершён.')
subprocess.run([sys.executable,'summarize.py'],check=True)
