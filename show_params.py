"""Проверка фактических значений установленной версии Playground."""
import json
from pathlib import Path
from mujoco_playground import registry
from mujoco_playground.config import manipulation_params
from device_utils import default_num_envs, default_torch_device
from config import ENV_NAME
import jax, torch
from importlib.metadata import version

cfg = manipulation_params.rsl_rl_config(ENV_NAME).to_dict()
env = registry.get_default_config(ENV_NAME)
info = dict(num_envs=default_num_envs(), max_iters=1001,
            learning_rate=float(cfg['algorithm']['learning_rate']),
            reward_scales={k: float(v) for k,v in env.reward_config.scales.items()},
            torch_device=default_torch_device(), jax_devices=str(jax.devices()),
            versions={k:version(k) for k in ['playground','jax','mujoco','mujoco-mjx','rsl-rl-lib','torch']})
Path('results').mkdir(exist_ok=True)
Path('results/default_parameters.json').write_text(json.dumps(info,ensure_ascii=False,indent=2))
print(json.dumps(info, ensure_ascii=False, indent=2))
if not torch.cuda.is_available() or not any(d.platform == 'gpu' for d in jax.devices()):
    raise RuntimeError('GPU не доступен для PyTorch или JAX: проверьте тип среды Colab.')
