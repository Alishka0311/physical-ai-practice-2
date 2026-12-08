"""Обучение Panda PickCube с RSL-RL (PPO).

Запуск:
    python3 train.py
    python3 train.py --num_envs 4096 --max_iters 1001
    python3 train.py --exp_name my_run --resume logs/my_run/model_150.pt
"""

import argparse
import json
import os
import time
from pathlib import Path
from datetime import datetime

from device_utils import (
    apply_mjx_overrides_to_playground_cfg,
    default_num_envs,
    default_torch_device,
    rslrl_brax_wrapper_jax_device_rank,
)

import jax
import torch
from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner

from config import ENV_NAME, build_runner_cfg


jax.config.update("jax_default_matmul_precision", "highest")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение PandaPickCube (RSL-RL PPO)")
    parser.add_argument("--exp_name", type=str, default=None,
                        help="Имя эксперимента (default: PandaPickCube_YYYYMMDD_HHMMSS)")
    parser.add_argument("--num_envs", type=int, default=None,
                        help="Число параллельных сред (по умолчанию: 4096 на CUDA, меньше на CPU/MPS)")
    parser.add_argument("--max_iters", type=int, default=1001,
                        help="Количество итераций обучения (default: 1001)")
    parser.add_argument("--device", type=str, default=None,
                        help="Устройство PyTorch (по умолчанию: лучший доступный cuda/mps/cpu)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Путь к чекпоинту для продолжения обучения")
    parser.add_argument("--save_interval", type=int, default=50,
                        help="Интервал сохранения чекпоинтов (default: 50)")
    parser.add_argument("--seed", type=int, default=1,
                        help="Random seed (default: 1)")
    parser.add_argument("--reward-key", choices=["gripper_box", "box_target", "no_floor_collision", "robot_target_qpos"])
    parser.add_argument("--reward-value", type=float)
    args = parser.parse_args()
    if (args.reward_key is None) != (args.reward_value is None):
        parser.error("--reward-key и --reward-value задаются вместе")
    return args


def resolve_log_dir(args) -> str:
    """Возвращает директорию лога и создаёт её."""
    if args.exp_name:
        exp_name = args.exp_name
    elif args.resume:
        # Продолжаем тот же эксперимент: берём имя из пути к чекпоинту
        exp_name = os.path.basename(os.path.dirname(os.path.abspath(args.resume)))
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_name = f"{ENV_NAME}_{timestamp}"

    log_dir = os.path.join("logs", exp_name)
    os.makedirs(log_dir, exist_ok=True)
    return log_dir


def main():
    args = parse_args()

    device = default_torch_device(args.device)
    num_envs = default_num_envs(args.num_envs)
    device_rank = rslrl_brax_wrapper_jax_device_rank(device)

    log_dir = resolve_log_dir(args)
    torch.manual_seed(args.seed)
    if os.path.isfile(os.path.join(log_dir, "training_summary.json")) and not args.resume:
        raise RuntimeError("Запуск уже завершён; выберите другую папку или сохраните прежние результаты.")

    print(f"Среда:            {ENV_NAME}")
    print(f"Устройство:       {device}")
    print(f"Параллельных сред: {num_envs}")
    print(f"Итерации:         {args.max_iters}")
    print(f"Лог/чекпоинты:    {log_dir}")
    print()

    env_cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(env_cfg)
    # Каждый запуск получает новую исходную конфигурацию среды.
    if args.reward_key is not None:
        env_cfg.reward_config.scales[args.reward_key] = args.reward_value
    raw_env = registry.load(ENV_NAME, config=env_cfg)

    brax_env = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_actors=num_envs,
        seed=args.seed,
        episode_length=env_cfg.episode_length,
        action_repeat=1,
        device_rank=device_rank,
    )
    brax_env.device = torch.device(device)
    # RSL-RL 3.x Logger обращается к env.cfg, которого нет в RSLRLBraxWrapper
    brax_env.cfg = {}

    cfg_dict = build_runner_cfg(raw_env.observation_size)
    cfg_dict["seed"] = args.seed
    cfg_dict["max_iterations"] = args.max_iters
    cfg_dict["save_interval"] = args.save_interval
    cfg_dict["logger"] = "tensorboard"
    print("learning_rate:", cfg_dict["algorithm"]["learning_rate"])
    print("reward_config.scales:", env_cfg.reward_config.scales)
    metadata = {"experiment": args.exp_name, "num_envs": num_envs,
                "max_iters": args.max_iters, "seed": args.seed, "device": device,
                "learning_rate": float(cfg_dict["algorithm"]["learning_rate"]),
                "reward_scales": {k: float(v) for k, v in env_cfg.reward_config.scales.items()},
                "reward_key": args.reward_key, "reward_value": args.reward_value,
                "num_steps_per_env": cfg_dict["num_steps_per_env"]}
    with open(os.path.join(log_dir, "run_settings.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    # Сохраняем конфиг до создания runner'а (construct_algorithm делает pop на actor/critic)
    config_path = os.path.join(log_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(cfg_dict, f, indent=2, default=str)
    print(f"Конфиг сохранён: {config_path}")

    runner = OnPolicyRunner(brax_env, cfg_dict, log_dir, device=device)

    previous_seconds = 0.0
    resume_count = 0
    if args.resume:
        print(f"Загрузка чекпоинта: {args.resume}", flush=True)
        infos = runner.load(args.resume, map_location=device) or {}
        previous_seconds = float(infos.get("training_seconds", 0.0))
        resume_count = int(infos.get("resume_count", 0)) + 1
        # В RSL-RL 5.0.1 checkpoint хранит индекс уже выполненной итерации.
        runner.current_learning_iteration += 1
    start_iter = runner.current_learning_iteration
    remaining = args.max_iters - start_iter
    if remaining < 0:
        raise RuntimeError("Чекпоинт выходит за пределы плана эксперимента")

    print("=" * 60)
    print("  Начинаю обучение...")
    print("=" * 60)
    print()

    t_start = time.monotonic()
    original_save = runner.save

    def save_safely(path, infos=None):
        # Сначала пишем временный файл. При обрыве предыдущий checkpoint остаётся.
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        writer = runner.logger.writer
        if writer is not None and hasattr(writer, "flush"):
            writer.flush()
        details = dict(infos or {})
        details.update(training_seconds=previous_seconds + time.monotonic() - t_start,
                       resume_count=resume_count)
        original_save(str(tmp), infos=details)
        os.replace(tmp, path)
        print(f"Сохранён чекпоинт: {path.name}", flush=True)

    runner.save = save_safely
    if remaining:
        print(f"Итераций осталось: {remaining} из {args.max_iters}", flush=True)
        runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=False)
    elapsed = previous_seconds + (time.monotonic() - t_start if remaining else 0.0)
    metadata["training_seconds"] = elapsed
    metadata["resume_count"] = resume_count
    target = Path(log_dir) / "training_summary.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(tmp, target)

    print()
    print("=" * 60)
    print(f"  Обучение завершено за {elapsed:.0f} с ({elapsed / 60:.1f} мин)")
    print(f"  Логи и чекпоинты: {log_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
