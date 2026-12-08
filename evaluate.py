"""Проверка политики без VNC: 10 эпизодов, SR и видео первых двух эпизодов.
Использует функции исходного inference.py. Функция награды при оценке исходная.
"""
import argparse
import json
from pathlib import Path

import jax
import numpy as np
import torch
from mujoco_playground import registry
from config import ENV_NAME
from device_utils import apply_mjx_overrides_to_playground_cfg, default_torch_device
from inference import build_runner, rollout_single_episode, SUCCESS_THRESHOLD, GRASP_Z_THRESHOLD


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default=None)
    parser.add_argument('--preview-episodes', type=int, default=2)
    args = parser.parse_args()
    assert args.episodes > 0
    torch.manual_seed(args.seed)
    device = default_torch_device(args.device)
    directory = Path(args.checkpoint).parent
    runner = build_runner(args.checkpoint, device)
    policy = runner.get_inference_policy(device=device)
    cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(cfg)
    env = registry.load(ENV_NAME, config=cfg)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    rows = []
    video_path = directory / 'preview.mp4'
    video_frames = []
    video_error = None
    for ep in range(args.episodes):
        trajectory, reward, grasp, success, err = rollout_single_episode(
            env, policy, jax.random.PRNGKey(args.seed + ep), cfg.episode_length,
            isinstance(env.observation_size, dict), reset, step)
        q0 = np.asarray(trajectory[0].data.qpos)[:7]
        max_motion = max(float(np.linalg.norm(np.asarray(s.data.qpos)[:7] - q0)) for s in trajectory)
        rows.append(dict(episode=ep+1, seed=args.seed+ep, reward=reward,
                         grasped=bool(grasp), success=bool(success), final_distance_m=err,
                         max_joint_displacement_rad=max_motion))
        print(f'{ep+1}/{args.episodes}: reward={reward:.2f}; захват={grasp}; успех={success}; расстояние={err:.3f} м', flush=True)
        if ep < args.preview_episodes and video_error is None:
            try:
                video_frames.extend(env.render(trajectory[::2], height=480, width=640))
            except Exception as exc:
                video_error = str(exc)
                video_frames.clear()
    if video_frames:
        try:
            import imageio.v3 as iio
            iio.imwrite(str(video_path), np.stack(video_frames), fps=1.0/env.dt/2)
        except Exception as exc:
            video_error = str(exc)
    summary = dict(checkpoint=Path(args.checkpoint).name, episodes=len(rows), seed=args.seed,
                   successes=sum(r['success'] for r in rows), grasps=sum(r['grasped'] for r in rows),
                   mean_inference_reward=float(np.mean([r['reward'] for r in rows])),
                   mean_final_distance_m=float(np.mean([r['final_distance_m'] for r in rows])),
                   mean_max_joint_displacement_rad=float(np.mean([r['max_joint_displacement_rad'] for r in rows])),
                   success_threshold_m=SUCCESS_THRESHOLD, grasp_threshold_z_m=GRASP_Z_THRESHOLD,
                   video_error=video_error, details=rows)
    tmp = directory/'evaluation.tmp'
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(directory/'evaluation.json')
    print(f"Итого: захватов {summary['grasps']}/{args.episodes}, success rate = {summary['successes']}/{args.episodes}")
    if video_error:
        print('Видео не сохранено:', video_error, '(метрики рассчитаны)')


if __name__ == '__main__':
    main()
