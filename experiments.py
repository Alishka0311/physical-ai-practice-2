"""План экспериментов: все изменения изолированы относительно baseline."""
EXPERIMENTS = {
    'baseline': (1001, None, None),
    'max_iters_500': (500, None, None),
    'box_target_strong': (1001, 'box_target', 40.0),
    'qpos_strong': (1001, 'robot_target_qpos', 30.0),
    'gripper_box_zero': (1001, 'gripper_box', 0.0),
}
HYPOTHESIS = '''Параметр: env_cfg.reward_config.scales.gripper_box (вес основной компоненты награды).
Изменение: 4.0 → 0.0; остальные параметры как в baseline.
Ожидание по mean_reward: снижение относительно baseline.
Ожидание по SR: снижение относительно baseline.
Обоснование: без прямого вознаграждения за приближение захвата к кубу сложнее выучить подход и первый контакт, необходимый для активации box_target. Гипотеза записана до запуска; результат может её опровергнуть.'''
