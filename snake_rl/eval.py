"""评估当前模型 vs 随机基线（C10 step 1）。
"""
import random
import statistics

from snake_rl.agent import Agent
from snake_rl.config import TrainConfig
from snake_rl.env import SnakeEnv
from snake_rl import network, state

cfg = TrainConfig()

def main(startseed: int = 10000, episodes: int = 100, save_path: str = cfg.save_path, grid_size: int = cfg.grid_size, wrap: bool = cfg.wrap) -> None:
    seeds = list(range(startseed, startseed + episodes))
    qnet = network.QNetwork(in_dim=len(state.FEATURES))
    qnet.load(path=save_path)
    agent = Agent(net=qnet)
    #random
    random_scores = []
    for seed in seeds:
        env = SnakeEnv(grid_size=grid_size, seed=seed, wrap=wrap)
        obs = env.reset()
        _rng = random.Random(seed)
        while not obs.done:
            action = _rng.randint(0, 3)
            obs = env.step(action=action)
        random_scores.append(env.scores)

    #model
    model_scores = []
    reason = {}
    for seed in seeds:
        env = SnakeEnv(grid_size=grid_size, seed=seed, wrap=wrap)
        obs = env.reset()
        while not obs.done:
            current_state = state.build(obs=obs)
            action = agent.act(state=current_state, training=False)
            obs = env.step(action=action)
        reason[obs.event] = reason.get(obs.event, 0) + 1
        model_scores.append(env.scores)
    reason = sorted(reason.items(), key=lambda w: w[1], reverse=True)

    print("####NEW EVALUATION####")
    print(f"basic information:\nepisodes = {episodes}, seeds = {startseed} ~ {startseed + episodes}, save_path = {save_path}, grid_size = {grid_size}, wrap = {wrap}")
    
    print("random:")
    print(f"mean: {statistics.mean(random_scores)}, median: {statistics.median(random_scores)}, stdev: {statistics.stdev(random_scores)}, SE: {statistics.stdev(random_scores) / (len(random_scores) ** 0.5)}", end=", ")
    print(f"min: {min(random_scores)}, max: {max(random_scores)}, 0 account for: {random_scores.count(0) / len(random_scores):.2%}" )

    print("model:")
    print(f"mean: {statistics.mean(model_scores)}, median: {statistics.median(model_scores)}, stdev: {statistics.stdev(model_scores)}, SE: {statistics.stdev(model_scores) / (len(model_scores) ** 0.5)}", end=", ")
    print(f"min: {min(model_scores)}, max: {max(model_scores)}, 0 account for: {model_scores.count(0) / len(model_scores):.2%}" )

    diffs = [a - b for a, b in zip(model_scores, random_scores)]
    print(f"diffs mean: {statistics.mean(diffs)}, diffs SE: {statistics.stdev(diffs) / (len(diffs) ** 0.5)}")
    win, tie, lose = 0, 0, 0
    for i in diffs:
        if i > 0 : win += 1
        elif i == 0: tie += 1
        else: lose += 1
    print(f"among all, model wins {win}, ties {tie}, loses {lose}")

    print(f"die reasons in the model: {reason}")

if __name__ == "__main__":
    main(save_path="models/small_scale_qnet_seed_1.pt")
    main(save_path="models/small_scale_qnet_seed_2.pt")
    main(save_path="models/small_scale_qnet_seed_3.pt")
