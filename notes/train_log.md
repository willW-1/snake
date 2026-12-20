#small_scale:
replay_capacity=1000, batch_size=100, decay_steps=10000, 
                      num_episodes=1000, target_sync_steps=500, 
####NEW EVALUATION####
basic information:
episodes = 100, seeds = 10000 ~ 10100, save_path = models/small_scale_qnet_seed_1.pt, grid_size = 12, wrap = False
random:
mean: 0.12, median: 0.0, stdev: 0.32659863237109044, SE: 0.032659863237109045, min: 0, max: 1, 0 account for: 88.00%
model:
mean: 20.47, median: 19.0, stdev: 8.006884663850355, SE: 0.8006884663850355, min: 2, max: 42, 0 account for: 0.00%
diffs mean: 20.35, diffs SE: 0.800173592277187
among all, model wins 100, ties 0, loses 0
die reasons in the model: [('hit_self', 89), ('hit_wall', 9), ('timeout', 2)]
####NEW EVALUATION####
basic information:
episodes = 100, seeds = 10000 ~ 10100, save_path = models/small_scale_qnet_seed_2.pt, grid_size = 12, wrap = False
random:
mean: 0.12, median: 0.0, stdev: 0.32659863237109044, SE: 0.032659863237109045, min: 0, max: 1, 0 account for: 88.00%
model:
mean: 18.66, median: 18.0, stdev: 8.165237970268295, SE: 0.8165237970268295, min: 8, max: 48, 0 account for: 0.00%
diffs mean: 18.54, diffs SE: 0.8206206077220959
among all, model wins 100, ties 0, loses 0
die reasons in the model: [('hit_self', 74), ('timeout', 19), ('hit_wall', 7)]
####NEW EVALUATION####
basic information:
episodes = 100, seeds = 10000 ~ 10100, save_path = models/small_scale_qnet_seed_3.pt, grid_size = 12, wrap = False
random:
mean: 0.12, median: 0.0, stdev: 0.32659863237109044, SE: 0.032659863237109045, min: 0, max: 1, 0 account for: 88.00%
model:
mean: 18.83, median: 19.0, stdev: 8.047905807027558, SE: 0.8047905807027558, min: 2, max: 43, 0 account for: 0.00%
diffs mean: 18.71, diffs SE: 0.8121918218964999
among all, model wins 100, ties 0, loses 0
die reasons in the model: [('hit_self', 85), ('hit_wall', 10), ('timeout', 5)]

#first_big_scale(cfg default)
####NEW EVALUATION####
basic information:
episodes = 100, seeds = 10000 ~ 10100, save_path = models/large_scale_qnet_1.pt, grid_size = 12, wrap = False
random:
mean: 0.12, median: 0.0, stdev: 0.32659863237109044, SE: 0.032659863237109045, min: 0, max: 1, 0 account for: 88.00%
model:
mean: 22.53, median: 22.0, stdev: 7.734815688649196, SE: 0.7734815688649196, min: 6, max: 46, 0 account for: 0.00%
diffs mean: 22.41, diffs SE: 0.769637852656965
among all, model wins 100, ties 0, loses 0
die reasons in the model: [('hit_self', 89), ('hit_wall', 11)]
