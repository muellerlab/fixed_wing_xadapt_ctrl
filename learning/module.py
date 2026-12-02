import torch.nn as nn


class CNNHistoryEncoder(nn.Module):
    """Phase 2 encoder: history of [x_k, a_{k-1}], k = t-history_len ... t-1 (oldest first, flattened)
    -> ẑ, an estimate of the Phase 1 latent z = env_net(e). Tanh output, like z.

    Each step is projected to `proj` features (weights shared over time), then Conv1d layers run along
    the time axis, then a linear layer maps the flattened result to the latent. Same layout as the
    upstream xadapt StateHistoryEncoder, with the layer sizes taken from hyperparam.yaml."""

    def __init__(self, step_size, history_len, latent_size, proj=32, channels=(32, 32, 32),
                 kernels=(8, 5, 5), strides=(4, 1, 1)):
        super(CNNHistoryEncoder, self).__init__()
        if not len(channels) == len(kernels) == len(strides):
            raise ValueError("dagger.encoder channels, kernels and strides need one entry per conv layer, got "
                             "{}, {} and {}".format(list(channels), list(kernels), list(strides)))
        self.history_len, self.step_size = history_len, step_size

        self.projection = nn.Sequential(nn.Linear(step_size, proj), nn.Tanh())
        layers, size, length = [], proj, history_len
        for width, kernel, stride in zip(channels, kernels, strides):
            layers += [nn.Conv1d(size, width, kernel_size=kernel, stride=stride), nn.LeakyReLU()]
            size, length = width, (length - kernel) // stride + 1
            if length < 1:
                raise ValueError("history_len {} is too short for conv kernels {} and strides {}: the time axis "
                                 "shrinks to nothing".format(history_len, list(kernels), list(strides)))
        layers.append(nn.Flatten())
        self.conv = nn.Sequential(*layers)
        self.output = nn.Sequential(nn.Linear(size * length, latent_size), nn.Tanh())

    def forward(self, history):
        # (bs, T * step) -> (bs, T, step) -> (bs, T, proj) -> (bs, proj, T) for Conv1d. reshape(-1, ...)
        # rather than the batch size, so a traced DeployPolicy works for any batch size.
        steps = self.projection(history.reshape(-1, self.history_len, self.step_size))
        return self.output(self.conv(steps.permute(0, 2, 1)))


class MLPHistoryEncoder(nn.Module):
    """Phase 2 encoder: flattened history of [x_k, a_{k-1}], k = t-history_len ... t-1 (oldest first)
    -> ẑ, an estimate of the Phase 1 latent z = env_net(e). Tanh output, like z."""

    def __init__(self, step_size, history_len, latent_size, hidden=(256, 128)):
        super(MLPHistoryEncoder, self).__init__()
        layers, size = [], step_size * history_len
        for width in hidden:
            layers += [nn.Linear(size, width), nn.Tanh()]
            size = width
        layers += [nn.Linear(size, latent_size), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, history):
        return self.net(history)


def make_history_encoder(cfg):
    """History encoder from hyperparam.yaml (dagger.encoder): type mlp or cnn. An RNN version plugs in here."""
    space, enc = cfg["observation_space"], cfg["dagger"]["encoder"]
    step_size = int(space["state_obs_size"]) + int(space["act_size"])
    history_len, latent_size = int(space["history_len"]), int(space["latent_size"])
    if enc["type"] == "mlp":
        return MLPHistoryEncoder(step_size, history_len, latent_size, [int(w) for w in enc["hidden"]])
    if enc["type"] == "cnn":
        return CNNHistoryEncoder(step_size, history_len, latent_size, int(enc["proj"]),
                                 [int(c) for c in enc["channels"]], [int(k) for k in enc["kernels"]],
                                 [int(s) for s in enc["strides"]])
    raise NotImplementedError("history encoder type '{}' is not implemented yet".format(enc["type"]))
