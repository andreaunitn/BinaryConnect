import torch
import torch.nn as nn


class BatchNormLayer(nn.Module):

    def __init__(self, num_features, epsilon=0.01, alpha=0.5, nonlinearity=None):
        """
        @param num_features: number of units (dense) or channels (conv)
        @param epsilon: small constant added to the standard deviation before
            dividing by it, to avoid numeric problems
        @param alpha: coefficient for the exponential moving average of
            batch-wise means and standard deviations computed during training;
            the larger, the more it will depend on the last batches seen
        @param nonlinearity: nonlinearity to apply to the output (optional)
        """
        super().__init__()
        self.epsilon = epsilon
        self.alpha = alpha
        self.nonlinearity = nonlinearity

        self.register_buffer("mean", torch.zeros(num_features))
        self.register_buffer("std", torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))
        self.gamma = nn.Parameter(torch.ones(num_features))

    def forward(self, input):
        # normalize over all but the second axis (dense and conv layers)
        axes = (0,) + tuple(range(2, input.dim()))
        shape = (1, -1) + (1,) * (input.dim() - 2)

        if self.training:
            # use this batch's mean and std, and update the stored ones
            mean = input.mean(axes, keepdim=True)
            std = input.std(axes, correction=0, keepdim=True)
            with torch.no_grad():
                self.mean.mul_(1 - self.alpha).add_(self.alpha * mean.view(-1))
                self.std.mul_(1 - self.alpha).add_(self.alpha * std.view(-1))
        else:
            # use stored mean and std
            mean = self.mean.view(shape)
            std = self.std.view(shape)

        std = std + self.epsilon
        out = (input - mean) * (self.gamma.view(shape) / std) + self.beta.view(shape)

        if self.nonlinearity is not None:
            out = self.nonlinearity(out)
        return out

    def extra_repr(self):
        nl = getattr(self.nonlinearity, "__name__", None)
        return (f"{self.gamma.numel()}, epsilon={self.epsilon}, alpha={self.alpha}, "
                f"nonlinearity={nl}")
