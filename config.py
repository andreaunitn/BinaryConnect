CONFIGS = {

    # MLP trained with deterministic BinaryConnect
    "mnist": dict(
        # BN parameters
        batch_size=100,
        alpha=.15,          # exponential moving average factor
        epsilon=1e-4,
        # MLP parameters
        num_units=1280,
        n_hidden_layers=3,
        dropout_in=0.,      # 0. means no dropout
        dropout_hidden=0.,
        # Training parameters
        num_epochs=250,
        LR_start=.001,
        LR_fin=0.000003,
        # BinaryConnect
        binary=True,
        stochastic=False,
        H=1.,               # (-H,+H) are the two binary values; can be "Glorot"
        W_LR_scale="Glorot",
    ),

    # CNN trained with stochastic BinaryConnect.
    "cifar10": dict(
        batch_size=50,
        alpha=.1,
        epsilon=1e-4,
        filters=(128, 256, 512),
        num_units=1024,
        num_epochs=500,
        LR_start=0.003,
        LR_fin=0.000002,
        binary=True,
        stochastic=True,
        H=1.,
        W_LR_scale="Glorot",
        train_set_size=45000,
    ),

    # CNN trained with stochastic BinaryConnect.
    "svhn": dict(
        batch_size=50,
        alpha=.1,
        epsilon=1e-4,
        filters=(64, 128, 256),
        num_units=1024,
        num_epochs=200,
        LR_start=0.01,
        LR_fin=0.000003,
        binary=True,
        stochastic=True,
        H=1.,
        W_LR_scale="Glorot",
    ),
}
