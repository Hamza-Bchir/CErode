"""Linear probe: L2-regularised softmax regression.

For one feature matrix (one model, block, timestep, conditioning),
we fit one probe per training set and store its log-probabilities on the test images.
"""

import numpy as np
import torch


def balanced_training_sets(y: np.ndarray, train: np.ndarray, per_class: int, n_sets: int, seed: int) -> np.ndarray:
    """Draw `n_sets` training sets with `per_class` training images of every class, without replacement.

    Args:
        y (np.ndarray): Labels of all images.
        train (np.ndarray): Positions of the training images.
        per_class (int): Number of images per class in a training set.
        n_sets (int): Number of training sets.
        seed (int): Seed of the draws.

    Returns:
        np.ndarray: `(n_sets, per_class * n_classes)` image positions.
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(y[train])
    sets = []
    for _ in range(n_sets):
        picks = [rng.choice(train[y[train] == c], size=per_class, replace=False) for c in classes]
        sets.append(np.concatenate(picks))
    return np.stack(sets)


def fit_softmax(x_train: torch.Tensor, y_train: torch.Tensor, x_test: torch.Tensor, l2_penalty: float, lbfgs: dict,
                n_classes: int) -> np.ndarray:
    """Fit softmax regression on the training images, and return the `(n_test, n_classes)` log-probabilities of
    `x_test`.

    The loss is the mean cross-entropy + l2_penalty / 2 * ||W||^2 (the bias is not penalised),
    on features standardised with the training set's mean and std.
    It is solved with full-batch L-BFGS in float64, starting from zero.
    """
    x_train = x_train.double()
    mean, std = x_train.mean(dim=0, keepdim=True), x_train.std(dim=0, keepdim=True) + 1e-6
    x_train, x_test = (x_train - mean) / std, (x_test.double() - mean) / std

    weight = torch.zeros(x_train.shape[1], n_classes, dtype=torch.float64, device=x_train.device, requires_grad=True)
    bias = torch.zeros(n_classes, dtype=torch.float64, device=x_train.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], lr=1.0, line_search_fn="strong_wolfe",
                                  max_iter=lbfgs["max_iter"], max_eval=2 * lbfgs["max_iter"],
                                  tolerance_grad=lbfgs["tolerance_grad"],
                                  tolerance_change=lbfgs["tolerance_change"], history_size=lbfgs["history_size"])

    def loss_and_gradient():
        optimizer.zero_grad()
        cross_entropy = torch.nn.functional.cross_entropy(x_train @ weight + bias, y_train)
        loss = cross_entropy + 0.5 * l2_penalty * (weight**2).sum()
        loss.backward()
        return loss

    optimizer.step(loss_and_gradient)
    with torch.no_grad():
        return torch.log_softmax(x_test @ weight + bias, dim=1).float().cpu().numpy()


def run_probe(x: np.ndarray, y: np.ndarray, training_sets: np.ndarray, test: np.ndarray, settings: dict,
              device) -> np.ndarray:
    """Fit one probe per training set, and return the test log-probabilities `(S, n_test, n_classes)`.

    Args:
        x (np.ndarray): `(n_images, dims)` features.
        y (np.ndarray): `(n_images,)` labels.
        training_sets (np.ndarray): `(S, n_train)` image positions.
        test (np.ndarray): Positions of the test images.
        settings (dict): The `probe` block of the config.
        device (torch.device): Device the probes are fitted on.
    """
    n_classes = int(y.max()) + 1
    x_test = torch.from_numpy(x[test]).to(device)
    log_probs = []
    for rows in training_sets:
        log_probs.append(fit_softmax(torch.from_numpy(x[rows]).to(device), torch.from_numpy(y[rows]).to(device),
                                     x_test, float(settings["l2_penalty"]), settings["lbfgs"], n_classes))
    return np.stack(log_probs)
