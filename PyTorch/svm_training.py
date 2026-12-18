import os
import warnings
import numpy as np
import torch
import torch.nn as nn
import matplotlib

# trocar os parametros de trainamento direto pelo terminal
import argparse

# Non-interactive backend: this script only saves figures to disk. A GUI
# backend can crash at exit on headless/SSH servers with
# "ICE default IO error handler doing an exit() ... errno = 32".
# This is necessary because it was causing failures at the end of running the script on Lecun
# https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Caminhos resolvidos a partir da localização do script (não do cwd), para
# que main_pipeline.py funcione tanto rodando de dentro de PyTorch/ quanto
# da raiz do repositório.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

log_lines = []
def log_print(msg=""):
    print(msg)
    log_lines.append(msg)

# https://en.wikipedia.org/wiki/Support_vector_machine
#     Hinge loss is defined as: max(0, 1 - y * (w^T x + b)), where y in {-1, 1}.
#     The primal objective is: 0.5 * ||w||^2 + C * mean(hinge_loss), where C is the regularization parameter.
class LinearSVM(nn.Module):
    """
    A linear Support Vector Machine, implemented as a single linear layer
    (this is literally all a linear SVM is: a weight vector w, a bias b, and
    a decision score w.x + b). What makes it an "SVM" rather than plain
    linear regression is how it's trained - see `train_linear_svm`, which
    optimizes the hinge-loss objective instead of e.g. mean squared error.
    """

# Pesquisar inicializacao dos pesos.
# Isso pode fazer efeito
# Entender as diferenças entre inicializacao do SciPY e PyTorch
# Ver valores default de tudo.
    def __init__(self, n_features):
        """
        Args:
            n_features: number of input features per sample (must match the
                width of the X tensors this model will be called on).
        """
        super().__init__()
        self.linear = nn.Linear(n_features, 1, bias=True)
        # Start at w=0, b=0 instead of nn.Linear's random uniform init. The
        # SVM objective is convex, so a converged optimizer reaches the same
        # optimum from any start; zero init just makes training deterministic
        # and mirrors libsvm (sklearn's SVC), whose dual starts at alpha=0,
        # i.e. w=0. If results change with the init, training hasn't converged.
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

        #Pesquisar inicializacao de Xavier - muito usado em deep learning. Nao faz sentido aqui
    def forward(self, x):
        """
        Computes the raw decision score for a batch of samples (not a
        probability - just the signed distance-like score w.x + b; positive
        means "seizure" side of the boundary, negative means "background").

        Args:
            x: torch.Tensor of shape (batch_size, n_features).

        Returns:
            torch.Tensor of shape (batch_size,) with one decision score per
            sample.
        """
        # squeeze(-1) pra remover a dimensão de saída do Linear (batch_size, 1) -> (batch_size,)
        return self.linear(x).squeeze(-1)
    
def _objective_loss(model, X_eval, y_eval, C, class_weight_balanced=True):
    """Computes primal SVM objective on (X_eval, y_eval) under torch.no_grad()."""
    with torch.no_grad():
        y_signed = (y_eval.float() * 2 - 1)
        if class_weight_balanced:
            n_pos = (y_eval == 1).sum().item()
            n_neg = (y_eval == 0).sum().item()
            total = n_pos + n_neg
            w_pos = total / (2.0 * n_pos) if n_pos > 0 else 1.0
            w_neg = total / (2.0 * n_neg) if n_neg > 0 else 1.0
            sample_weight = torch.where(
                y_eval == 1,
                torch.full_like(y_signed, w_pos),
                torch.full_like(y_signed, w_neg),
            )
        else:
            sample_weight = torch.ones_like(y_signed)

        out = model(X_eval)
        hinge = torch.clamp(1 - y_signed * out, min=0)
        weighted_hinge = (hinge * sample_weight).sum()
        w = model.linear.weight
        return (0.5 * (w ** 2).sum() + C * weighted_hinge).item()
    
# Pre-processing recommended by Scikit-learn's SVM documentation: 
# https://scikit-learn.org/stable/modules/svm.html#tips-for-using-svm
# https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
def fit_scaler(X):
    """
    Computes the per-feature mean and standard deviation of a training set,
    to later standardize (z-score) both train and test data the same way
    (torch replacement for sklearn.preprocessing.StandardScaler().fit()).
    Standardizing matters a lot for an SVM: since the objective penalizes
    ||w||^2, features on a much larger numeric scale would dominate the
    decision boundary regardless of how informative they actually are.

    Args:
        X: torch.Tensor of shape (n_samples, n_features) - the TRAINING
            data only (never fit this on test data, or information from the
            test set leaks into training).

    Returns:
        Tuple (mean, std): both are 1D torch.Tensors of shape (n_features,).
        Any feature with zero variance (constant value) gets std=1 instead
        of 0, so dividing by it later doesn't produce NaN/Inf.
    """
    mean = X.mean(dim=0)
    # Use biased estimator (unbiased=False) to match sklearn's StandardScaler behavior
    std = X.std(dim=0, unbiased=False)
    std = torch.where(std == 0, torch.ones_like(std), std)
    return mean, std

def apply_scaler(X, mean, std):
    """
    Standardizes data using a previously fitted (mean, std) pair: (X - mean)
    / std. Apply the SAME mean/std (fitted on the training set via
    `fit_scaler`) to both training and test/validation data, so all splits
    live on the same numeric scale.

    Args:
        X: torch.Tensor of shape (n_samples, n_features) to standardize.
        mean: 1D torch.Tensor of shape (n_features,), from `fit_scaler`.
        std: 1D torch.Tensor of shape (n_features,), from `fit_scaler`.

    Returns:
        torch.Tensor of the same shape as X, standardized feature-wise.
    """
    return (X - mean) / std

# https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html
def stratified_kfold_indices(y, n_splits=3, seed=42):
    """
    Splits a dataset into `n_splits` folds for cross-validation, keeping the
    proportion of positive (seizure) vs. negative (background) samples
    roughly the same in every fold (torch/numpy replacement for
    sklearn.model_selection.StratifiedKFold). "Stratified" matters here
    specifically because seizure windows are rare: a plain random split
    could easily produce a fold with zero seizure samples, which would make
    sensitivity undefined for that fold.

    How: shuffles the positive-label indices and negative-label indices
    separately (each with the same `seed`, for reproducibility), splits each
    group into `n_splits` roughly-equal chunks with `np.array_split`, then
    for fold k, uses chunk k of both groups as the validation set and all
    the other chunks (of both groups) as the training set.

    Args:
        y: torch.Tensor of shape (n_samples,) with binary labels (0/1).
        n_splits: number of folds to create.
        seed: random seed controlling the shuffle, for reproducibility.

    Returns:
        List of `n_splits` tuples (train_idx, val_idx), where each is a 1D
        numpy array of integer indices into `y` (and the matching X) for
        that fold's training and validation subsets.
    """
    y_np = y.cpu().numpy()
    rng = np.random.RandomState(seed)
    idx_pos = rng.permutation(np.where(y_np == 1)[0])
    idx_neg = rng.permutation(np.where(y_np == 0)[0])
    pos_folds = np.array_split(idx_pos, n_splits)
    neg_folds = np.array_split(idx_neg, n_splits)

    folds = []
    for k in range(n_splits):
        test_idx = np.concatenate([pos_folds[k], neg_folds[k]])
        train_idx = np.concatenate(
            [f for i, f in enumerate(pos_folds) if i != k]
            + [f for i, f in enumerate(neg_folds) if i != k]
        )
        folds.append((train_idx, test_idx))
    return folds

# poincare_features.py samples exactly this many background windows per .edf file
# (keep both in sync); used to rebuild the file of each window for old datasets.
BG_WINDOWS_PER_FILE = 15

def infer_recording_groups(y, bg_per_file=BG_WINDOWS_PER_FILE):
    """
    Rebuilds which .edf file each window came from, for feature datasets
    saved before poincare_features.py started writing groups_<patient>.pt.

    How: poincare_features.py concatenates the files of a patient, and each
    file contributes [its seizure windows (label 1)] followed by exactly
    `bg_per_file` background windows (label 0). So a run of 1s always starts
    a new file, and inside a run of 0s a new file starts every `bg_per_file`
    windows. Several seizures of the same file land in the same group, which
    is what we want: they share one recording session.

    Args:
        y: torch.Tensor of shape (n_samples,) with binary labels (0/1), in
            the order they were saved.
        bg_per_file: background windows sampled per file.

    Returns:
        1D numpy int array of shape (n_samples,): the group (file) id of
        every window, numbered 0, 1, 2, ... in saving order.
    """
    y_np = y.cpu().numpy()
    groups = np.empty(len(y_np), dtype=np.int64)
    group = -1
    bg_count = bg_per_file  # so the first window always opens group 0
    prev = None
    for i, label in enumerate(y_np):
        if label == 1:
            if prev != 1:
                group += 1
            bg_count = 0
        else:
            if bg_count >= bg_per_file:
                group += 1
                bg_count = 0
            bg_count += 1
        groups[i] = group
        prev = label
    return groups

def load_recording_groups(features_dir, patient_id, y):
    """
    Returns the .edf file id of every window of a patient: read from
    groups_<patient>.pt (written by poincare_features.py) when it exists and
    matches `y`, otherwise rebuilt from the label layout
    (`infer_recording_groups`).
    """
    path = os.path.join(features_dir, f"groups_{patient_id}.pt")
    if os.path.exists(path):
        groups = torch.load(path, map_location='cpu').cpu().numpy()
        if len(groups) == len(y):
            return groups
        log_print(f"[AVISO] {path} não corresponde a y_{patient_id}.pt; inferindo os arquivos pelos rótulos.")
    return infer_recording_groups(y)

def grouped_split_indices(y, groups, training_rate=0.50, val_rate=1/3, seed=42):
    """
    Splits a patient's windows into train / validation / test so that EVERY
    set has seizures, without letting windows of the same recording leak
    across sets.

    Why groups and not windows: consecutive 1-second windows of one seizure
    are almost copies of each other. Shuffling single windows would put
    near-copies in train and test, and the test score would be optimistic.
    Here the unit that gets shuffled is a whole .edf file (its seizure
    windows + its background windows), so every set is made of recordings
    the other sets never saw.

    How: files with at least one seizure window and files with none are
    shuffled separately (same `seed`) and each list is cut with the same
    proportions: test = 1 - training_rate, validation = training_rate *
    val_rate, train = the rest. For the seizure files the counts are then
    forced to at least 1 per set, which is what guarantees seizures in
    train, validation and test (so a patient needs >= 3 seizure files).

    Args:
        y: torch.Tensor of shape (n_samples,) with binary labels (0/1).
        groups: array of shape (n_samples,) with the file id of each window
            (see `load_recording_groups`).
        training_rate: share of the files used for train + validation; the
            rest is the test set (same meaning as in the chronological split,
            where the validation folds also live inside the training share).
        val_rate: share of the train + validation files kept for validation.
        seed: random seed controlling the shuffle, for reproducibility.

    Returns:
        None if there are fewer than 3 seizure files. Otherwise a tuple
        (train_idx, val_idx, test_idx, counts): three sorted 1D numpy arrays
        of window indices, and a dict with the number of seizure files
        ('seizure_files') and background-only files ('background_files') in
        each set, as (train, val, test) tuples.
    """
    y_np = y.cpu().numpy()
    groups = np.asarray(groups)
    group_ids = np.unique(groups)
    has_seizure = np.array([y_np[groups == g].any() for g in group_ids])

    rng = np.random.RandomState(seed)
    seizure_groups = rng.permutation(group_ids[has_seizure])
    background_groups = rng.permutation(group_ids[~has_seizure])

    n = len(seizure_groups)
    if n < 3:
        return None
    test_rate = 1.0 - training_rate
    dev_val_rate = training_rate * val_rate

    # Seizure files: at least 1 in each set, train keeps the remainder (>= 1)
    n_test = min(max(1, int(round(n * test_rate))), n - 2)
    n_val = min(max(1, int(round(n * dev_val_rate))), n - n_test - 1)

    m = len(background_groups)
    m_test = int(round(m * test_rate))
    m_val = min(int(round(m * dev_val_rate)), m - m_test)

    def cut(arr, n_te, n_va):
        return arr[n_te + n_va:], arr[n_te:n_te + n_va], arr[:n_te]  # train, val, test

    seiz_sets = cut(seizure_groups, n_test, n_val)
    bg_sets = cut(background_groups, m_test, m_val)

    idx_sets = tuple(
        np.where(np.isin(groups, np.concatenate([s, b])))[0]
        for s, b in zip(seiz_sets, bg_sets)
    )
    counts = {
        'seizure_files': tuple(len(s) for s in seiz_sets),
        'background_files': tuple(len(b) for b in bg_sets),
    }
    return (*idx_sets, counts)

def _metrics_tensor(scores, y_true):
    """
    Same definitions as `compute_metrics`, but computed entirely on-device and
    returned as a tensor [acc, sen, spe] instead of Python floats. Used to
    score the model every epoch inside `train_linear_svm`: calling `.item()`
    3000 times per model would force a GPU->CPU sync each epoch, so the
    per-epoch values are kept as tensors and copied to the CPU once at the end.

    Args:
        scores: torch.Tensor of shape (n_samples,) with decision scores w.x+b.
        y_true: torch.Tensor of shape (n_samples,) with the 0/1 labels.

    Returns:
        torch.Tensor of shape (3,): [accuracy, sensitivity, specificity].
        sen/spe are NaN when the class is absent (0/0), like `compute_metrics`.
    """
    pred = scores > 0
    pos = y_true == 1
    neg = ~pos
    tp = (pred & pos).sum().float()
    tn = (~pred & neg).sum().float()
    n_pos = pos.sum().float()
    n_neg = neg.sum().float()
    acc = (tp + tn) / torch.clamp(n_pos + n_neg, min=1)
    sen = tp / n_pos  # 0/0 -> NaN, same as compute_metrics
    spe = tn / n_neg
    return torch.stack([acc, sen, spe])

class EarlyStopping:
    """
    Early stopping with "restore best weights": watches a validation loss
    during training, remembers the weights of the epoch where that loss was
    lowest, and puts those weights back in the model at the end. The model
    returned is then the BEST one seen during training, not simply the one
    from the last epoch (which may already be overfitting, or sitting on a
    worse point of an oscillation).

    Optionally (`patience`) it also tells the training loop to stop once the
    loss has not improved for `patience` evaluations in a row, saving time.

    Usage (inside a training loop, after each evaluation):
        stopper = EarlyStopping(monitor='val', patience=200)
        ...
        if stopper.step(epoch + 1, val_loss, model):
            break
        ...
        stopper.restore_best(model)

    Args:
        monitor: name of the eval set (a key of `eval_sets` in
            `train_linear_svm`) whose objective loss is watched, e.g. 'val'.
            Never point this at the test set: choosing the epoch by the test
            loss leaks the test set into model selection.
        patience: number of consecutive evaluations without improvement
            after which training stops. None = never stop early, just run all
            epochs and restore the best weights at the end.
        min_delta: minimum decrease of the loss to count as an improvement
            (filters out tiny fluctuations, e.g. from the hinge's kink).
    """

    def __init__(self, monitor='val', patience=None, min_delta=0.0):
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.best_epoch = None
        self.best_state = None
        self.bad_evals = 0
        self.stopped_epoch = None

    def step(self, epoch, loss, model):
        """
        Records the loss of the current evaluation.

        Args:
            epoch: 1-based epoch number the loss refers to.
            loss: monitored loss (Python float) for that epoch.
            model: the model being trained; its weights are copied when the
                loss improves.

        Returns:
            True if training should stop now (patience exhausted), else False.
        """
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.best_epoch = epoch
            self.best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            self.bad_evals = 0
            return False
        self.bad_evals += 1
        if self.patience is not None and self.bad_evals >= self.patience:
            self.stopped_epoch = epoch
            return True
        return False

    def restore_best(self, model):
        """Loads the best weights seen so far back into `model` (no-op if none)."""
        if self.best_state is not None:
            model.load_state_dict(self.best_state)
        return model

def select_best_epoch(fold_histories, key='val_loss'):
    """
    Picks the early-stopping epoch from cross-validation: the epoch where the
    fold-MEAN validation loss is lowest. This is what the final model (refit
    on the full training split, which has no validation set left) uses as
    its stopping point, so the epoch is chosen without ever looking at the
    test set.

    Only epochs where every fold still has a value are considered (with
    `patience`, a fold that stopped early has NaN afterwards), so the choice
    never rests on a subset of the folds.

    Args:
        fold_histories: list of history dicts from `train_linear_svm`, all
            evaluated on the same epoch grid ('eval_epoch').
        key: history key to minimize (default 'val_loss').

    Returns:
        Tuple (best_epoch, best_loss): 1-based epoch number and the mean loss
        there, or (None, nan) if no epoch has values for every fold.
    """
    stacked = np.stack([np.asarray(h[key], dtype=float) for h in fold_histories])
    mean_loss = stacked.mean(axis=0)  # plain mean: NaN wherever any fold is missing
    if np.all(np.isnan(mean_loss)):
        return None, float('nan')
    i = int(np.nanargmin(mean_loss))
    return int(fold_histories[0]['eval_epoch'][i]), float(mean_loss[i])

def train_linear_svm(X, y, C, epochs=3000, lr=0.01, class_weight_balanced=True, history=None,
                     eval_sets=None, eval_every=1, early_stopping=None, restore_epoch=None):
    """
    Trains a `LinearSVM` from scratch via gradient descent on the standard
    soft-margin primal SVM objective:
        loss = 0.5 * ||w||^2 + C * sum(sample_weight * hinge_loss)
    where hinge_loss = max(0, 1 - y_signed * decision_score) and
    y_signed in {-1, +1}. This is the same objective sklearn's
    SVC(kernel='linear') solves via quadratic programming - here it's solved
    instead with an ordinary PyTorch optimizer (Adam), which is what makes
    every piece of it (epochs, learning rate, optimizer choice, class
    weighting) directly tunable, unlike a black-box QP solver.

    Why SUM and not MEAN: with mean(), the hinge term is divided by n, so
    this C would act like sklearn's C / n_samples. With ~500 training windows,
    C=0.001 here would equal sklearn's C=2e-6: the 0.5*||w||^2 term wins, w
    collapses to ~0, and every window gets the same label (sign of the bias).
    That is what produced Sensitivity=1 / Specificity=0 for some patients.
    With sum(), C means exactly what it means in the SciPy/sklearn pipeline,
    so both pipelines can share the same C grid.

    Why a cosine-decayed learning rate: the hinge loss is not differentiable
    at the margin, so with a constant step Adam keeps oscillating around the
    optimum instead of settling. Decaying lr towards ~0 lets it converge.

    Intuition for the two loss terms:
      - 0.5*||w||^2 is the regularizer: it pushes the weights toward zero,
        i.e. toward a wider/simpler margin. This is what `C` trades off
        against.
      - hinge_loss is 0 for a point already correctly classified with
        enough margin (y_signed * score >= 1), and grows linearly with how
        far a point is on the wrong side of the margin otherwise - so only
        "hard" points near/past the boundary contribute gradient.
      - C controls the trade-off: large C = fit the training data harder
        (less regularization, higher risk of overfitting); small C = prefer
        a simpler/wider-margin boundary (more regularization, higher risk of
        underfitting).

    Args:
        X: torch.Tensor of shape (n_samples, n_features), already
            standardized (see `apply_scaler`).
        y: torch.Tensor of shape (n_samples,) with binary labels (0/1).
        C: regularization strength (inverse of how much the margin term is
            allowed to dominate) - see the trade-off explanation above.
        epochs: number of full-batch gradient descent steps to run.
        lr: initial learning rate for Adam (cosine-annealed to lr/1000).
        class_weight_balanced: if True, re-weights the hinge loss so
            positive (seizure) and negative (background) samples contribute
            equally in total, regardless of how imbalanced the class counts
            are (mirrors sklearn's class_weight='balanced'). If False, every
            sample counts equally, which usually biases the model toward
            always predicting the majority class when seizures are rare.
        history: optional dict. If given, the per-epoch 'loss', 'w_norm'
            and 'bias' are appended to it (used by diagnose_svm.py to plot
            convergence). Leave as None during normal training.
        eval_sets: optional dict {name: (X_eval, y_eval)}. If given (requires
            `history`), the model is scored on each set every `eval_every`
            epochs, and history gets 'eval_epoch' (1-based epoch numbers)
            plus '<name>_acc', '<name>_sen', '<name>_spe' (numpy arrays, one
            value per evaluated epoch). E.g. {'train': (Xtr, ytr),
            'val': (Xva, yva)} gives the train/validation score per epoch.
            This only observes the model: training is identical with or
            without it.
        eval_every: evaluate every N epochs (the last epoch is always
            evaluated, so without early stopping the final point equals the
            returned model's score).
        early_stopping: optional `EarlyStopping` instance. Its `monitor` eval
            set's loss is checked at every evaluation; the returned model
            carries the weights of the best epoch, and training ends early if
            its `patience` runs out. The per-epoch history arrays then keep
            their full length (NaN after the stop) so folds stay aligned.
            history gets 'best_epoch' and 'stopped_epoch' (None = ran all).
        restore_epoch: optional 1-based epoch. The model trains for the full
            `epochs` (same learning-rate schedule as the CV models), but the
            weights of this epoch are the ones returned. Used for the final
            refit, with the epoch chosen by CV (`select_best_epoch`), since
            the full training split has no validation set to stop on.

    Returns:
        A trained `LinearSVM` instance (already in `.eval()` mode).
    """
    n_features = X.shape[1]
    model = LinearSVM(n_features).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 1e-3)
    if history is not None:
        for key in ('loss', 'w_norm', 'bias'):
            history.setdefault(key, [])

    y_signed = (y.float() * 2 - 1)

    # our data has more background than seizure windows, so we can optionally re-weight the
    # hinge loss to give equal total weight to each class (mirrors sklearn's class_weight='balanced')
    if class_weight_balanced:
        n_pos = (y == 1).sum().item()
        n_neg = (y == 0).sum().item()
        total = n_pos + n_neg
        w_pos = total / (2.0 * n_pos) if n_pos > 0 else 1.0
        w_neg = total / (2.0 * n_neg) if n_neg > 0 else 1.0
        sample_weight = torch.where(
            y == 1,
            torch.full_like(y_signed, w_pos),
            torch.full_like(y_signed, w_neg),
        )
    else:
        sample_weight = torch.ones_like(y_signed)

    if eval_sets and history is None:
        raise ValueError("eval_sets requires a history dict to store the per-epoch scores in")
    eval_sets = eval_sets or {}
    if early_stopping is not None and early_stopping.monitor not in eval_sets:
        raise ValueError(f"early_stopping monitors '{early_stopping.monitor}', "
                         f"which is not in eval_sets {list(eval_sets)}")
    if early_stopping is not None and restore_epoch is not None:
        raise ValueError("use either early_stopping or restore_epoch, not both")
    eval_epochs = []
    snapshots = {name: [] for name in eval_sets}
    loss_snapshots = {name: [] for name in eval_sets}
    restore_state = None
    stopped = False

    model.train()
    for epoch in range(epochs):
        # https://en.wikipedia.org/wiki/Support_vector_machine#Soft-margin
        optimizer.zero_grad()
        out = model(X)
        hinge = torch.clamp(1 - y_signed * out, min=0)
        # sum(), not mean() - see the docstring: mean() silently rescales C by 1/n
        weighted_hinge = (hinge * sample_weight).sum()
        w = model.linear.weight
        loss = 0.5 * (w ** 2).sum() + C * weighted_hinge
        loss.backward()
        optimizer.step()
        scheduler.step()
        if history is not None:
            history['loss'].append(loss.item())
            history['w_norm'].append(w.detach().norm().item())
            history['bias'].append(model.linear.bias.item())

        if restore_epoch is not None and epoch + 1 == restore_epoch:
            restore_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        # Score the model as it is AFTER this epoch's update
        if eval_sets and ((epoch + 1) % eval_every == 0 or epoch == epochs - 1):
            with torch.no_grad():
                for name, (X_eval, y_eval) in eval_sets.items():
                    snapshots[name].append(_metrics_tensor(model(X_eval), y_eval))
                    loss_snapshots[name].append(
                        _objective_loss(model, X_eval, y_eval, C, class_weight_balanced=class_weight_balanced)
                    )
            eval_epochs.append(epoch + 1)
            if early_stopping is not None and early_stopping.step(
                    epoch + 1, loss_snapshots[early_stopping.monitor][-1], model):
                stopped = True
                break

    # Early stop: pad every per-epoch record to its full planned length with
    # NaN, so histories of folds that stopped at different epochs still stack
    # (plots simply end the line at the stop).
    if stopped:
        if history is not None:
            for key in ('loss', 'w_norm', 'bias'):
                history[key].extend([float('nan')] * (epochs - len(history[key])))
        planned = [e for e in range(1, epochs + 1) if e % eval_every == 0 or e == epochs]
        n_missing = len(planned) - len(eval_epochs)
        nan_row = torch.full((3,), float('nan'), device=DEVICE)
        for name in eval_sets:
            snapshots[name].extend([nan_row] * n_missing)
            loss_snapshots[name].extend([float('nan')] * n_missing)
        eval_epochs = planned

    if eval_sets:
        history['eval_epoch'] = np.array(eval_epochs)
        for name, snaps in snapshots.items():
            values = torch.stack(snaps).cpu().numpy()  # (n_evals, 3) - one sync at the end
            history[f'{name}_acc'] = values[:, 0]
            history[f'{name}_sen'] = values[:, 1]
            history[f'{name}_spe'] = values[:, 2]
            history[f'{name}_loss'] = np.asarray(loss_snapshots[name], dtype=float)

    # Hand back the best weights instead of the last ones
    if early_stopping is not None:
        early_stopping.restore_best(model)
        if history is not None:
            history['best_epoch'] = early_stopping.best_epoch
            history['stopped_epoch'] = early_stopping.stopped_epoch
    elif restore_state is not None:
        model.load_state_dict(restore_state)
        if history is not None:
            history['best_epoch'] = restore_epoch

    model.eval()
    return model

def predict_svm(model, X):
    """
    Predicts binary labels for a batch of (already standardized) samples,
    by thresholding the model's raw decision score at zero: score > 0 is
    predicted as the positive/seizure class, score <= 0 as the negative/
    background class. Uses `torch.no_grad()` since this is inference-only
    and doesn't need gradients.

    Args:
        model: a trained `LinearSVM` (or anything with the same `.forward`
            signature).
        X: torch.Tensor of shape (n_samples, n_features), standardized the
            same way the model was trained (via `apply_scaler`).

    Returns:
        torch.Tensor of shape (n_samples,), dtype long, with 0/1 predictions.
    """
    with torch.no_grad():
        out = model(X)
    return (out > 0).long()


def compute_metrics(y_true, y_pred):
    """
    Computes accuracy, sensitivity, specificity and precision from true vs.
    predicted binary labels (torch replacement for sklearn's accuracy_score/
    recall_score/precision_score, computed here directly from the confusion
    matrix counts).

    Definitions (with 1 = seizure/positive, 0 = background/negative):
      - accuracy: fraction of all predictions that were correct.
      - sensitivity (a.k.a. recall on the positive class): of all the
        actual seizures, what fraction did the model catch? This is
        usually the metric that matters most for seizure detection, since
        missing a seizure (false negative) is worse than a false alarm.
      - specificity (recall on the negative class): of all the actual
        background windows, what fraction did the model correctly leave
        alone? Low specificity means lots of false alarms.
      - precision (a.k.a. positive predictive value): of all the windows
        the model flagged as seizure, what fraction really were seizures?
        TP / (TP + FP). With rare seizures, even a small false-positive
        rate can outnumber the true positives, so precision exposes false
        alarms that a high specificity can hide.

    Args:
        y_true: torch.Tensor of shape (n_samples,) with the ground-truth 0/1
            labels.
        y_pred: torch.Tensor of shape (n_samples,) with the predicted 0/1
            labels (e.g. from `predict_svm`).

    Returns:
        Tuple (acc, sen, spe, pre) of plain Python floats. `sen` is NaN if
        there are no positive samples in y_true (sensitivity undefined),
        `spe` is NaN if there are no negative samples (specificity
        undefined), and `pre` is NaN if the model predicted no positives
        (precision undefined).
    """
    y_true = y_true.long()
    y_pred = y_pred.long()
    tp = ((y_pred == 1) & (y_true == 1)).sum().item()
    tn = ((y_pred == 0) & (y_true == 0)).sum().item()
    fp = ((y_pred == 1) & (y_true == 0)).sum().item()
    fn = ((y_pred == 0) & (y_true == 1)).sum().item()

    acc = (tp + tn) / max(1, (tp + tn + fp + fn))
    sen = tp / (tp + fn) if (tp + fn) > 0 else float('nan')
    spe = tn / (tn + fp) if (tn + fp) > 0 else float('nan')
    pre = tp / (tp + fp) if (tp + fp) > 0 else float('nan')
    return acc, sen, spe, pre

def _mean_over_folds(fold_histories, key):
    """Per-epoch mean of history[key] across CV folds (NaN-aware), or None if no folds."""
    if not fold_histories:
        return None
    stacked = np.stack([np.asarray(h[key], dtype=float) for h in fold_histories])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)  # all-NaN epochs stay NaN
        return np.nanmean(stacked, axis=0)


def plot_epoch_curves(patient_id, C_grid, cv_curves, best_idx, final_hist, out_path, xscale='log',
                      best_epoch=None, zoom=False):
    """
    Saves one 2x3 figure with the score evolution EPOCH BY EPOCH (the
    epoch-wise counterpart of the per-C validation curve).

    Row 1 - cross-validation (mean over folds), one line per C:
      A. validation sensitivity  (the C-selection criterion)
      B. training sensitivity
      C. validation specificity  (a model that calls everything "seizure"
         has sensitivity 1 - specificity shows whether that is happening)
    Row 2:
      D. chosen C: train vs validation, sensitivity (solid) and specificity
         (dashed). The gap between the curves is the over/underfitting
         diagnosis, now seen as training progresses.
      E. primal objective 0.5||w||^2 + C*sum(hinge) of the final model.
      F. final model (refit on the full training split): train vs TEST.
         The test curve is for visualization only - choosing the epoch or C
         by looking at it would leak the test set into model selection.

    Args:
        patient_id: e.g. 'chb01', used in the title.
        C_grid: the candidate C values (same order as cv_curves).
        cv_curves: list (one entry per C) of dicts with 'eval_epoch',
            'train_sen', 'val_sen', 'train_spe', 'val_spe' (fold means), or
            None for a C with no valid fold.
        best_idx: index into C_grid of the chosen C.
        final_hist: history dict of the final refit (from train_linear_svm
            with eval_sets={'train': ..., 'test': ...}).
        out_path: where to save the PNG.
        xscale: 'log' (default - most of the change happens in the first
            tens of epochs) or 'linear'.
        best_epoch: early-stopping epoch chosen by CV (`select_best_epoch`);
            drawn as a vertical dashed line on panels D, E and F. None = no
            early stopping, no line.
        zoom: False (default) = fixed y-axis (scores in [0, 1], loss
            autoscaled), so figures of different models/patients are directly
            comparable. True = each panel's y-axis fitted to its own data
            with a small margin, to see small differences between lines.
    """
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(C_grid)))
    fig, axes = plt.subplots(2, 3, figsize=(19, 10.5))
    fig.suptitle(f'Evolução por época - SVM Linear (PyTorch) - Paciente {patient_id}  '
                 f'(C escolhido = {C_grid[best_idx]})', fontsize=14)

    def zoom_y(ax, margin=0.08):
        """Fit the y-axis to the plotted lines, with `margin` (fraction of the
        data range) of padding above the max and below the min. Works in log
        space when the axis is log-scaled."""
        ys = [np.asarray(line.get_ydata(), dtype=float) for line in ax.get_lines()]
        ys = np.concatenate([y[np.isfinite(y)] for y in ys]) if ys else np.array([])
        is_log = ax.get_yscale() == 'log'
        if is_log:
            ys = ys[ys > 0]
        if ys.size == 0:
            return
        lo, hi = float(ys.min()), float(ys.max())
        if is_log:
            lo, hi = np.log10(lo), np.log10(hi)
        pad = (hi - lo) * margin if hi > lo else 0.01
        lo, hi = lo - pad, hi + pad
        if is_log:
            lo, hi = 10 ** lo, 10 ** hi
        ax.set_ylim(lo, hi)

    def style(ax, title, ylabel, ylim=(-0.03, 1.03)):
        ax.set_title(title, loc='left', fontsize=11)
        ax.set_xlabel('Época')
        ax.set_ylabel(ylabel)
        ax.set_xscale(xscale)
        if zoom:
            zoom_y(ax)
        elif ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, which='major', ls='--', alpha=0.5)

    # --- Row 1: one line per C ---
    panels = [
        (axes[0, 0], 'val_sen', 'A. CV: sensibilidade de validação', 'Sensibilidade (validação)'),
        (axes[0, 1], 'train_sen', 'B. CV: sensibilidade de treino', 'Sensibilidade (treino)'),
        (axes[0, 2], 'val_spe', 'C. CV: especificidade de validação', 'Especificidade (validação)'),
    ]
    for ax, key, title, ylabel in panels:
        for i, (C, curve) in enumerate(zip(C_grid, cv_curves)):
            if curve is None:
                continue
            is_best = i == best_idx
            ax.plot(curve['eval_epoch'], curve[key], color=colors[i],
                    lw=2.6 if is_best else 1.2, alpha=1.0 if is_best else 0.75,
                    zorder=3 if is_best else 2,
                    label=f'C={C}' + ('  ★ escolhido' if is_best else ''))
        style(ax, title, ylabel)
    axes[0, 0].legend(loc='best', fontsize=9)

    # --- D: chosen C, train vs validation ---
    ax = axes[1, 0]
    best = cv_curves[best_idx]
    ep = best['eval_epoch']
    ax.plot(ep, best['train_sen'], color='blue', lw=1.8, label='Sensibilidade - treino')
    ax.plot(ep, best['val_sen'], color='orange', lw=1.8, label='Sensibilidade - validação')
    ax.plot(ep, best['train_spe'], color='blue', lw=1.4, ls='--', label='Especificidade - treino')
    ax.plot(ep, best['val_spe'], color='orange', lw=1.4, ls='--', label='Especificidade - validação')
    style(ax, f'D. CV no C escolhido (C={C_grid[best_idx]}): treino vs validação', 'Score')

    # --- E: train vs validation loss for chosen C (CV fold mean) ---
    ax = axes[1, 1]
    best = cv_curves[best_idx]
    if best is not None and 'train_loss' in best and 'val_loss' in best:
        ep_loss = best['eval_epoch']
        ax.plot(ep_loss, best['train_loss'], color='blue', lw=1.8, label='Loss - treino (CV)')
        ax.plot(ep_loss, best['val_loss'], color='orange', lw=1.8, label='Loss - validação (CV)')
    else:
        loss = np.asarray(final_hist['loss'])
        ax.plot(np.arange(1, len(loss) + 1), loss, color='#444444', lw=1.6, label='Loss - treino (final)')
    ax.set_yscale('log')
    style(ax, f'E. Loss treino vs validação (CV, C={C_grid[best_idx]})', 'Loss', ylim=None)

    # --- F: final model, train vs test ---
    ax = axes[1, 2]
    ep = final_hist['eval_epoch']
    ax.plot(ep, final_hist['train_sen'], color='blue', lw=1.8, label='Sensibilidade - treino')
    ax.plot(ep, final_hist['test_sen'], color='red', lw=1.8, label='Sensibilidade - teste')
    ax.plot(ep, final_hist['train_spe'], color='blue', lw=1.4, ls='--', label='Especificidade - treino')
    ax.plot(ep, final_hist['test_spe'], color='red', lw=1.4, ls='--', label='Especificidade - teste')
    style(ax, 'F. Modelo final: treino vs teste\n(teste só para visualização, não para escolher época/C)', 'Score')

    if best_epoch is not None:
        for ax in (axes[1, 0], axes[1, 1], axes[1, 2]):
            ax.axvline(best_epoch, color='green', ls=':', lw=1.8,
                       label=f'Early stopping (época {best_epoch})')
    for ax in (axes[1, 0], axes[1, 1], axes[1, 2]):
        ax.legend(loc='best', fontsize=9)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

def build_run_folder_name(training_rate, C_grid, epochs, lr, n_splits, seed,
                          early_stopping=False, patience=None,
                          split_mode='chronological', val_rate=None):
    c_start = C_grid[0] if len(C_grid) > 0 else "none"
    c_end = C_grid[-1] if len(C_grid) > 0 else "none"
    es_tag = ""
    if early_stopping:
        es_tag = f"_es{'' if patience is None else f'-p{patience}'}"
    # Chronological runs keep their old folder names; grouped runs use one
    # validation set instead of n_splits folds, so they say that instead.
    split_tag = f"splits{n_splits}" if split_mode == 'chronological' else f"grouped-val{val_rate:g}"
    return (
        f"rate{training_rate}_C{c_start}-{c_end}_nC{len(C_grid)}_"
        f"ep{epochs}_lr{lr}_{split_tag}_seed{seed}{es_tag}"
    )

def train_patient_specific_models(training_rate=0.50, C_grid=(0.001, 0.01, 0.1, 1, 10, 100),
                                   epochs=3000, lr=0.01, n_splits=3, seed=42,
                                   eval_every=1, epoch_xscale='log', epoch_zoom=False,
                                   early_stopping=True, patience=None, min_delta=0.0,
                                   split_mode='grouped', val_rate=1/3):
    """
    End-to-end training pipeline: for every patient with a saved feature
    dataset (X_chbXX.pt / y_chbXX.pt, produced by poincare_features.py or
    label_dataset_v2.py), trains one linear SVM per patient, picks its best
    regularization strength C via cross-validation, evaluates it on held-out
    data, and saves the model, scaler, and diagnostic plots.

    How, per patient:
      1. Split the patient's windows, depending on `split_mode`:
         - 'grouped' (default): whole .edf files are shuffled and dealt into
           train / validation / test (`grouped_split_indices`), with at
           least one seizure file in each set. The "training split" of the
           steps below is train + validation.
         - 'chronological': first `training_rate` fraction of the windows =
           training split, rest = test, NOT shuffled, so the test set is in
           the "future". A patient whose seizures all fall on one side of
           the cut is skipped.
      2. Fit a scaler (`fit_scaler`) on the training split only, and apply
         it to both splits (`apply_scaler`).
      3. For every candidate C in `C_grid`, score it on validation data
         (`train_linear_svm` + `compute_metrics`, scoring = validation
         sensitivity): in 'grouped' mode on the one validation set, in
         'chronological' mode as the mean over `n_splits` folds of the
         training split (`stratified_kfold_indices`). This produces
         one (train_score, val_score) pair per C, which is exactly what
         gets plotted in the "validation curve" - see module docstring
         guidance on reading over/underfitting from it.
         With early stopping, every fold model is returned at its own
         best-validation-loss epoch (`EarlyStopping`), so C is judged on
         early-stopped models, not on whatever the last epoch happened to be.
      4. Pick the C with the best mean validation sensitivity, then retrain
         a fresh model on the FULL training split with that C (the
         cross-validation models themselves are discarded - they only exist
         to pick C). With early stopping, the final model keeps the weights
         of the epoch where the fold-mean validation loss of that C was
         lowest (`select_best_epoch`): the full training split has no
         validation set left, and the test set must not pick the epoch.
      5. Evaluate that final model on the untouched test split
         (`compute_metrics`), and save the model + scaler to
         `models_torch/`, plus the validation-curve plot.
      6. After all patients are processed, saves an aggregate bar chart +
         boxplot comparing sensitivity/specificity/accuracy across every
         patient.

    Args:
        training_rate: share of each patient's data used for training
            (train + validation); the rest is held out as the test set.
            Windows in 'chronological' mode, .edf files in 'grouped' mode.
        C_grid: iterable of candidate regularization strengths to try per
            patient - see `train_linear_svm` for what C controls.
        epochs: number of gradient-descent steps used to train every model
            (both the cross-validation models and the final refit).
        lr: learning rate passed to `train_linear_svm`.
        n_splits: number of cross-validation folds used to score each C
            ('chronological' mode only).
        seed: random seed for the splits (model init is deterministic).
        eval_every: score the models every N epochs for the per-epoch plots
            (1 = every epoch; raise it to speed things up on long runs).
        epoch_xscale: x-axis scale of the per-epoch plots, 'log' or 'linear'.
        epoch_zoom: False (default) = fixed [0, 1] y-axis on the per-epoch
            plots (comparable across models, good for the paper); True = zoom
            each panel's y-axis to its data.
        early_stopping: if True (default), use early stopping on the
            validation loss as described in steps 3-4. False = old behavior,
            every model is the one from the last epoch.
        patience: evaluations without improvement before a CV fold stops
            training. None (default) = always run all epochs and only restore
            the best weights (full curves in the plots).
        min_delta: minimum val-loss decrease that counts as an improvement.
        split_mode: 'grouped' or 'chronological' - see step 1.
        val_rate: 'grouped' mode only: share of the train + validation files
            kept for validation (default 1/3, like one of 3 CV folds).

    Returns:
        None. Side effects: prints per-patient and aggregate metrics to
        stdout; writes `models_torch/svm_linear_<patient>.pt` and
        `models_torch/scaler_<patient>.pt` per patient; writes
        `results/curves_torch/validation_curve_<patient>.png` per patient;
        writes `results/curves_torch/epoch_curve_<patient>.png` (score per
        epoch, see `plot_epoch_curves`) and `epoch_curves_<patient>.npz`
        (the raw per-epoch numbers, to re-plot without retraining) per
        patient; writes `results/svm_linear_performance_torch.png` once at
        the end.
    """
    log_print(f"Iniciando Treinamento Específico por Paciente (Taxa de Treino: {training_rate*100}%)")
    log_print("Modelo: SVM Linear via PyTorch (hinge loss, gradiente descendente)")
    log_print(f"Hiperparâmetros: epochs={epochs}, lr={lr}, C_grid={C_grid}, n_splits={n_splits}, device={DEVICE}")
    if split_mode == 'grouped':
        log_print(f"Divisão: por arquivo .edf (treino/validação/teste, seed={seed}, "
                  f"validação={val_rate:g} do treino), com crises garantidas nos três conjuntos")
    else:
        log_print("Divisão: cronológica por janela (treino = início, teste = fim)")
    if early_stopping:
        log_print(f"Early stopping: monitorando loss de validação (patience={patience}, min_delta={min_delta})")
    else:
        log_print("Early stopping: desativado (modelo da última época)")

    all_accuracies = []
    all_sensitivities = []
    all_specificities = []
    all_precisions = []
    trained_patients = []

    curves_dir = os.path.join(SCRIPT_DIR, 'results', 'curves_torch')
    models_dir = os.path.join(SCRIPT_DIR, 'models_torch')
    features_dir = os.path.join(SCRIPT_DIR, 'poincare_features_data')

    run_folder_name = build_run_folder_name(training_rate, C_grid, epochs, lr, n_splits, seed,
                                            early_stopping=early_stopping, patience=patience,
                                            split_mode=split_mode, val_rate=val_rate)
    run_root = os.path.join(curves_dir, run_folder_name)
    validations_dir = os.path.join(run_root, 'validations')
    epoch_evolution_dir = os.path.join(run_root, 'epoch_evolution')
    results_dir = os.path.join(run_root, 'results')

    os.makedirs(validations_dir, exist_ok=True)
    os.makedirs(epoch_evolution_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    #@TODO fazer um gráfico ao longo das épocas - Feito
    #@TODO verificar se inicilizacao randomica ou nula influencia SVM - convex probelm
    #@TODO pesquisar se outros artigos utilizam os trechos de EEG espalhados
    #@TODO pesquisar se outros artigos também usam apenas 1 segundo de trecho
    #@TODO verificar imagens do EEG e comparar pacientes que deram sens = 1 dos que funcionaram
        # coisas como ordem de grandeza, presença de ruido, altura de picos na hora da crise

    for i in range(1, 25):
        patient_id = f"chb{i:02d}"
        x_path = os.path.join(features_dir, f"X_{patient_id}.pt")
        y_path = os.path.join(features_dir, f"y_{patient_id}.pt")

        if not os.path.exists(x_path) or not os.path.exists(y_path):
            continue

        log_print(f"\n{'-'*40}")
        log_print(f"Processando Paciente: {patient_id}")

        # map_location: poincare_features.py saves these on the GPU when available
        X = torch.load(x_path, map_location=DEVICE).float()
        y = torch.load(y_path, map_location=DEVICE).long()

        if split_mode == 'grouped':
            # 1. Divisão por arquivo .edf: crises garantidas em treino, validação e teste
            groups = load_recording_groups(features_dir, patient_id, y)
            split = grouped_split_indices(y, groups, training_rate=training_rate,
                                          val_rate=val_rate, seed=seed)
            if split is None:
                log_print(f"[AVISO] {patient_id} tem menos de 3 arquivos com crise "
                          f"(1 para cada conjunto). Pulando paciente.")
                continue
            train_idx, val_idx, test_idx, counts = split
            # "Training split" = train + val (the scaler and the final refit use
            # both); the single validation fold is its tail.
            dev_idx = np.concatenate([train_idx, val_idx])
            X_train, y_train = X[dev_idx], y[dev_idx]
            X_test, y_test = X[test_idx], y[test_idx]
            folds = [(np.arange(len(train_idx)), np.arange(len(train_idx), len(dev_idx)))]

            sf, bf = counts['seizure_files'], counts['background_files']
            for name, k, idx in (('treino', 0, train_idx), ('validação', 1, val_idx), ('teste', 2, test_idx)):
                log_print(f"[{patient_id}] {name:9s}: {sf[k]} arquivo(s) com crise + {bf[k]} sem crise | "
                          f"{int(y[idx].sum().item())} janelas de crise de {len(idx)}")
        else:
            # 1. Divisão Cronológica (Sem embaralhamento)
            split_idx = int(len(X) * training_rate)
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]

            if y_train.sum().item() == 0 or y_test.sum().item() == 0:
                log_print(f"[AVISO] {patient_id} sem crises no treino ou teste. Pulando paciente.")
                continue
            if y_train.sum().item() < n_splits:
                # Every CV fold would lack seizures in train or validation -> no C can be scored
                log_print(f"[AVISO] {patient_id} tem menos de {n_splits} janelas de crise no treino. Pulando paciente.")
                continue
            folds = stratified_kfold_indices(y_train, n_splits=n_splits, seed=seed)

        # 2. Padronização
        mean, std = fit_scaler(X_train)
        X_train_scaled = apply_scaler(X_train, mean, std)
        X_test_scaled = apply_scaler(X_test, mean, std)

        # 3. Grid search manual sobre C (validação única ou Stratified K-Fold)
        if split_mode == 'grouped':
            log_print(f"[{patient_id}] Tunando hiperparâmetro C no conjunto de validação (scoring=recall)...")
        else:
            log_print(f"[{patient_id}] Tunando hiperparâmetro C via {n_splits}-fold CV (scoring=recall)...")

        mean_train_scores, mean_test_scores = [], []
        cv_curves = []  # per C: fold-mean score per epoch (for the epoch plot)
        fold_histories_per_C = []  # per C: raw fold histories (to pick the early-stopping epoch)
        for C in C_grid:
            fold_train_scores, fold_val_scores = [], []
            fold_histories = []
            for train_idx, val_idx in folds:
                Xf_train = X_train_scaled[train_idx]
                yf_train = y_train[train_idx]
                Xf_val = X_train_scaled[val_idx]
                yf_val = y_train[val_idx]

                if yf_train.sum().item() == 0 or yf_val.sum().item() == 0:
                    continue

                fold_hist = {}
                stopper = (EarlyStopping(monitor='val', patience=patience, min_delta=min_delta)
                           if early_stopping else None)
                fold_model = train_linear_svm(
                    Xf_train, yf_train, C=C, epochs=epochs, lr=lr, history=fold_hist,
                    eval_sets={'train': (Xf_train, yf_train), 'val': (Xf_val, yf_val)},
                    eval_every=eval_every, early_stopping=stopper,
                )
                fold_histories.append(fold_hist)

                _, train_sen, _, _ = compute_metrics(yf_train, predict_svm(fold_model, Xf_train))
                _, val_sen, _, _ = compute_metrics(yf_val, predict_svm(fold_model, Xf_val))
                fold_train_scores.append(train_sen)
                fold_val_scores.append(val_sen)

            mean_train_scores.append(np.nanmean(fold_train_scores) if fold_train_scores else np.nan)
            mean_test_scores.append(np.nanmean(fold_val_scores) if fold_val_scores else np.nan)
            fold_histories_per_C.append(fold_histories)
            if fold_histories:
                curve = {'eval_epoch': fold_histories[0]['eval_epoch']}
                for key in ('train_sen', 'val_sen', 'train_spe', 'val_spe', 'train_loss', 'val_loss', 'loss'):
                    curve[key] = _mean_over_folds(fold_histories, key)
                cv_curves.append(curve)
            else:
                cv_curves.append(None)

        if np.all(np.isnan(mean_test_scores)):
            log_print(f"[AVISO] {patient_id}: nenhum fold de CV válido para escolher C. Pulando paciente.")
            continue
        best_idx = int(np.nanargmax(mean_test_scores))
        best_C = C_grid[best_idx]

        # Early-stopping epoch for the final model: chosen on the CV
        # validation loss of the chosen C, never on the test set.
        best_epoch = None
        if early_stopping:
            best_epoch, best_val_loss = select_best_epoch(fold_histories_per_C[best_idx])
            if best_epoch is not None:
                log_print(f"[{patient_id}] Early stopping: melhor época = {best_epoch}/{epochs} "
                          f"(loss média de validação CV = {best_val_loss:.4f})")

        # 4. Refit no treino completo com o melhor C
        # The test set is only OBSERVED per epoch (for the plot); it plays no
        # part in training or in choosing C.
        final_hist = {}
        model = train_linear_svm(
            X_train_scaled, y_train, C=best_C, epochs=epochs, lr=lr, history=final_hist,
            eval_sets={'train': (X_train_scaled, y_train), 'test': (X_test_scaled, y_test)},
            eval_every=eval_every, restore_epoch=best_epoch,
        )

        # 5. Avaliação no conjunto de teste (futuro cronológico)

        #@TODO mudar os plots dos gráficos para testar ao fim do treinamento e mostrar testes também
        y_pred = predict_svm(model, X_test_scaled)
        acc, sen, spe, pre = compute_metrics(y_test, y_pred)

        all_accuracies.append(acc)
        all_sensitivities.append(sen)
        all_specificities.append(spe)
        all_precisions.append(pre)
        trained_patients.append(patient_id)

        log_print(f"[{patient_id}] Melhor Parâmetro: C={best_C}")
        log_print(f"[{patient_id}] Sensibilidade: {sen:.4f} | Especificidade: {spe:.4f} | "
                  f"Precisão: {pre:.4f} | Acurácia: {acc:.4f}")

        # Salva os modelos
        torch.save(
            {'state_dict': model.state_dict(), 'n_features': X_train.shape[1], 'best_C': best_C,
             'best_epoch': best_epoch if best_epoch is not None else epochs},
            os.path.join(models_dir, f'svm_linear_{patient_id}.pt')
        )
        torch.save({'mean': mean.cpu(), 'std': std.cpu()}, os.path.join(models_dir, f'scaler_{patient_id}.pt'))

        # 6. PLOT DA CURVA DE VALIDAÇÃO DO PARÂMETRO 'C'
        plt.figure(figsize=(10, 6))
        plt.title(f'Curva de Validação SVM Linear (PyTorch) - Paciente {patient_id}')
        plt.xlabel('Parâmetro C (Regularização)')
        plt.ylabel('Score (Recall/Sensibilidade)')

        plt.semilogx(C_grid, mean_train_scores, label='Score de Treino', color='blue', marker='o')
        val_label = 'Score de Validação' if split_mode == 'grouped' else 'Score de Validação (CV)'
        plt.semilogx(C_grid, mean_test_scores, label=val_label, color='orange', marker='s')

        plt.grid(True, which="both", ls="--", alpha=0.5)
        plt.legend(loc='best')
        plt.tight_layout()

        plt.savefig(os.path.join(validations_dir, f'validation_curve_{patient_id}.png'), dpi=300)
        plt.close()

        # 6b. EVOLUÇÃO DO SCORE POR ÉPOCA
        plot_epoch_curves(
            patient_id, C_grid, cv_curves, best_idx, final_hist,
            os.path.join(epoch_evolution_dir, f'epoch_curve_{patient_id}.png'),
            xscale=epoch_xscale, best_epoch=best_epoch, zoom=epoch_zoom,
        )
        
        # Raw numbers, so the epoch plots can be redrawn/customized without retraining.
        # cv_* arrays have shape (len(C_grid), n_evaluated_epochs); NaN rows = C with no valid fold.
        n_eval = len(final_hist['eval_epoch'])
        def cv_matrix(key, length):
            return np.array([c[key] if c is not None else np.full(length, np.nan) for c in cv_curves])
        np.savez(
            os.path.join(results_dir, f'epoch_curves_{patient_id}.npz'),
            C_grid=np.array(C_grid, dtype=float), best_C=best_C,
            best_epoch=best_epoch if best_epoch is not None else epochs,
            eval_epoch=final_hist['eval_epoch'],
            cv_train_sen=cv_matrix('train_sen', n_eval), cv_val_sen=cv_matrix('val_sen', n_eval),
            cv_train_spe=cv_matrix('train_spe', n_eval), cv_val_spe=cv_matrix('val_spe', n_eval),
            cv_train_loss=cv_matrix('train_loss', n_eval), cv_val_loss=cv_matrix('val_loss', n_eval),
            cv_loss=cv_matrix('loss', epochs),
            final_loss=np.array(final_hist['loss']),
            final_train_sen=final_hist['train_sen'], final_train_spe=final_hist['train_spe'],
            final_test_sen=final_hist['test_sen'], final_test_spe=final_hist['test_spe'],
        )

    # 7. Relatório Final e Gráfico Geral
    if all_accuracies:
        log_print(f"\n{'='*40}")
        log_print("PERFORMANCE GERAL DO SVM LINEAR (PyTorch)")
        log_print(f"{'='*40}")
        log_print(f"Média Sensibilidade: {np.mean(all_sensitivities):.4f}")
        log_print(f"Média Especificidade: {np.mean(all_specificities):.4f}")
        # nanmean: precision is NaN for a patient whose model flagged no test window as seizure
        n_pre_nan = int(np.sum(np.isnan(all_precisions)))
        pre_note = f"  ({n_pre_nan} paciente(s) sem predições positivas excluído(s))" if n_pre_nan else ""
        log_print(f"Média Precisão:      {np.nanmean(all_precisions):.4f}{pre_note}")
        log_print(f"Média Acurácia:      {np.mean(all_accuracies):.4f}")
        log_print(f"{'='*40}")

        log_print("\nGerando gráficos de performance geral...")
        ...
        log_print(f"Gráficos salvos na pasta '{results_dir}'")

        with open(os.path.join(results_dir, 'training_results.txt'), 'w', encoding='utf-8') as f:
            f.write("\n".join(log_lines) + "\n")

        patient_labels = trained_patients
        x = np.arange(len(patient_labels))
        width = 0.2

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))

        ax1.bar(x - 1.5 * width, all_sensitivities, width, label='Sensibilidade', color='#1f77b4')
        ax1.bar(x - 0.5 * width, all_specificities, width, label='Especificidade', color='#ff7f0e')
        ax1.bar(x + 0.5 * width, all_precisions, width, label='Precisão', color='#9467bd')
        ax1.bar(x + 1.5 * width, all_accuracies, width, label='Acurácia', color='#2ca02c')

        ax1.set_ylabel('Score')
        ax1.set_title('Performance SVM Linear (PyTorch) por Paciente')
        ax1.set_xticks(x)
        ax1.set_xticklabels(patient_labels, rotation=45)
        ax1.legend()
        ax1.grid(axis='y', linestyle='--', alpha=0.7)
        ax1.set_ylim([0, 1.05])

        # boxplot does not skip NaN: drop undefined precisions (no positive predictions)
        valid_precisions = [p for p in all_precisions if not np.isnan(p)]
        data = [all_sensitivities, all_specificities, valid_precisions, all_accuracies]
        ax2.boxplot(data, patch_artist=True)
        # Set via set_xticklabels: boxplot's `labels` was renamed `tick_labels` in Matplotlib 3.9
        ax2.set_xticklabels(['Sensibilidade', 'Especificidade', 'Precisão', 'Acurácia'])
        ax2.set_title('Distribuição Geral de Performance')
        ax2.set_ylabel('Score')
        ax2.grid(axis='y', linestyle='--', alpha=0.7)
        ax2.set_ylim([0, 1.05])

        plt.tight_layout()

        plt.savefig(os.path.join(results_dir, 'svm_linear_performance_torch.png'), dpi=300)
        plt.close(fig)
        log_print(f"Gráficos salvos na pasta '{os.path.join(SCRIPT_DIR, 'results')}'")

        with open(os.path.join(results_dir, 'training_results.txt'), 'w', encoding='utf-8') as f:
            f.write("\n".join(log_lines) + "\n")

def parse_args():
    parser = argparse.ArgumentParser(
        description="Treina modelos SVM lineares específicos por paciente sobre features de Poincaré."
    )
    parser.add_argument(
        "--training-rate",
        type=float,
        default=0.50,
        help="Fração cronológica inicial usada para treino (padrão: 0.50).",
    )
    parser.add_argument(
        "--c-grid",
        type=str,
        default="0.001,0.01,0.1,1,10,100",
        help="Valores de C separados por vírgula (padrão: 0.001,0.01,0.1,1,10,100).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3000,
        help="Número de épocas de gradiente descendente (padrão: 3000).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.01,
        help="Taxa de aprendizado inicial do Adam (padrão: 0.01).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=3,
        help="Número de folds na Stratified K-Fold CV (padrão: 3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semente aleatória para divisão dos folds (padrão: 42).",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=1,
        help="Frequência em épocas para registrar métricas nas curvas (padrão: 1).",
    )
    parser.add_argument(
        "--epoch-xscale",
        type=str,
        default="log",
        choices=["log", "linear"],
        help="Escala do eixo X nos gráficos por época: log ou linear (padrão: log).",
    )
    parser.add_argument(
        "--epoch-zoom",
        action="store_true",
        help="Aplica zoom no eixo Y de cada gráfico por época (A-F), ajustado aos dados "
             "com uma pequena margem. Padrão: sem zoom (eixo fixo em [0, 1], comparável entre modelos).",
    )
    parser.add_argument(
        "--no-early-stopping",
        action="store_true",
        help="Desativa o early stopping: usa o modelo da última época.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="Avaliações sem melhora na loss de validação antes de parar um fold de CV "
             "(padrão: nenhuma - treina todas as épocas e restaura os melhores pesos).",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.0,
        help="Queda mínima da loss de validação para contar como melhora (padrão: 0.0).",
    )
    parser.add_argument(
        "--split-mode",
        type=str,
        default="grouped",
        choices=["grouped", "chronological"],
        help="grouped: sorteia arquivos .edf inteiros em treino/validação/teste, com crises "
             "garantidas nos três; chronological: início das janelas = treino, fim = teste "
             "(padrão: grouped).",
    )
    parser.add_argument(
        "--val-rate",
        type=float,
        default=1/3,
        help="Só no modo grouped: fração dos arquivos de treino reservada para validação "
             "(padrão: 1/3).",
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    c_grid = tuple(float(v.strip()) for v in args.c_grid.split(",") if v.strip())
    train_patient_specific_models(
        training_rate=args.training_rate,
        C_grid=c_grid,
        epochs=args.epochs,
        lr=args.lr,
        n_splits=args.n_splits,
        seed=args.seed,
        eval_every=args.eval_every,
        epoch_xscale=args.epoch_xscale,
        epoch_zoom=args.epoch_zoom,
        early_stopping=not args.no_early_stopping,
        patience=args.patience,
        min_delta=args.min_delta,
        split_mode=args.split_mode,
        val_rate=args.val_rate,
    )