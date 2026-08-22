import torch
import numpy as np


class EarlyStopping:
    """Early stops the training if validation score doesn't improve after a given patience."""

    def __init__(self, save_path, patience=10, verbose=False, delta=0.0, mode='max'):
        self.save_path = save_path
        self.patience = patience
        self.verbose = verbose
        self.delta = delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

        if mode == 'min':
            self.val_score_min = np.Inf
        else:
            self.val_score_max = -np.Inf

    def __call__(self, score, model):
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(score, model)
        else:
            if self.mode == 'max':
                if score < self.best_score + self.delta:
                    self.counter += 1
                    if self.verbose:
                        print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
                    if self.counter >= self.patience:
                        self.early_stop = True
                else:
                    self.best_score = score
                    self.save_checkpoint(score, model)
                    self.counter = 0
            else:  # min
                if score > self.best_score - self.delta:
                    self.counter += 1
                    if self.verbose:
                        print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
                    if self.counter >= self.patience:
                        self.early_stop = True
                else:
                    self.best_score = score
                    self.save_checkpoint(score, model)
                    self.counter = 0

    def save_checkpoint(self, score, model):
        if self.verbose:
            print(f'Score improved ({self.best_score:.6f}). Saving model to {self.save_path}')
        torch.save(model.state_dict(), self.save_path)