import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
import numpy as np 
import os
import logging
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts
import gc
import json
import random
from typing import List
import shutil
import time

from models import DynamicCNN
from losses import supervised_contrastive_loss, ISEBSW, mmdfuse, fully_supervised_contrastive_loss
from datasets import CombinedDataset
from type_defs import DataLoaderSet
from helpers import compute_layer_loss
import objectives
import runlog
import checkpoints
from plotters import plot_examples, EBSW_Plotter, divergence_plots, gap_closed_heatmap, span_accuracy_plot

logger = logging.getLogger(__name__)

def _jsonable(obj):
    """Converts numpy values (and nested containers of them) so they can be written with json."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj

class ClassifierTrainer:
    """
    ClassifierTrainer handles all training, validation, contrastive learning, and evaluation routines for a classification model.

    This class supports:
        - Standard supervised training with flexible data loaders
        - Supervised contrastive learning with temperature optimization
        - Fine-tuning and evaluation workflows
        - Optional integration of a alignment model for feature preprocessing
        - Management of model checkpointing, parameter resets, and optimizer scheduling

    Args:
        classifier (nn.Module): The main classification model.
        alignment_model (nn.Module): Optional alignment model for feature preprocessing or augmentation.
        dataloaders (DataLoaderSet): Named tuple or object containing train, validation, and test DataLoader instances.

    Attributes:
        classifier (nn.Module): The classification model being trained.
        alignment_model (nn.Module): The alignment model for optional preprocessing.
        train_loader (DataLoader): DataLoader for training data.
        val_loader (DataLoader): DataLoader for validation data.
        test_loader (DataLoader): DataLoader for test data.
        proj_head (nn.Module): Projection head for contrastive learning tasks.
    """

    def __init__(self, classifier, alignment_model, dataloaders: DataLoaderSet, lr: float = 1e-2, weight_decay: float = 1e-5):
        # initialize the models used for the trainers
        self.classifier: nn.Module = classifier
        self.alignment_model: nn.Module = alignment_model
        self.lr: float = lr
        self.weight_decay: float = weight_decay

        #
        self.train_loader: DataLoader = dataloaders.train_loader
        self.test_loader: DataLoader= dataloaders.test_loader
        self.val_loader: DataLoader = dataloaders.val_loader

        # in case we need to do contrastive learning, we build out a projection head
        body_output_size: int = self.classifier.get_body_output_size()
        self.proj_head: nn.Module = nn.Sequential(
            nn.Linear(body_output_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )
        self.criterion = nn.CrossEntropyLoss()

        # per-example predictions of the most recent evaluation on target samples (loader order), for paired comparisons
        self.last_eval: dict = {"pred": None, "label": None}

        # per-epoch metrics of the most recent classification_train_loop call
        self.last_history: list = []
        self.last_domain_acc: dict = {"target": None, "source": None}

        # keep BatchNorm running stats fixed even when the body trains (used when the body is unfrozen at a low lr)
        self.keep_batchnorm_eval: bool = False

    def _classification_run(self, optimizer, dataloader, device, target_only=False, train=True, use_alignment=False):
        """
        Run one epoch of training or evaluation on the given dataset.

        Args:
        - model: The neural network model
        - optimizer: The optimizer for the model (used only if train=True)
        - dataloader: DataLoader instance for the dataset
        - target_only: Boolean, if True, only use the samples from the target dataset
        - train: Boolean, if True, run in training mode; if False, run in evaluation mode
        - use_alignment: Boolean, if True, pass source samples through alignment model

        Returns:
        - Average loss for the epoch
        - Accuracy for the epoch (for classification) or None (for contrastive)
        """
        self.classifier.to(device)

        # a frozen body must also keep its BatchNorm running stats fixed, so only train mode when the body is trainable
        if train and not self.classifier.freeze_body:
            self.classifier.train()
            if self.keep_batchnorm_eval:
                for module in self.classifier.modules():
                    if isinstance(module, nn.modules.batchnorm._BatchNorm):
                        module.eval()
        else:
            self.classifier.eval()

        self.alignment_model.to(device)
        self.alignment_model.eval()

        running_loss = 0.0
        correct = 0
        total = 0
        target_correct = 0
        source_correct = 0
        eval_pred, eval_label = [], []

        for target_samples, source_samples, labels in dataloader:
            labels = labels.long()
            target_samples, source_samples, labels = (
                target_samples.to(device),
                source_samples.to(device),
                labels.to(device)
            )

            if train:
                optimizer.zero_grad()

            with torch.set_grad_enabled(train):
                if target_only:
                    outputs = self.classifier(target_samples)[-1]
                    loss = self.criterion(outputs, labels)
                    
                    _, predicted = outputs.max(1)
                    total += labels.size(0)
                    correct += predicted.eq(labels).sum().item()
                    target_correct += predicted.eq(labels).sum().item()
                    if not train:
                        eval_pred.append(predicted.cpu())
                        eval_label.append(labels.cpu())
                
                else:
                    if use_alignment:
                        source_samples = self.alignment_model(source_samples)[-1]
                        source_samples = source_samples.detach()

                    inputs = torch.cat((target_samples, source_samples), 0)

                    outputs = self.classifier(inputs)[-1]
                    loss = self.criterion(outputs, labels.repeat(2))
                    
                    _, predicted = outputs.max(1)
                    total += labels.size(0) * 2
                    correct += predicted.eq(labels.repeat(2)).sum().item()
                    # the batch is the target samples followed by the (mapped) source samples
                    n = labels.size(0)
                    target_correct += predicted[:n].eq(labels).sum().item()
                    source_correct += predicted[n:].eq(labels).sum().item()
            
            if train:
                loss.backward()
                optimizer.step()
            
            running_loss += loss.item()
        
        epoch_loss = running_loss / len(dataloader)
        epoch_accuracy = correct / total

        if eval_pred:
            self.last_eval = {"pred": torch.cat(eval_pred).numpy(), "label": torch.cat(eval_label).numpy()}

        # accuracy per domain of this epoch; the pooled number above is half source when training on both
        n_each = total if target_only else total // 2
        self.last_domain_acc = {
            "target": target_correct / n_each,
            "source": None if target_only else source_correct / n_each,
        }
        
        return epoch_loss, epoch_accuracy
    
    def _contrastive_run(self, dataloader, device, optimizer=None, train=True, temperature=0.1, use_alignment=False):
        """
        Runs a single epoch of supervised contrastive learning, either in training or evaluation mode.

        Args:
            dataloader (DataLoader): DataLoader providing batches of (target_samples, source_samples, labels).
            device (torch.device): Device to perform computation on.
            optimizer (torch.optim.Optimizer, optional): Optimizer for parameter updates (used if train=True).
            train (bool, optional): If True, runs in training mode; otherwise, evaluation mode. Default is True.
            temperature (float, optional): Temperature parameter for the contrastive loss. Default is 0.1.
            use_alignment (bool, optional): If True, processes source samples with the alignment model before contrastive learning. Default is False.

        Returns:
            float: Average contrastive loss over the epoch.
        """
        criterion = fully_supervised_contrastive_loss
        self.classifier.set_freeze_head(True)
        self.classifier.set_freeze_body(False)
        self.classifier.to(device)
        self.proj_head.to(device)

        if train:
            self.classifier.train()
            self.proj_head.train()
        else:
            self.classifier.eval()
            self.proj_head.eval()
        
        running_loss = 0.0

        self.alignment_model.to(device)
        self.alignment_model.eval()
        
        for target_samples, source_samples, labels in dataloader:
            labels = labels.long()
            group_labels = torch.cat([
                torch.zeros(len(target_samples)),
                torch.ones(len(source_samples)),
            ]).long()
            group_labels = group_labels.reshape(1, -1)
            group_labels = group_labels.to(device)
            target_samples, source_samples, labels = (
                target_samples.to(device),
                source_samples.to(device), 
                labels.to(device)
            )
            
            if use_alignment:
                source_samples = self.alignment_model(source_samples)[-1]
                
            if train:
                optimizer.zero_grad()
            
            with torch.set_grad_enabled(train):
                inputs = torch.cat((target_samples, source_samples), 0)
                features = self.classifier(inputs)[-1]
                features = features.reshape(inputs.shape[0], -1)
                projected = self.proj_head(features)
                loss = criterion(projected, labels.repeat(2), group_labels, temperature=temperature)
            
            if train:
                loss.backward()
                optimizer.step()
            
            running_loss += loss.item()
        
        epoch_loss = running_loss / len(dataloader)

        return epoch_loss
    
    def _optimize_temperature(self, temp_range, device, classifier_filename, num_epochs=100):
        """
        Performs a grid search over the provided temperature range to find the optimal temperature for contrastive learning.

        For each temperature, the classifier and projection head parameters are reset, the model is trained, and validation loss is tracked.
        The best model (with lowest validation loss) and corresponding temperature are saved and returned.

        Args:
            temp_range (iterable): Range of temperature values to evaluate.
            device (torch.device): Device to perform training on.
            classifier_filename (str): Path to save the best model weights.
            num_epochs (int, optional): Number of epochs to train for each temperature. Default is 100.

        Returns:
            tuple: (best_temp, best_val_loss) where best_temp is the optimal temperature and best_val_loss is the corresponding validation loss.
        """

        best_temp = None
        best_val_loss = float('inf')
        
        for temp in temp_range:
            logger.info(f"\tStarting temp: {temp}")
            self.classifier.reset_parameters()
            self.reset_parameters(self.proj_head)
            
            optimizer = optim.Adam(
                list(self.classifier.parameters()) + list(self.proj_head.parameters()),
                lr=0.001, 
                weight_decay=1e-5
            )
                        
            for epoch in range(num_epochs):
                train_loss = self._contrastive_run(
                    optimizer=optimizer,
                    dataloader=self.train_loader,
                    device=device,
                    temperature=temp
                )
                
                val_loss = self._contrastive_run(
                    dataloader=self.val_loader,
                    device=device,
                    train=False,
                    temperature=temp
                )
                
                new_best = val_loss < best_val_loss
                runlog.event("contrastive_epoch", epoch=epoch + 1, temperature=temp, train_loss=train_loss, val_loss=val_loss,
                             best_val_loss=min(val_loss, best_val_loss), new_best=new_best)
                logger.info(f"\tContrastive epoch {epoch+1} (temp {temp}): Train- {train_loss:.4f}, Val- {val_loss:.4f}"
                            + (" <- New Best" if new_best else ""))
                if new_best:
                    best_val_loss = val_loss
                    best_temp = temp
                    checkpoints.save(self.classifier, classifier_filename, kind="contrastive_body", epoch=epoch + 1,
                                     val_loss=val_loss, temperature=temp, num_epochs=num_epochs)

        # Fall back if validation loss never improved (e.g. NaN every epoch), so
        # downstream code always has a saved checkpoint and a real temperature to report.
        if best_temp is None:
            logger.warning(
                "\tValidation loss never improved during temperature search (NaN or no data); "
                f"falling back to last temperature tried: {temp_range[-1]}"
            )
            best_temp = temp_range[-1]
            best_val_loss = val_loss
            checkpoints.save(self.classifier, classifier_filename, kind="contrastive_body", fallback=True, temperature=best_temp,
                             num_epochs=num_epochs)

        return best_temp, best_val_loss

    def reset_parameters(self, module):
        """
        Recursively resets the parameters of all submodules within the given module that implement a 'reset_parameters' method.

        Args:
            module (nn.Module): The PyTorch module whose parameters should be reset.
        """

        for m in module.modules():
            if hasattr(m, 'reset_parameters'):
                m.reset_parameters()

    def contrastive_train_loop(self, device, filename, temp_range=[0.05, 0.1, 0.15], num_epochs=100, best_temp=None):
        """
        Performs contrastive pre-training with temperature optimization, then fine-tunes the classifier head for downstream classification.

        Args:
            device (torch.device): Device to perform training on.
            filename (str): Path to save and load the best model weights.
            temp_range (list, optional): List of temperature values to search for contrastive loss. Default is [0.05, 0.1, 0.15].
            num_epochs (int, optional): Number of epochs for each training phase. Default is 100.
            best_temp (float, optional): If provided, skips temperature search and uses this value.

        Returns:
            float: The best temperature value found (or provided) for contrastive training.
        """
        
        # Step 1: Optimize temperature and train body
        if best_temp is None:
            best_temp, best_val_loss = self._optimize_temperature(temp_range, device, filename, num_epochs)
        
            logger.info(f"\tBest temperature: {best_temp:.4f}, Best validation loss: {best_val_loss:.4f}")
        
        # Load the best model
        checkpoints.load(self.classifier, filename)
        
        # Step 2: Freeze body and train head
        self.classifier.set_freeze_head(False)
        self.classifier.set_freeze_body(True)
        
        # Train the head
        head_filename = filename.replace('body', 'full')
        self.classification_train_loop(head_filename, device, num_epochs=num_epochs)
        
        # Optionally, unfreeze everything for potential fine-tuning
        self.classifier.set_freeze_head(False)
        self.classifier.set_freeze_body(False)

        logger.info("Contrastive training and head training completed.")
        return best_temp

    def classification_train_loop(self, classifier_filename, device, num_epochs=100, target_only=False, use_alignment=False, min_delta_se=0.0, body_lr_scale=0.0):
        """
        Trains the classifier using supervised learning, tracks best validation performance, and saves the best model checkpoint.

        Args:
            classifier_filename (str): Path to save the best model weights.
            device (torch.device): Device to perform training on.
            num_epochs (int, optional): Number of training epochs. Default is 100.
            target_only (bool, optional): If True, only target samples are used for training. Default is False.
            use_alignment (bool, optional): If True, processes inputs with the alignment model before classification. Default is False.
            min_delta_se (float, optional): A new best needs val accuracy above the best so far by this many standard errors
                of the accuracy (sqrt(p(1-p)/n_val)), so noise-level gains do not move the checkpoint. Default is 0 (any gain).
            body_lr_scale (float, optional): When the body is trainable, its lr is this fraction of the head's. Default is 0,
                which means every trainable parameter uses the same lr.

        Returns:
            float: Best validation loss achieved during training.
        """

        if body_lr_scale > 0 and not self.classifier.freeze_body:
            body = [p for p in self.classifier.body_parameters() if p.requires_grad]
            head = list(self.classifier.head_parameters())
            param_groups = [{"params": body, "lr": self.lr * body_lr_scale}, {"params": head, "lr": self.lr}]
        else:
            param_groups = self.classifier.parameters()

        optimizer = optim.SGD(param_groups, lr=self.lr, momentum=.9,
                              nesterov=True, weight_decay=self.weight_decay)

        scheduler = CosineAnnealingWarmRestarts(
            optimizer=optimizer,
            T_0=20,
            T_mult=1,
            eta_min=1e-8
        )

        best_val_acc = -1.0
        best_val_loss = 1e7
        self.last_history = []
        n_val = len(self.val_loader.dataset)
        saved_this_fit = False  # a checkpoint left by an earlier run must not stand in for "no epoch improved"

        runlog.event(
            "classifier_fit_start",
            target_only=target_only, use_alignment=use_alignment, num_epochs=num_epochs, lr=self.lr,
            weight_decay=self.weight_decay, body_lr_scale=body_lr_scale, min_delta_se=min_delta_se,
            body_frozen=bool(self.classifier.freeze_body), head_frozen=bool(self.classifier.freeze_head),
            trainable_params=sum(p.numel() for p in self.classifier.parameters() if p.requires_grad),
            n_train_batches=len(self.train_loader), n_val=n_val,
        )

        self.classifier.to(device)
        self.alignment_model.to(device)
        self.alignment_model.eval()

        for epoch in range(num_epochs):
            train_loss, train_acc = self._classification_run(
                optimizer=optimizer,
                dataloader=self.train_loader,
                device=device,
                target_only=target_only,
                train=True,
                use_alignment=use_alignment
            )

            train_domain_acc = dict(self.last_domain_acc)  # the val pass below overwrites it

            current_lr = optimizer.param_groups[-1]['lr']  # the head's lr
            logger.debug(f"Epoch {epoch+1}: Current LR: {current_lr:.2e}")

            scheduler.step() 

            val_loss, val_acc = self._classification_run(
                optimizer=None,
                dataloader=self.val_loader,
                device=device,
                target_only=True,
                train=False,
                use_alignment=use_alignment
            )

            log_message = f"	Epoch {epoch+1}: Train- {train_loss:.4f} {train_acc*100:.2f}, Val- {val_loss:.4f} {val_acc*100:.2f}"
            if train_domain_acc["source"] is not None:
                log_message += f", Train target/source- {train_domain_acc['target']*100:.2f}/{train_domain_acc['source']*100:.2f}"
            self.last_history.append({
                "epoch": epoch + 1, "lr": current_lr,
                "train_loss": train_loss, "train_acc": train_acc,
                "train_target_acc": train_domain_acc["target"], "train_source_acc": train_domain_acc["source"],
                "val_loss": val_loss, "val_acc": val_acc,
            })

            p_best = min(max(best_val_acc, 0.0), 1.0)
            new_best = val_acc > best_val_acc + min_delta_se * (p_best * (1 - p_best) / n_val) ** 0.5
            if new_best:
                log_message += " <- New Best"
                best_val_acc = val_acc
                best_val_loss = val_loss
                saved_this_fit = True
                checkpoints.save(self.classifier, classifier_filename, kind="classifier", epoch=epoch + 1, val_acc=val_acc,
                                 val_loss=val_loss, num_epochs=num_epochs, target_only=target_only, use_alignment=use_alignment)

            logger.info(log_message)
            runlog.event("classifier_epoch", **self.last_history[-1], new_best=new_best, best_val_acc=best_val_acc)

        # Fall back if val_acc never exceeded the initial best (e.g. 0% every epoch),
        # so a checkpoint always exists and downstream load_state_dict doesn't crash.
        if not saved_this_fit:
            logger.warning(
                f"\tValidation accuracy never improved past {best_val_acc*100:.2f}%; "
                "saving final-epoch classifier state as fallback checkpoint."
            )
            checkpoints.save(self.classifier, classifier_filename, kind="classifier", fallback=True, num_epochs=num_epochs,
                             target_only=target_only, use_alignment=use_alignment)

        checkpoints.load(self.classifier, classifier_filename)
        runlog.event("classifier_fit_end", best_val_acc=best_val_acc, best_val_loss=best_val_loss, checkpoint=classifier_filename)

        return best_val_acc

    def evaluate_model(self, device, use_alignment=False, test=False):
        """
        Evaluates the model on the validation or test set.

        Args:
            device: torch.device to evaluate on.
            use_alignment: Whether to use the alignment model for preprocessing.
            test: If True, evaluates on test set; else on validation set.

        Returns:
            loss (float), acc (float): Average loss and accuracy.
        """
        if test:
            loss, acc = self._classification_run(
                optimizer=None,
                dataloader=self.test_loader,
                device=device,
                target_only=True,
                train=False,
                use_alignment=use_alignment
            )
        else:
            loss, acc = self._classification_run(
                optimizer=None,
                dataloader=self.val_loader,
                device=device,
                target_only=True,
                train=False,
                use_alignment=use_alignment
            )
        return loss, acc


class AlignmentTrainer:
    """
    AlignmentTrainer manages the training and evaluation routines for aligning an alignment models's feature representations with those of a classifier model.

    This class is designed for advanced domain adaptation or feature alignment tasks, where the alignment model is trained to transform source samples such that their representations match those of the target samples at specified layers of a fixed classifier. It supports flexible loss selection for the alignment objective and robust training practices, including gradient clipping and NaN/Inf gradient checks.

    Args:
        classifier (nn.Module): The fixed classifier model whose feature representations serve as alignment targets.
        alignment_model (nn.Module): The alignment model to be trained for feature alignment.
        dataloaders (DataLoaderSet): Object containing train, validation, and test DataLoader instances.
        alignment_loss (str): Specifies which loss function to use for alignment ('ebsw' or 'mmdfuse').

    Attributes:
        classifier (nn.Module): The classifier model used for feature extraction and alignment targets.
        alignment_model (nn.Module): The alignment model being trained for alignment.
        train_loader (DataLoader): DataLoader for training data.
        val_loader (DataLoader): DataLoader for validation data.
        test_loader (DataLoader): DataLoader for test data.
        criterion (callable): The loss function used for alignment.
    """
    def __init__(self, classifier, alignment_model, dataloaders: DataLoaderSet, alignment_loss):
        # `alignment_loss` is an objectives.Objective, or the name of a divergence (everything else at its default)
        self.classifier = classifier
        self.alignment_model = alignment_model

        self.train_loader: DataLoader = dataloaders.train_loader
        self.test_loader: DataLoader= dataloaders.test_loader
        self.val_loader: DataLoader = dataloaders.val_loader

        self.objective: objectives.Objective = (
            alignment_loss if isinstance(alignment_loss, objectives.Objective) else objectives.Objective(divergence=alignment_loss)
        )

        # per-epoch losses of the most recent cascade_alignment_train_loop call
        self.last_history: list = []

    def cascade_alignment_train_loop(self, layers, device, alignment_fname, epochs=100, rel_tol=0.0):
        """
        Trains the alignment model to align its feature representations with those of the classifier across specified layers using a cascade alignment strategy.

        For each epoch, the alignment model is optimized to minimize the alignment loss between its outputs (after transforming source samples) and the classifier's outputs on target samples, across the given layers. The best UNet weights (based on validation loss) are saved and restored at the end. Includes gradient clipping and checks for NaN/Inf gradients for stability.

        Args:
            layers (list[int]): Indices of classifier layers to use for alignment loss computation.
            device (torch.device): Device to perform training on.
            alignment_fname (str): Path to save the best alignment model weights.
            epochs (int, optional): Number of training epochs. Default is 100.
            rel_tol (float, optional): A new best must beat the best val loss so far by this fraction, so late-schedule
                changes at the noise level do not count. Default is 0 (any decrease).

        Returns:
            float: The best validation loss achieved during training.
        """
        checkpoints.save(self.alignment_model, alignment_fname, kind="alignment", epoch=0, layers=layers, num_epochs=epochs, untrained=True)
        
        objective = self.objective
        self.alignment_model.to(device)
        self.classifier.to(device)

        # flags must be False so the hooks don't detach activations (the loss needs grads back to the UNet),
        # but the classifier weights themselves are fixed here
        self.classifier.set_freeze_head(False)
        self.classifier.set_freeze_body(False)
        for param in self.classifier.parameters():
            param.requires_grad_(False)
        self.classifier.eval()

        alignment_optimizer = optim.Adam(self.alignment_model.parameters(), lr=3e-4, weight_decay=1e-5)
        alignment_scheduler = CosineAnnealingLR(alignment_optimizer, T_max=epochs, eta_min=1e-6)

        best_val = float('inf')
        max_norm = 1
        alignment_nan = False
        self.last_history = []

        runlog.event(
            "alignment_fit_start",
            layers=layers, epochs=epochs, rel_tol=rel_tol, lr=3e-4, max_grad_norm=max_norm, **objective.describe(),
            n_train_batches=len(self.train_loader), n_val_batches=len(self.val_loader),
            alignment_params=sum(p.numel() for p in self.alignment_model.parameters()),
        )

        for epoch in range(epochs):
            epoch_started = time.time()
            self.alignment_model.train()
            train_loss = 0
            grad_norm_sum, grad_norm_max, n_steps = 0.0, 0.0, 0

            for target_samples, source_samples, labels in self.train_loader:
                labels = labels.long()

                target_samples, source_samples, labels = (
                    target_samples.to(device),
                    source_samples.to(device),
                    labels.to(device),
                )

                alignment_optimizer.zero_grad()

                alignment_output = self.alignment_model(source_samples)[-1]
                with torch.no_grad():
                    target_reps = self.classifier(target_samples)
                source_reps = self.classifier(alignment_output)

                loss = objective(target_reps, source_reps, labels, layers, device)

                # loss += 0.05 * torch.nn.MSELoss()(target_samples, target_reps[-1])

                loss.backward()
                for name, param in self.alignment_model.named_parameters():
                    if param.grad is not None:
                        if torch.isnan(param.grad).any():
                            print(f"NaN detected in gradient of {name}")
                            alignment_nan = True
                            break
                        if torch.isinf(param.grad).any():
                            print(f"Inf detected in gradient of {name}")
                            alignment_nan = True
                            break

                if alignment_nan:
                    break

                grad_norm = float(torch.nn.utils.clip_grad_norm_(self.alignment_model.parameters(), max_norm))
                grad_norm_sum += grad_norm
                grad_norm_max = max(grad_norm_max, grad_norm)
                n_steps += 1

                alignment_optimizer.step()

                train_loss += loss.item()

            train_loss /= len(self.train_loader)

            alignment_scheduler.step()
            if alignment_nan:
                alignment_nan = False
                logger.warning(f"\tAlignment epoch {epoch+1}: NaN/Inf gradient, stopping alignment early")
                runlog.event("alignment_nan", epoch=epoch + 1, best_val_loss=best_val)
                break

            self.alignment_model.eval()
            val_loss = 0

            # the val loss depends on the source partner, the random projections and the UNet noise, so use
            # the same draws every epoch to make the checkpoint selection comparable across epochs
            py_rng_state = random.getstate()
            cuda_devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
            with torch.random.fork_rng(devices=cuda_devices):
                torch.manual_seed(0)
                random.seed(0)

                for target_samples, source_samples, labels in self.val_loader:
                    labels = labels.long()

                    target_samples, source_samples, labels = (
                        target_samples.to(device),
                        source_samples.to(device),
                        labels.to(device),
                    )

                    with torch.no_grad():
                        alignment_output = self.alignment_model(source_samples)[-1]
                        target_reps = self.classifier(target_samples)
                        source_reps = self.classifier(alignment_output)

                        loss = objective(target_reps, source_reps, labels, layers, device)

                    val_loss += loss.item()
            random.setstate(py_rng_state)

            val_loss /= len(self.val_loader)

            gc.collect()
            torch.cuda.empty_cache()
            
            self.last_history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})

            log_message = f"\tAlignment Epoch {epoch+1}: Train- {train_loss}, Val- {val_loss}"
            new_best = val_loss < best_val * (1 - rel_tol)
            if new_best:
                log_message += " <- New Best"
                best_val = val_loss
                checkpoints.save(self.alignment_model, alignment_fname, kind="alignment", epoch=epoch + 1, val_loss=val_loss,
                                 layers=layers, num_epochs=epochs)

            logger.info(log_message)
            runlog.event(
                "alignment_epoch", epoch=epoch + 1, train_loss=train_loss, val_loss=val_loss, new_best=new_best,
                best_val_loss=best_val, lr=alignment_optimizer.param_groups[0]["lr"],
                grad_norm_mean=grad_norm_sum / max(n_steps, 1), grad_norm_max=grad_norm_max,
                seconds=round(time.time() - epoch_started, 2),
            )

        checkpoints.load(self.alignment_model, alignment_fname)
        runlog.event("alignment_fit_end", best_val_loss=best_val, epochs_run=len(self.last_history), checkpoint=alignment_fname)

        return best_val

class FullTrainer:
    def __init__(
        self,
        classifier: nn.Module,
        alignment_model: nn.Module,
        classifier_dataloaders: DataLoaderSet,
        alignment_dataloaders: DataLoaderSet,
        file_folder: str,
        alignment_loss: str,
        classifier_name: str,
        classifier_lr: float = 1e-2,
        classifier_weight_decay: float = 1e-5,
        image_folder: str | None = None,
    ):
        """
        Initializes the FullTrainer, which orchestrates classifier and alignment model training.

        Args:
            classifier (nn.Module): The classification model.
            alignment_model (nn.Module): The model to be aligned (e.g., UNet or other).
            classifier_dataloaders (DataLoaderSet): Dataloaders for classifier training/validation/testing.
            alignment_dataloaders (DataLoaderSet): Dataloaders for alignment training/validation/testing.
            file_folder (str): Path for saving models, arrays and json files.
            image_folder (str, optional): Path for saving plots (pdf). Defaults to file_folder.
            alignment_loss (str): Loss function for alignment model ('ebsw' or 'mmdfuse').
            classifier_name (str): Name identifier for the classifier.
            classifier_lr (float): Learning rate for the classifier's SGD optimizer.
            classifier_weight_decay (float): Weight decay for the classifier's SGD optimizer.
        """
        self.classifier: nn.Module = classifier
        self.alignment_model: nn.Module = alignment_model
        self.objective: objectives.Objective = (
            alignment_loss if isinstance(alignment_loss, objectives.Objective) else objectives.Objective(divergence=alignment_loss)
        )
        self.alignment_loss: str = self.objective.divergence
        self.classifier_dataloaders: DataLoaderSet = classifier_dataloaders
        self.alignment_dataloaders: DataLoaderSet = alignment_dataloaders
        self.file_folder: str = file_folder
        self.image_folder: str = image_folder or file_folder
        self.classifier_name: str = classifier_name
        self.cascade_results: dict = {}

        self.classifier_trainer: ClassifierTrainer = ClassifierTrainer(
            classifier=self.classifier,
            alignment_model=self.alignment_model,
            dataloaders=self.classifier_dataloaders,
            lr=classifier_lr,
            weight_decay=classifier_weight_decay,
        )

        self.alignment_trainer: AlignmentTrainer = AlignmentTrainer(
            classifier=self.classifier,
            alignment_model=self.alignment_model,
            dataloaders=self.alignment_dataloaders,
            alignment_loss=self.objective
        )

    def _measure_divergence(self, ebsw_plotter: EBSW_Plotter, num_layers: int, device, alignment_model=None):
        """
        Layerwise divergence on the pure-class validation batches (class-conditional, like the alignment loss).

        Returns:
            (target_target, target_source): arrays of shape (batches, layers) over layers 0..num_layers-1.
            Target/Target compares two halves of the target batch (the reference floor); Target/Source compares
            the target with the source, aligned if `alignment_model` is given.
        """
        common = dict(
            model=self.classifier,
            dataloader=self.alignment_dataloaders.val_loader,
            layers=[j for j in range(num_layers)],
            device=device,
            alignment_model=alignment_model,
        )

        target_target = ebsw_plotter.run_divergence(self.objective.divergence, target_only=True, **common)
        target_source = ebsw_plotter.run_divergence(self.objective.divergence, target_only=False, **common)

        return target_target, target_source

    def cascading_train_loop(self, classifier_fname, alignment_fname, examples_fname, device, num_epochs=100, patience=2,
                           improvement_se=1.0, alignment_rel_tol=1e-3, body_lr_scale=0.0, max_inner_iterations=None,
                           head_fit_blocks=None):
        if head_fit_blocks is not None and not hasattr(self.classifier, "blocks"):
            raise ValueError("unet.head_fit_blocks needs classifier.split = blocks (a network cut into blocks)")
        num_layers = self.classifier.get_num_layers()
        n_val = len(self.classifier_dataloaders.val_loader.dataset)
        layers = [i for i in range(num_layers)]

        # Save the fixed pre-trained starting point for the classifier
        pretrained_fname = os.path.splitext(classifier_fname)[0] + "-pretrained.pt"
        checkpoints.save(self.classifier, pretrained_fname, kind="cascade_start_classifier")

        # Fixed starting point for the alignment model so every span is trained independently
        initial_alignment_fname = os.path.splitext(alignment_fname)[0] + "-initial.pt"
        checkpoints.save(self.alignment_model, initial_alignment_fname, kind="cascade_initial_unet")

        best_layer_val_acc = -1  # below any accuracy, so the first span is always eligible
        best_layer_val_loss = 1e7
        best_layer_test_acc = 0
        best_layer_test_loss = 1e7
        best_layer = None

        target_target_distances = []
        target_source_distances = []
        classifier_val_accs = []
        classifier_test_accs = []
        span_records = []

        ebsw_plotter: EBSW_Plotter = EBSW_Plotter(
            dataloaders=self.alignment_dataloaders,
            batch_size=self.classifier_dataloaders.train_loader.batch_size
        )

        # Per-example predictions on the target validation / test images, so spans can be compared on the same images
        # (e.g. a paired test) after the run; `eval_samples` holds the image paths in the same order.
        predictions_fname = os.path.join(self.file_folder, f"{self.classifier_name}-predictions.npz")
        predictions = {}
        sample_paths = {
            split: np.array([path for path, _ in loader.dataset.target_samples])
            for split, loader in (("val", self.classifier_dataloaders.val_loader), ("test", self.classifier_dataloaders.test_loader))
        }

        # Accuracy and divergence before any alignment (row 0 of the distance arrays)
        _, pre_alignment_val_acc = self.classifier_trainer.evaluate_model(device=device)
        predictions["val_pre"], predictions["label_val"] = self.classifier_trainer.last_eval["pred"], self.classifier_trainer.last_eval["label"]
        _, pre_alignment_test_acc = self.classifier_trainer.evaluate_model(device=device, test=True)
        predictions["test_pre"], predictions["label_test"] = self.classifier_trainer.last_eval["pred"], self.classifier_trainer.last_eval["label"]

        target_target, target_source = self._measure_divergence(ebsw_plotter, num_layers, device, alignment_model=None)
        target_target_distances.append(target_target)
        target_source_distances.append(target_source)

        runlog.event(
            "cascade_start",
            num_layers=num_layers, num_epochs=num_epochs, patience=patience, improvement_se=improvement_se,
            alignment_rel_tol=alignment_rel_tol, body_lr_scale=body_lr_scale, max_inner_iterations=max_inner_iterations,
            head_fit_blocks=head_fit_blocks, objective=self.objective.describe(),
            n_val=n_val, pre_alignment_val_acc=pre_alignment_val_acc, pre_alignment_test_acc=pre_alignment_test_acc,
            target_target_mean=np.nanmean(target_target, axis=0), target_source_mean=np.nanmean(target_source, axis=0),
        )

        for i in range(1, num_layers + 1):
            layer_set: List[int] = layers[-i:]
            start_layer: int = layer_set[0]
            with runlog.scope(span=start_layer):
                runlog.event("span_start", layers=layer_set)
                logger.info(f"COVERING LAYERS: {layer_set}\n")

                # File os.paths for this span
                working_classifier_fname = os.path.splitext(classifier_fname)[0] + f"-{start_layer}-working.pt"
                working_alignment_fname  = os.path.splitext(alignment_fname)[0]  + f"-{start_layer}-working.pt"
                best_classifier_fname    = os.path.splitext(classifier_fname)[0] + f"-{start_layer}-best.pt"
                best_alignment_fname     = os.path.splitext(alignment_fname)[0]  + f"-{start_layer}-best.pt"
                alignment_layer_examples_fname = os.path.splitext(examples_fname)[0] + f"-{start_layer}.pdf"

                # Reset classifier to fixed pre-trained starting point for this span
                checkpoints.load(self.classifier, pretrained_fname)

                # Reset the alignment model to its initial state for this span
                checkpoints.load(self.alignment_model, initial_alignment_fname)

                best_span_val_acc = 0.0
                iters_without_improvement = 0
                inner_records = []
                promoted = False  # whether this span wrote its own span-best files

                # files left by an earlier run must not be mistaken for this span's results
                for stale in (working_classifier_fname, working_alignment_fname, best_classifier_fname, best_alignment_fname):
                    if os.path.exists(stale):
                        logger.warning(f"Span {start_layer}: removing leftover checkpoint from an earlier run: {stale}")
                        os.remove(stale)

                inner_iter = 0
                while True:
                    logger.info(f"\tSpan {start_layer} | Inner iteration {inner_iter + 1}")
                    runlog.update_scope(inner_iter=inner_iter + 1)

                    # Step 1: Train alignment model (classifier frozen)
                    self.classifier.eval()
                    for param in self.classifier.parameters():
                        param.requires_grad = False

                    with runlog.scope(step="alignment"), runlog.timed("alignment_fit"):
                        self.alignment_trainer.cascade_alignment_train_loop(
                            layers=layer_set,
                            device=device,
                            alignment_fname=working_alignment_fname,
                            epochs=num_epochs,
                            rel_tol=alignment_rel_tol,
                        )
                    alignment_history = list(self.alignment_trainer.last_history)

                    # Load the best alignment weights from this alignment run
                    checkpoints.load(self.alignment_model, working_alignment_fname)

                    # Step 2: Fine-tune the classifier head; the body stays frozen unless body_lr_scale > 0 (then it
                    # trains at that fraction of the lr, with BatchNorm stats kept fixed)
                    self.classifier.train()
                    self.classifier.set_freeze_head(False)
                    self.classifier.trainable_tail = head_fit_blocks  # None: the whole body (when it trains at all)
                    self.classifier.set_freeze_body(body_lr_scale <= 0)
                    self.classifier_trainer.keep_batchnorm_eval = body_lr_scale > 0

                    with runlog.scope(step="head_fit"), runlog.timed("head_fit"):
                        self.classifier_trainer.classification_train_loop(
                            classifier_filename=working_classifier_fname,
                            device=device,
                            num_epochs=num_epochs,
                            use_alignment=True,
                            min_delta_se=improvement_se,
                            body_lr_scale=body_lr_scale,
                        )
                    # Load best classifier weights from this finetuning run
                    checkpoints.load(self.classifier, working_classifier_fname)

                    # Evaluate on validation set
                    val_loss, val_acc = self.classifier_trainer.evaluate_model(device=device)

                    logger.info(f"\tSpan {start_layer} | Iter {inner_iter + 1} | Val acc: {val_acc*100:.2f}%")

                    inner_records.append({
                        "iteration": inner_iter + 1,
                        "val_acc": val_acc,
                        "val_loss": val_loss,
                        "alignment_history": alignment_history,
                        "head_history": list(self.classifier_trainer.last_history),
                    })

                    # an iteration only counts as progress if it clears the sampling noise of the val accuracy
                    span_tol = improvement_se * (best_span_val_acc * (1 - best_span_val_acc) / n_val) ** 0.5
                    improved = val_acc > best_span_val_acc + span_tol
                    previous_best = best_span_val_acc
                    if improved:
                        best_span_val_acc = val_acc
                        iters_without_improvement = 0
                        # Promote working checkpoints to span-best
                        shutil.copy(working_classifier_fname, best_classifier_fname)
                        shutil.copy(working_alignment_fname, best_alignment_fname)
                        promoted = True
                    else:
                        iters_without_improvement += 1

                    # the decision behind the inner loop: why it kept going or stopped
                    runlog.event(
                        "inner_iteration", val_acc=val_acc, val_loss=val_loss, previous_best_val_acc=previous_best,
                        required_gain=span_tol, improved=improved, best_span_val_acc=best_span_val_acc,
                        iters_without_improvement=iters_without_improvement,
                        alignment_best_val_loss=min((h["val_loss"] for h in alignment_history), default=None),
                        alignment_epochs_run=len(alignment_history),
                        head_best_val_acc=max((h["val_acc"] for h in self.classifier_trainer.last_history), default=None),
                        **{f"head_final_{k}": self.classifier_trainer.last_history[-1][k]
                           for k in ("train_target_acc", "train_source_acc")} if self.classifier_trainer.last_history else {},
                    )

                    if max_inner_iterations is not None and inner_iter + 1 >= max_inner_iterations:
                        logger.info(f"	Span {start_layer}: reached the cap of {max_inner_iterations} inner iteration(s).")
                        break

                    # Stop once val acc hasn't beaten the span's best for `patience` iterations in a row
                    if iters_without_improvement >= patience:
                        logger.info(f"\tSpan {start_layer}: no improvement for {patience} iteration(s), stopping inner loop.")
                        break

                    inner_iter += 1

                # Fall back if val acc never exceeded the initial 0.0 (e.g. 0% every inner
                # iteration), so span-best checkpoints always exist before we try to load them.
                if not promoted:
                    logger.warning(
                        f"\tSpan {start_layer}: validation accuracy never improved past "
                        f"{best_span_val_acc*100:.2f}%; promoting last working checkpoint as span-best."
                    )
                    shutil.copy(working_classifier_fname, best_classifier_fname)
                    shutil.copy(working_alignment_fname, best_alignment_fname)

                # Load best span checkpoints before evaluation and divergence measurement
                checkpoints.load(self.classifier, best_classifier_fname)
                checkpoints.load(self.alignment_model, best_alignment_fname)

                # Clean up working and pre-span files
                for f in [working_classifier_fname, working_alignment_fname]:
                    if os.path.exists(f):
                        os.remove(f)

                plot_examples(
                    dataset=self.classifier_dataloaders.val_loader.dataset,
                    alignment_model=self.alignment_model,
                    filename=alignment_layer_examples_fname,
                    device=device
                )

                # Divergence after this span's alignment
                target_target, target_source = self._measure_divergence(
                    ebsw_plotter, num_layers, device, alignment_model=self.alignment_model
                )
                target_target_distances.append(target_target)
                target_source_distances.append(target_source)

                classifier_val_loss, classifier_val_acc = self.classifier_trainer.evaluate_model(device=device)
                classifier_val_accs.append(classifier_val_acc)
                predictions[f"val_span{start_layer}"] = self.classifier_trainer.last_eval["pred"]

                classifier_test_loss, classifier_test_acc = self.classifier_trainer.evaluate_model(device=device, test=True)
                classifier_test_accs.append(classifier_test_acc)
                predictions[f"test_span{start_layer}"] = self.classifier_trainer.last_eval["pred"]

                # rewritten after every span so a crash keeps what has finished
                np.savez(predictions_fname, val_paths=sample_paths["val"], test_paths=sample_paths["test"], **predictions)

                span_records.append({
                    "start_layer": start_layer,
                    "layers": layer_set,
                    "val_acc": classifier_val_acc,
                    "val_loss": classifier_val_loss,
                    "test_acc": classifier_test_acc,
                    "test_loss": classifier_test_loss,
                    "inner_iterations": inner_records,
                    "target_target_mean": np.nanmean(target_target, axis=0),
                    "target_target_std": np.nanstd(target_target, axis=0),
                    "target_source_aligned_mean": np.nanmean(target_source, axis=0),
                    "target_source_aligned_std": np.nanstd(target_source, axis=0),
                })

                # Update global best span
                new_best_span = classifier_val_acc > best_layer_val_acc
                if new_best_span:
                    best_layer_val_acc = classifier_val_acc
                    best_layer_val_loss = classifier_val_loss
                    best_layer_test_acc = classifier_test_acc
                    best_layer_test_loss = classifier_test_loss
                    best_layer = start_layer

                # per-layer divergence is indexed by layer (0 = first block); compare with `cascade_start` for the unaligned values
                runlog.event(
                    "span_end",
                    val_acc=classifier_val_acc, val_loss=classifier_val_loss,
                    test_acc=classifier_test_acc, test_loss=classifier_test_loss,
                    inner_iterations_run=len(inner_records), best_span_val_acc=best_span_val_acc,
                    target_target_mean=span_records[-1]["target_target_mean"],
                    target_source_aligned_mean=span_records[-1]["target_source_aligned_mean"],
                    new_best_span=new_best_span, best_start_layer_so_far=best_layer,
                    pre_alignment_val_acc=pre_alignment_val_acc, **runlog.cuda_memory(),
                )
                logger.info(
                    f"\tSpan {start_layer} done: val {classifier_val_acc*100:.2f}% (before alignment {pre_alignment_val_acc*100:.2f}%), "
                    f"test {classifier_test_acc*100:.2f}%, {len(inner_records)} inner iteration(s)" + (" <- best span so far" if new_best_span else "")
                )

        # --- Post-loop: load globally best span ---
        runlog.event(
            "cascade_end", predictions_file=predictions_fname, best_start_layer=best_layer, best_val_acc=best_layer_val_acc, best_test_acc=best_layer_test_acc,
            span_val_accs={r["start_layer"]: r["val_acc"] for r in span_records},
            span_test_accs={r["start_layer"]: r["test_acc"] for r in span_records},
            pre_alignment_val_acc=pre_alignment_val_acc, pre_alignment_test_acc=pre_alignment_test_acc,
        )
        logger.info(f"Best Performing Layer Set: {best_layer}-{num_layers-1} : {best_layer_test_loss} | {best_layer_test_acc*100:.4f}")
        classifier_best_fname = os.path.splitext(classifier_fname)[0] + f"-{best_layer}-best.pt"
        alignment_best_fname  = os.path.splitext(alignment_fname)[0]  + f"-{best_layer}-best.pt"

        checkpoints.load(self.classifier, classifier_best_fname)
        checkpoints.load(self.alignment_model, alignment_best_fname)

        if os.path.exists(initial_alignment_fname):
            os.remove(initial_alignment_fname)

        # Save arrays, results and plots. Distance arrays have shape (spans + 1, batches, layers); row 0 is
        # before any alignment and row k is after the k-th layer set.
        target_target_distances = np.array(target_target_distances)
        target_source_distances = np.array(target_source_distances)
        classifier_val_accs     = np.array(classifier_val_accs)
        classifier_test_accs    = np.array(classifier_test_accs)

        model_name = self.classifier_name
        np.save(os.path.join(self.file_folder, f"{model_name}-target_target_divergence.npy"), target_target_distances)
        np.save(os.path.join(self.file_folder, f"{model_name}-target_source_divergence.npy"), target_source_distances)
        np.save(os.path.join(self.file_folder, f"{model_name}-classifier_val_accs.npy"),   classifier_val_accs)
        np.save(os.path.join(self.file_folder, f"{model_name}-classifier_test_accs.npy"),  classifier_test_accs)

        self.cascade_results = {
            "classifier": model_name,
            "alignment_loss": self.alignment_loss,
            "num_epochs": num_epochs,
            "patience": patience,
            "improvement_se": improvement_se,
            "alignment_rel_tol": alignment_rel_tol,
            "body_lr_scale": body_lr_scale,
            "max_inner_iterations": max_inner_iterations,
            "measured_layers": layers,
            "best_layer": best_layer,
            "best_val_acc": best_layer_val_acc,
            "best_val_loss": best_layer_val_loss,
            "best_test_acc": best_layer_test_acc,
            "best_test_loss": best_layer_test_loss,
            "pre_alignment": {
                "val_acc": pre_alignment_val_acc,
                "test_acc": pre_alignment_test_acc,
                "target_target_mean": np.nanmean(target_target_distances[0], axis=0),
                "target_source_mean": np.nanmean(target_source_distances[0], axis=0),
            },
            "spans": span_records,
        }
        with open(os.path.join(self.file_folder, f"{model_name}-cascade_results.json"), "w") as f:
            json.dump(_jsonable(self.cascade_results), f, indent=2)

        divergence_plots(
            target_target=target_target_distances,
            target_source=target_source_distances,
            val_acc_values=classifier_val_accs,
            test_acc_values=classifier_test_accs,
            fname=os.path.join(self.image_folder, f"{model_name}-divergence_plots.pdf")
        )

        gap_closed_heatmap(
            target_target=target_target_distances,
            target_source=target_source_distances,
            fname=os.path.join(self.image_folder, f"{model_name}-gap_closed_heatmap.pdf")
        )

        span_accuracy_plot(
            val_acc_values=classifier_val_accs,
            test_acc_values=classifier_test_accs,
            best_index=[r["start_layer"] for r in span_records].index(best_layer),
            reference_accs={
                f"{model_name} before ShiftNet (val)": pre_alignment_val_acc,
                f"{model_name} before ShiftNet (test)": pre_alignment_test_acc,
            },
            fname=os.path.join(self.image_folder, f"{model_name}-span_accuracy.pdf")
        )

class PreloaderTrainer:
    def __init__(self, autoencoder, alignment_model, classifier, cls_dataloaders: DataLoaderSet, align_dataloaders: DataLoaderSet,
                 alignment_loss: str = "ebsw", classifier_lr: float = 1e-2, classifier_weight_decay: float = 1e-5):
        self.autoencoder = autoencoder
        self.classifier = classifier
        self.alignment_model = alignment_model
        self.classifier_lr: float = classifier_lr
        self.classifier_weight_decay: float = classifier_weight_decay

        if alignment_loss == "ebsw":
            self.criterion = ISEBSW
        elif alignment_loss == "mmdfuse":
            self.criterion = mmdfuse
        else:
            raise ValueError(f"Unknown alignment_loss: {alignment_loss}")

        self.train_loader: DataLoader = cls_dataloaders.train_loader
        self.test_loader: DataLoader = cls_dataloaders.test_loader
        self.val_loader: DataLoader = cls_dataloaders.val_loader

        self.align_train_loader: DataLoader = align_dataloaders.train_loader
        self.align_val_loader: DataLoader = align_dataloaders.val_loader
        self.align_test_loader: DataLoader = align_dataloaders.test_loader

        self.alignment_model.apply(self.init_weights)

    def init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def _alignment_run(self, autoencoder, alignment_model, optimizer, dataloader, device, train=True):
        criterion = self.criterion
        alignment_model.to(device)
        autoencoder.to(device)

        if train:
            alignment_model.train()
        else:
            alignment_model.eval()

        autoencoder.eval()
        running_loss = 0.0

        for target_samples, source_samples, _ in dataloader: 
            target_samples, source_samples = target_samples.to(device), source_samples.to(device)

            if train:
                optimizer.zero_grad()

            with torch.set_grad_enabled(train):
                alignment_output = alignment_model(source_samples)[-1]
                target_reps = autoencoder(target_samples)
                source_reps = autoencoder(alignment_output)

            loss = 0

            for i in range(len(target_reps)//2):
                target_reshaped = target_reps[i].view(target_reps[i].size(0), -1)
                source_reshaped = source_reps[i].view(source_reps[i].size(0), -1)
                loss += criterion(target_reshaped, source_reshaped, device=device)

            if train:
                loss.backward()
                optimizer.step()

            running_loss += loss.item()

        epoch_loss = running_loss / len(dataloader)

        return epoch_loss
    
    def _classification_run(self, optimizer, dataloader, device, target_only=False, train=True, use_alignment=False):
        """
        Run one epoch of training or evaluation on the given dataset.
        
        Args:
        - model: The neural network model
        - optimizer: The optimizer for the model (used only if train=True)
        - dataloader: DataLoader instance for the dataset
        - target_only: Boolean, if True, only use the samples from the target dataset
        - train: Boolean, if True, run in training mode; if False, run in evaluation mode
        - use_alignment: Boolean, if True, pass source samples through alignment model 
        
        Returns:
        - Average loss for the epoch
        - Accuracy for the epoch (for classification) or None (for contrastive)
        """

        criterion = nn.CrossEntropyLoss()
        self.classifier.to(device)

        if train:
            self.classifier.train()
        else:
            self.classifier.eval()

        self.alignment_model.to(device)
        self.alignment_model.eval()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        for target_samples, source_samples, labels in dataloader:
            labels = labels.long()
            target_samples, source_samples, labels = (
                target_samples.to(device), 
                source_samples.to(device), 
                labels.to(device)
            )
            
            if train:
                optimizer.zero_grad()
            
            with torch.set_grad_enabled(train):
                if target_only:
                    outputs = self.classifier(target_samples)[-1]
                    loss = criterion(outputs, labels)
                    
                    _, predicted = outputs.max(1)
                    total += labels.size(0)
                    correct += predicted.eq(labels).sum().item()
                
                else:
                    if use_alignment:
                        source_samples = self.alignment_model(source_samples)[-1]
                        source_samples = source_samples.detach()

                    inputs = torch.cat((target_samples, source_samples), 0)

                    outputs = self.classifier(inputs)[-1]
                    loss = criterion(outputs, labels.repeat(2))
                    
                    _, predicted = outputs.max(1)
                    total += labels.size(0) * 2
                    correct += predicted.eq(labels.repeat(2)).sum().item()
            
            if train:
                loss.backward()
                optimizer.step()
            
            running_loss += loss.item()
        
        epoch_loss = running_loss / len(dataloader)
        epoch_accuracy = correct / total
        
        return epoch_loss, epoch_accuracy

    def alignment_preloader_train_loop(self, ae_filename, alignment_filename, device, num_epochs=100, train_both=True):
        if self.autoencoder is None:
            logger.error("No autoencoder found in trainer")
            raise ValueError("No autoencoder found in trainer")

        if train_both:
            if self.alignment_model is None:
                logger.error("No alignment model found in trainer")
                raise ValueError("No alignment model found in trainer")
            
            best_ae_val = float('inf')
            ae_optimizer = optim.Adam(self.autoencoder.parameters(), lr=1e-3, weight_decay=1e-5)

            self.alignment_model.to(device)
            self.autoencoder.to(device)

            for epoch in range(num_epochs):
                self.autoencoder.train()
                for target, source, _ in self.train_loader:
                    ae_optimizer.zero_grad()
                    target = target.to(device)
                    source = source.to(device)
                    combined_input = torch.cat((target, source), dim=0)
                    output = self.autoencoder(combined_input)[-1]
                    loss = nn.MSELoss()(output, combined_input)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.autoencoder.parameters(), 1)
                    ae_optimizer.step()

                self.autoencoder.eval()
                total_loss = 0
                with torch.no_grad():
                    for target, source, _ in self.val_loader:
                        target = target.to(device)
                        source = source.to(device)
                        combined_input = torch.cat((target, source), dim=0)
                        output = self.autoencoder(combined_input)[-1]
                        loss = nn.MSELoss()(output, combined_input)
                        total_loss += loss.item()

                avg_val_loss = total_loss / max(1, len(self.val_loader))
                log_message = f"\tAE Epoch {epoch+1}: {avg_val_loss:.4f}"

                if avg_val_loss < best_ae_val:
                    log_message += " <- New Best"
                    best_ae_val = avg_val_loss
                    torch.save(self.autoencoder.state_dict(), ae_filename)

                logger.info(log_message)

        self.autoencoder.load_state_dict(torch.load(ae_filename, weights_only=True))

        alignment_optimizer = optim.Adam(self.alignment_model.parameters(), lr=3e-4, weight_decay=1e-5)
        best_alignment_val = float('inf')

        self.autoencoder.to(device)
        self.alignment_model.to(device)
        self.autoencoder.eval()
        for epoch in range(num_epochs):
            self.alignment_model.train()
            self._alignment_run(
                autoencoder=self.autoencoder,
                alignment_model=self.alignment_model,
                optimizer=alignment_optimizer,
                dataloader=self.align_train_loader, 
                device=device,
                train=True
            )
            torch.nn.utils.clip_grad_norm_(self.alignment_model.parameters(), 1)
            epoch_loss = self._alignment_run(
                autoencoder=self.autoencoder,
                alignment_model=self.alignment_model,
                optimizer=None,
                dataloader=self.align_val_loader, 
                device=device,
                train=False
            )
            log_message = f"\tAlignment Epoch {epoch+1}: {epoch_loss:.4f}"

            if epoch_loss < best_alignment_val:
                log_message += " <- New Best"
                best_alignment_val = epoch_loss
                torch.save(self.alignment_model.state_dict(), alignment_filename)

            logger.info(log_message)

        self.autoencoder.load_state_dict(torch.load(ae_filename, weights_only=True))
        self.alignment_model.load_state_dict(torch.load(alignment_filename, weights_only=True))


    def classification_train_loop(self, classifier_filename, device, num_epochs=100, target_only=False, use_alignment=False):
        """
        Trains the classifier using supervised learning, tracks best validation performance, and saves the best model checkpoint.

        Args:
            classifier_filename (str): Path to save the best model weights.
            device (torch.device): Device to perform training on.
            num_epochs (int, optional): Number of training epochs. Default is 100.
            target_only (bool, optional): If True, only target samples are used for training. Default is False.
            use_alignment (bool, optional): If True, processes inputs with the alignment model before classification. Default is False.

        Returns:
            float: Best validation loss achieved during training.
        """

        optimizer = optim.SGD(self.classifier.parameters(), lr=self.classifier_lr, momentum=.9,
                              nesterov=True, weight_decay=self.classifier_weight_decay)

        scheduler = CosineAnnealingWarmRestarts(
            optimizer=optimizer,
            T_0=20,
            T_mult=1,
            eta_min=1e-8
        )

        best_val_acc = 0
        best_val_loss = 1e7
        self.last_history = []

        self.classifier.to(device)
        self.alignment_model.to(device)
        self.alignment_model.eval()

        for epoch in range(num_epochs):
            train_loss, train_acc = self._classification_run(
                optimizer=optimizer,
                dataloader=self.train_loader,
                device=device,
                target_only=target_only,
                train=True,
                use_alignment=use_alignment
            )

            current_lr = optimizer.param_groups[0]['lr']
            logger.debug(f"Epoch {epoch+1}: Current LR: {current_lr:.2e}")

            scheduler.step() 

            val_loss, val_acc = self._classification_run(
                optimizer=None,
                dataloader=self.val_loader,
                device=device,
                target_only=True,
                train=False,
                use_alignment=use_alignment
            )

            test_loss, test_acc = self._classification_run(
                optimizer=None,
                dataloader=self.test_loader,
                device=device,
                target_only=True,
                train=False,
                use_alignment=use_alignment
            )

            log_message = f"\tEpoch {epoch+1}: Train- {train_loss:.4f} {train_acc*100:.2f}, Val- {val_loss:.4f} {val_acc*100:.2f}, Test - {test_loss:.4f} {test_acc*100:.2f}"
            self.last_history.append({
                "epoch": epoch + 1, "lr": current_lr,
                "train_loss": train_loss, "train_acc": train_acc,
                "val_loss": val_loss, "val_acc": val_acc,
                "test_loss": test_loss, "test_acc": test_acc,
            })

            if val_acc > best_val_acc:
                log_message += " <- New Best"
                best_val_acc = val_acc
                best_val_loss = val_loss
                torch.save(self.classifier.state_dict(), classifier_filename)

            logger.info(log_message)

        # Fall back if val_acc never exceeded the initial best (e.g. 0% every epoch),
        # so a checkpoint always exists and downstream load_state_dict doesn't crash.
        if not os.path.exists(classifier_filename):
            logger.warning(
                f"\tValidation accuracy never improved past {best_val_acc*100:.2f}%; "
                "saving final-epoch classifier state as fallback checkpoint."
            )
            torch.save(self.classifier.state_dict(), classifier_filename)

        self.classifier.load_state_dict(torch.load(classifier_filename, weights_only=True))

        return best_val_loss

    def evaluate_model(self, device, use_alignment=False, test=False):
        """
        Evaluates the model on the validation or test set.

        Args:
            device: torch.device to evaluate on.
            use_alignment: Whether to use the alignment model for preprocessing.
            test: If True, evaluates on test set; else on validation set.

        Returns:
            loss (float), acc (float): Average loss and accuracy.
        """
        if test:
            loss, acc = self._classification_run(
                optimizer=None,
                dataloader=self.test_loader,
                device=device,
                target_only=True,
                train=False,
                use_alignment=use_alignment
            )
        else:
            loss, acc = self._classification_run(
                optimizer=None,
                dataloader=self.val_loader,
                device=device,
                target_only=True,
                train=False,
                use_alignment=use_alignment
            )
        return loss, acc

          
