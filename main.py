import torch
from torchvision import transforms
from torchvision.models import VGG16_Weights
import numpy as np
import os
from typing import Literal, Callable
import logging
import click
import glob
import json
import random

import datasets
import helpers
import trainer
import transforms as tr
import plotters
import models
import type_defs
import samplers
import estimates
import runlog
import checkpoints

def _seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def _seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

@click.command()
@click.option("--config_fname", help="Config file path for the script (likely in configs folder)")
@click.option("--estimate_out", default=None, help="Only write the GPU memory estimates to this path and exit (no training)")
def main(config_fname, estimate_out):
    DEVICE: Literal["cpu", "cuda"] = "cuda" if torch.cuda.is_available() else "cpu"

    config_yaml = helpers.load_yaml(config_fname)
    CONFIG: type_defs.Config = type_defs.Config(**config_yaml)

    # define constants
    target_dir: str = CONFIG.dataset.target.folder
    source_dir: str = CONFIG.dataset.source.folder

    # domain names
    TARGET: str = CONFIG.dataset.target.name
    SOURCE: str = CONFIG.dataset.source.name

    # data stuff
    BATCH_SIZE: int = CONFIG.dataset.batch_size
    CLASSIFIER_ID: str = CONFIG.classifier.identifier
    
    unet_name = "attention_unet" if CONFIG.unet.attention else "unet"
    CLASSIFIER_ID += f"-{CONFIG.dataset.image_size}-{CONFIG.unet.loss}-{CONFIG.classifier.model}-{unet_name}"

    # data size info
    target_size = len(glob.glob(
        os.path.join(target_dir, "**", "*"),
        recursive=True
    ))

    source_size = len(glob.glob(
        os.path.join(source_dir, "**", "*"),
        recursive=True
    ))

    TARGET_TRAIN_SIZE: int = int(CONFIG.dataset.target.train_pct * target_size)
    SOURCE_TRAIN_SIZE: int = int(CONFIG.dataset.source.train_pct * source_size)

    LOSS: str = CONFIG.unet.loss
    RNG: int = CONFIG.dataset.rng_seed

    # Dataset-family-specific classifier optimizer hyperparameters (per paper Appendix Tables 3/4):
    # MNIST-family ("small") uses a higher lr / lower weight decay than Office-31-family ("large").
    if CONFIG.dataset.image_size == "small":
        CLASSIFIER_LR, CLASSIFIER_WD = 1e-2, 1e-5
    else:
        CLASSIFIER_LR, CLASSIFIER_WD = 1e-4, 1e-2
    TARGET_NUM_CLASSES: int = CONFIG.dataset.target.num_classes
    SOURCE_NUM_CLASSES: int = CONFIG.dataset.source.num_classes

    # folder locations
    MODEL_FOLDER: str = os.path.join(
        CLASSIFIER_ID,
        "models",
    )
    FILE_FOLDER: str = os.path.join(
        CLASSIFIER_ID,
        "files",
    )
    IMAGE_FOLDER: str = os.path.join(
        CLASSIFIER_ID,
        "images",
    )

    log_folder: str = os.path.join(
        CLASSIFIER_ID,
        "logs",
    )

    print(f"Run location: {CLASSIFIER_ID}")
    for folder in [MODEL_FOLDER, FILE_FOLDER, IMAGE_FOLDER, log_folder]:
        os.makedirs(folder, exist_ok=True)

    # enable reproducibility
    _seed_everything(RNG)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # start logging: text log + console, and the structured event stream (see runlog.py)
    level: int = logging.DEBUG if CONFIG.verbose else logging.INFO
    runlog.start(
        run_dir=os.path.join(log_folder, "estimate") if estimate_out else log_folder,  # estimate passes keep out of the real run's stream
        config=CONFIG.model_dump(),
        level=level,
        seeds={"rng_seed": RNG},
        extra_meta={"config_fname": config_fname, "classifier_id": CLASSIFIER_ID},
    )

    logger = logging.getLogger(__name__)
    logger.info(f"DEVICE: {DEVICE}")
    logger.info(f"Classifier ID: {CLASSIFIER_ID}")
    logger.info(f"Target Dataset: {TARGET}")
    logger.info(f"Source Dataset: {SOURCE}\n")

    # dataset creation
    logger.info("CREATING DATASETS")
    logger.info("-----------------")

    if CONFIG.dataset.image_size == "small":
        transform = transforms.Compose([
            transforms.Resize(32),  # Ensure consistency if needed
            tr.EnsureThreeChannelsPIL(),  # Convert to 3 channels
            transforms.ToTensor(),
        ])
    elif CONFIG.dataset.image_size == "large":
        transform = transforms.Compose([
            transforms.Resize(224),  # LargeCustomUNET's latent norm is sized for 224x224 input
            tr.EnsureThreeChannelsPIL(),  # Convert to 3 channels
            transforms.ToTensor(),
        ])

    # augmentation is for the training images only; validation and test (and so the divergence measures) stay plain
    image_px = 32 if CONFIG.dataset.image_size == "small" else 224
    train_transform = transforms.Compose([
        transforms.Resize(image_px),
        *tr.train_augmentations(CONFIG.dataset.augment, TARGET, image_px),
        tr.EnsureThreeChannelsPIL(),
        transforms.ToTensor(),
    ])

    # if the dataset was premade (doesn't need to be generated)
    if os.path.exists(os.path.join(target_dir, "train")):
        target_train_split, target_test_split, target_val_split = helpers.get_splits(
            folder=target_dir
        )

        source_train_split, source_test_split, source_val_split = helpers.get_splits(
            folder=source_dir
        )

        transform = transforms.Compose([
            tr.EnsureThreeChannelsPIL(),
            VGG16_Weights.IMAGENET1K_V1.transforms()
        ])
    
    # if we need to generate the dataset splits
    else:
        target_test_pct = CONFIG.dataset.target.test_pct
        if target_test_pct is None:
            target_test_pct = 1 - CONFIG.dataset.target.train_pct - CONFIG.dataset.target.val_pct

        target_train_split, target_test_split, target_val_split = helpers.build_splits(
            folder=target_dir,
            split_pcts=[
                CONFIG.dataset.target.train_pct,
                CONFIG.dataset.target.val_pct,
                target_test_pct
            ],
            seed=RNG
        )

        # if source holds modified copies of target samples, keep copies of held-out target samples out of source
        exclude_keys = None
        if CONFIG.dataset.paired_source:
            exclude_keys = {helpers.sample_key(f) for f in target_val_split + target_test_split}
            logger.info(f"Excluding {len(exclude_keys)} held-out target samples from the source domain")

        source_train_split, source_test_split, source_val_split = helpers.build_splits(
            folder=source_dir,
            split_pcts=[
                CONFIG.dataset.source.train_pct,
                CONFIG.dataset.source.val_pct,
                1 - CONFIG.dataset.source.train_pct - CONFIG.dataset.source.val_pct
            ],
            seed=RNG,
            exclude_keys=exclude_keys
        )

    train_ds: datasets.CombinedDataset = datasets.CombinedDataset(
        data_folder=target_dir,
        target_split_samples=target_train_split,
        source_split_samples=source_train_split,
        transform=train_transform if not os.path.exists(os.path.join(target_dir, "train")) else transform
    )

    test_ds: datasets.CombinedDataset = datasets.CombinedDataset(
        data_folder=target_dir,
        target_split_samples=target_test_split,
        source_split_samples=source_test_split,
        transform=transform
    )

    val_ds: datasets.CombinedDataset = datasets.CombinedDataset(
        data_folder=target_dir,
        target_split_samples=target_val_split,
        source_split_samples=source_val_split,
        transform=transform
    )

    logger.info(f"\tTrain Dataset - Target: {train_ds.get_target_size()}, Source: {train_ds.get_source_size()}")
    logger.info(f"\tTest Dataset - Target: {test_ds.get_target_size()}, Source: {test_ds.get_source_size()}")
    logger.info(f"\tValidation Dataset - Target: {val_ds.get_target_size()}, Source: {val_ds.get_source_size()}")

    # what each split holds; the fingerprint changes if the files in it change, so two runs can be checked for the same split
    def _split_summary(files):
        return {"n": len(files), "per_class": runlog.class_counts(files), "fingerprint": runlog.paths_fingerprint(files)}

    runlog.event(
        "data_summary",
        target=TARGET, source=SOURCE,
        image_size=CONFIG.dataset.image_size, batch_size=BATCH_SIZE, augment=CONFIG.dataset.augment,
        paired_source=CONFIG.dataset.paired_source,
        splits={
            "train": {"target": _split_summary(target_train_split), "source": _split_summary(source_train_split)},
            "val": {"target": _split_summary(target_val_split), "source": _split_summary(source_val_split)},
            "test": {"target": _split_summary(target_test_split), "source": _split_summary(source_test_split)},
        },
    )

    # every checkpoint saved from here on records these, and loading a finished model checks them against the current run
    RUN_SETTINGS = dict(
        target=TARGET, source=SOURCE, image_size=CONFIG.dataset.image_size, augment=CONFIG.dataset.augment,
        paired_source=CONFIG.dataset.paired_source, batch_size=BATCH_SIZE, rng_seed=RNG,
        classifier_model=CONFIG.classifier.model, num_classes=TARGET_NUM_CLASSES, lr=CLASSIFIER_LR, weight_decay=CLASSIFIER_WD,
        split_fingerprints={
            "train_target": runlog.paths_fingerprint(target_train_split), "train_source": runlog.paths_fingerprint(source_train_split),
            "val_target": runlog.paths_fingerprint(target_val_split), "val_source": runlog.paths_fingerprint(source_val_split),
        },
        alignment_loss=LOSS, unet_attention=CONFIG.unet.attention, unet_base_channels=CONFIG.unet.base_channels,
        unet_noise_channels=CONFIG.unet.noise_channels,
    )
    checkpoints.set_run_meta(**RUN_SETTINGS)
    # fields compared when a finished classifier is loaded instead of trained (the alignment ones do not apply to it)
    CLASSIFIER_CHECK = {k: v for k, v in RUN_SETTINGS.items() if not k.startswith(("unet_", "alignment_"))}

    cls_train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, drop_last=False, pin_memory=True,
        worker_init_fn=_seed_worker
    )

    cls_test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False
    )

    cls_val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False
    )

    cls_dl_set: type_defs.DataLoaderSet = type_defs.DataLoaderSet(
        train_loader=cls_train_loader,
        test_loader=cls_test_loader,
        val_loader=cls_val_loader
    )

    train_sampler = samplers.PureBatchSampler(
        data_source=train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False
    )

    test_sampler = samplers.PureBatchSampler(
        data_source=test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False
    )

    val_sampler = samplers.PureBatchSampler(
        data_source=val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False
    )

    align_train_loader = torch.utils.data.DataLoader(
        train_ds, batch_sampler=train_sampler, num_workers=2, pin_memory=True,
        worker_init_fn=_seed_worker
    )

    align_test_loader = torch.utils.data.DataLoader(
        test_ds, batch_sampler=test_sampler
    )

    align_val_loader = torch.utils.data.DataLoader(
        val_ds, batch_sampler=val_sampler
    )

    align_dl_set: type_defs.DataLoaderSet = type_defs.DataLoaderSet(
        train_loader=align_train_loader,
        test_loader=align_test_loader,
        val_loader=align_val_loader
    )

    for x, _, _ in cls_val_loader:
        INPUT_SHAPE = x.shape
        logger.info(f"Input Shape: {INPUT_SHAPE}")
        break

    # function to build unet with given parameters
    norm_size = INPUT_SHAPE[-1] // 16 # 2**4
    build_unet: Callable = helpers.build_unet(
        size=CONFIG.dataset.image_size,
        attention=CONFIG.unet.attention,
        base_channels=CONFIG.unet.base_channels,
        noise_channels=CONFIG.unet.noise_channels,
        norm_size=norm_size
    )

    logger.info("RUNNING ESTIMATES")
    logger.info("-----------------")
    ESTIMATES = estimates.run_estimates(
        classifier_factory=lambda: models.DynamicResNet(resnet_type=CONFIG.classifier.model, num_classes=TARGET_NUM_CLASSES),
        unet_factory=build_unet,
        proj_head=trainer.ClassifierTrainer(
            classifier=models.DynamicResNet(resnet_type=CONFIG.classifier.model, num_classes=TARGET_NUM_CLASSES),
            alignment_model=build_unet(),
            dataloaders=cls_dl_set,
        ).proj_head,
        sample=x,
        batch_size=BATCH_SIZE,
    )
    with open(estimate_out or f"{FILE_FOLDER}/gpu_estimations.json", "w") as f:
        json.dump(ESTIMATES, f, indent=2)
    if estimate_out:
        runlog.finish("estimates_only")
        return

    init_plots_file: str = f"{IMAGE_FOLDER}/INIT_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pdf"
    plotters.plot_dataset_examples(
        dataset=train_ds,
        filename=init_plots_file,
        device=DEVICE
    )

    logger.info("TRAINING CLASSIFIERS")
    logger.info("--------------------")

    if CONFIG.classifier.train_baseline:
        logger.info("\nTraining Baseline Model")
        baseline_ae_filename = f"{MODEL_FOLDER}/baseline_autoencoder_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pt"
        baseline_unet_filename = f"{MODEL_FOLDER}/baseline_unet_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pt"
        baseline_classifier_filename = f"{MODEL_FOLDER}/baseline_classifier_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pt"

        baseline_autoencoder = models.CustomAutoencoder()
        baseline_unet = build_unet()
        baseline_classifier = models.DynamicResNet(
            resnet_type=CONFIG.classifier.model,
            num_classes=TARGET_NUM_CLASSES,
        )

        baseline_model_trainer = trainer.PreloaderTrainer(
            autoencoder = baseline_autoencoder,
            alignment_model = baseline_unet,
            classifier = baseline_classifier,
            cls_dataloaders = cls_dl_set,
            align_dataloaders=align_dl_set,
            alignment_loss=LOSS,
            classifier_lr=CLASSIFIER_LR,
            classifier_weight_decay=CLASSIFIER_WD
        )

        baseline_model_trainer.alignment_preloader_train_loop(
            ae_filename=baseline_ae_filename,
            alignment_filename=baseline_unet_filename,
            device=DEVICE,
            train_both=True
        )

        baseline_model_trainer.classification_train_loop(
            classifier_filename=baseline_classifier_filename,
            device=DEVICE,
            num_epochs=100,
            use_alignment=True
        )

        _, baseline_acc = baseline_model_trainer.evaluate_model(device=DEVICE, test=True)
        logger.info(baseline_acc)
    
    else:
        logger.info("Skipping baseline model training because `train_baseline` is set to False in the config file.")

    logger.info("\nTraining Base Model")
    base_model_file = f"{MODEL_FOLDER}/base_classifier_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pt"
    _seed_everything(RNG)  # so the base model does not depend on how much RNG earlier steps consumed

    model = helpers.build_classifier(
        model_name=CONFIG.classifier.model,
        num_classes=TARGET_NUM_CLASSES
    )

    unet = build_unet()

    base_model_trainer = trainer.FullTrainer(
        classifier=model,
        alignment_model=unet,
        alignment_loss=LOSS,
        classifier_dataloaders=cls_dl_set,
        alignment_dataloaders=align_dl_set,
        file_folder = FILE_FOLDER,
        image_folder = IMAGE_FOLDER,
        classifier_name="base",
        classifier_lr=CLASSIFIER_LR,
        classifier_weight_decay=CLASSIFIER_WD
    )

    with runlog.scope(role="base", phase="pretrain"):
        if not os.path.exists(base_model_file):
            base_model_trainer.classifier_trainer.classification_train_loop(
                classifier_filename = base_model_file,
                device=DEVICE,
                num_epochs=CONFIG.classifier.mixed_num_epochs,
                target_only=True,
                use_alignment=False
            )
            runlog.event("model_source", source="trained", path=base_model_file, sha256=runlog.file_sha256(base_model_file))
        else:
            logger.warning(f"Loading existing base classifier from {base_model_file} instead of training it")
            checkpoints.load(base_model_trainer.classifier, base_model_file, what="base classifier", strict=CONFIG.classifier.strict_checkpoints,
                             expect={**CLASSIFIER_CHECK, "role": "base", "target_only": True, "num_epochs": CONFIG.classifier.mixed_num_epochs})
            runlog.event("model_source", source="loaded", path=base_model_file, sha256=runlog.file_sha256(base_model_file))

    logger.info("\nTraining Mixed Model")
    mixed_model_file = f"{MODEL_FOLDER}/mixed_classifier_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pt"
    _seed_everything(RNG)

    model = helpers.build_classifier(
        model_name=CONFIG.classifier.model,
        num_classes=TARGET_NUM_CLASSES
    )

    unet = build_unet()

    mixed_model_trainer = trainer.FullTrainer(
        classifier=model,
        alignment_model=unet,
        alignment_loss=LOSS,
        classifier_dataloaders=cls_dl_set,
        alignment_dataloaders=align_dl_set,
        file_folder = FILE_FOLDER,
        image_folder = IMAGE_FOLDER,
        classifier_name="mixed",
        classifier_lr=CLASSIFIER_LR,
        classifier_weight_decay=CLASSIFIER_WD
    )

    with runlog.scope(role="mixed", phase="pretrain"):
        if not os.path.exists(mixed_model_file):
            mixed_model_trainer.classifier_trainer.classification_train_loop(
                classifier_filename = mixed_model_file,
                device=DEVICE,
                num_epochs=CONFIG.classifier.mixed_num_epochs,
                target_only=False,
                use_alignment=False
            )
            runlog.event("model_source", source="trained", path=mixed_model_file, sha256=runlog.file_sha256(mixed_model_file))
        else:
            logger.warning(f"Loading existing mixed classifier from {mixed_model_file} instead of training it")
            checkpoints.load(mixed_model_trainer.classifier, mixed_model_file, what="mixed classifier", strict=CONFIG.classifier.strict_checkpoints,
                             expect={**CLASSIFIER_CHECK, "role": "mixed", "target_only": False, "num_epochs": CONFIG.classifier.mixed_num_epochs})
            runlog.event("model_source", source="loaded", path=mixed_model_file, sha256=runlog.file_sha256(mixed_model_file))

    logger.info("\nTraining Contrastive Model")
    contrast_model_file = f"{MODEL_FOLDER}/contrast_body_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pt"
    contrast_full_model_file = f"{MODEL_FOLDER}/contrast_full_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pt"
    _seed_everything(RNG)

    model = helpers.build_classifier(
        model_name=CONFIG.classifier.model,
        num_classes=TARGET_NUM_CLASSES
    )

    unet = build_unet()

    contrast_model_trainer = trainer.FullTrainer(
        classifier=model,
        alignment_model=unet,
        alignment_loss=LOSS,
        classifier_dataloaders=cls_dl_set,
        alignment_dataloaders=align_dl_set,
        file_folder = FILE_FOLDER,
        image_folder = IMAGE_FOLDER,
        classifier_name="contrast",
        classifier_lr=CLASSIFIER_LR,
        classifier_weight_decay=CLASSIFIER_WD
    )

    best_temp = None
    with runlog.scope(role="contrast", phase="pretrain"):
        if not os.path.exists(contrast_full_model_file):
            best_temp = contrast_model_trainer.classifier_trainer.contrastive_train_loop(
                filename = contrast_model_file,
                device=DEVICE,
                num_epochs=CONFIG.classifier.contrast_num_epochs,
                temp_range=[0.05],
            )
            runlog.event("model_source", source="trained", path=contrast_full_model_file,
                         sha256=runlog.file_sha256(contrast_full_model_file), temperature=best_temp)
        else:
            logger.warning(f"Loading existing contrast classifier from {contrast_full_model_file} instead of training it")
            checkpoints.load(contrast_model_trainer.classifier, contrast_full_model_file, what="contrast classifier", strict=CONFIG.classifier.strict_checkpoints,
                             expect={**CLASSIFIER_CHECK, "role": "contrast", "target_only": False, "num_epochs": CONFIG.classifier.contrast_num_epochs})
            runlog.event("model_source", source="loaded", path=contrast_full_model_file,
                         sha256=runlog.file_sha256(contrast_full_model_file))

    logger.info("\nGetting Model Accuracy")
    base_model_file = f"{MODEL_FOLDER}/base_classifier_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pt"
    mixed_model_file = f"{MODEL_FOLDER}/mixed_classifier_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pt"
    contrast_model_file = f"{MODEL_FOLDER}/contrast_full_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pt"

    if CONFIG.classifier.train_baseline:
        logger.info(f"Baseline Model Accuracy: {round(baseline_acc*100, 2)}%")

    _, base_acc = base_model_trainer.classifier_trainer.evaluate_model(DEVICE, use_alignment=False, test=True)
    logger.info(f"Base Model Accuracy: {round(base_acc*100, 2)}%")

    _, mixed_acc = mixed_model_trainer.classifier_trainer.evaluate_model(DEVICE, use_alignment=False, test=True)
    logger.info(f"Mixed Model Accuracy: {round(mixed_acc*100, 2)}%")

    _, contrast_acc = contrast_model_trainer.classifier_trainer.evaluate_model(DEVICE, use_alignment=False, test=True)
    logger.info(f"Contrastive Model Accuracy: {round(contrast_acc*100, 2)}%")

    pre_shiftnet_test_accs = {"base": base_acc, "mixed": mixed_acc, "contrast": contrast_acc}
    runlog.event("test_accuracy", stage="before_shiftnet", **pre_shiftnet_test_accs)

    logger.info("\nGenerating TSNE Plot")
    tsne_plot_file: str = f"{IMAGE_FOLDER}/TSNE_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pdf"

    model_set = type_defs.ModelSet(
        base=base_model_trainer.classifier,
        mixed=mixed_model_trainer.classifier,
        contrast=contrast_model_trainer.classifier
    )

    accuracies = type_defs.ModelSet(
        base=base_acc,
        mixed=mixed_acc,
        contrast=contrast_acc
    )
    if TARGET_NUM_CLASSES == 10 and SOURCE_NUM_CLASSES == 10: 
        tsne_plotter = plotters.TSNE_Plotter(
            dataloaders=cls_dl_set,
            embed_size=model.get_body_output_size(),
            bs=BATCH_SIZE
        )

        tsne_plotter.plot_tsne(
            models=model_set,
            accuracies=accuracies,
            device=DEVICE,
            filename=tsne_plot_file,
            base=TARGET,
            aux=SOURCE
        )

    logger.info("\nGenerating Energy-Based Wasserstein Distance Plot")
    ebsw_plot_file = f"{IMAGE_FOLDER}/DIV_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pdf"

    # pure-class batches, so the divergence is class-conditional like the alignment loss
    ebsw_plotter = plotters.EBSW_Plotter(
        dataloaders=align_dl_set,
        batch_size=BATCH_SIZE
    )
    num_layers = base_model_trainer.classifier.get_num_layers()

    ebsw_plotter.plot_ebsw(
        models=model_set,
        layers=[i for i in range(num_layers)],
        device=DEVICE,
        filename=ebsw_plot_file,
        num_projections=256,
        loss=LOSS
    )

    logger.info("\nSTARTING UNET/CLASSIFER TRAIN CYCLES\n------------------------------------")

    logger.info("Training UNET/Classifier for Mixed Model")
    mixed_unet_final_fname = f"{MODEL_FOLDER}/mixed_unet_FINAL_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pt"
    mixed_classifier_final_fname = f"{MODEL_FOLDER}/mixed_classifier_FINAL_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pt"
    mixed_examples_final_fname = f"{IMAGE_FOLDER}/mixed_examples_FINAL_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pt"

    with runlog.scope(role="mixed", phase="cascade"):
        mixed_model_trainer.cascading_train_loop(
            alignment_fname=mixed_unet_final_fname,
            classifier_fname=mixed_classifier_final_fname,
            examples_fname=mixed_examples_final_fname,
            device=DEVICE,
            num_epochs=CONFIG.unet.num_epochs,
            patience=CONFIG.unet.patience,
            improvement_se=CONFIG.unet.improvement_se,
            alignment_rel_tol=CONFIG.unet.alignment_rel_tol,
            body_lr_scale=CONFIG.unet.body_lr_scale,
            max_inner_iterations=CONFIG.unet.max_inner_iterations,
        )

    logger.info("Training UNET/Classifier for Contrast Model")
    contrast_unet_final_fname = f"{MODEL_FOLDER}/contrast_unet_FINAL_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pt"
    contrast_classifier_final_fname = f"{MODEL_FOLDER}/contrast_classifier_FINAL_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pt"
    contrast_examples_final_fname = f"{IMAGE_FOLDER}/contrast_examples_FINAL_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pt"

    with runlog.scope(role="contrast", phase="cascade"):
        contrast_model_trainer.cascading_train_loop(
            alignment_fname=contrast_unet_final_fname,
            classifier_fname=contrast_classifier_final_fname,
            examples_fname=contrast_examples_final_fname,
            device=DEVICE,
            num_epochs=CONFIG.unet.num_epochs,
            patience=CONFIG.unet.patience,
            improvement_se=CONFIG.unet.improvement_se,
            alignment_rel_tol=CONFIG.unet.alignment_rel_tol,
            body_lr_scale=CONFIG.unet.body_lr_scale,
            max_inner_iterations=CONFIG.unet.max_inner_iterations,
        )

    logger.info("\nGetting Model Accuracy With UNET Models")

    if CONFIG.classifier.train_baseline:
        logger.info(f"Baseline Model Accuracy: {round(baseline_acc*100, 2)}%")

    _, base_acc = base_model_trainer.classifier_trainer.evaluate_model(DEVICE, use_alignment=False, test=True)
    logger.info(f"Base Model Accuracy w/ UNET: {round(base_acc*100, 2)}%")

    _, mixed_acc = mixed_model_trainer.classifier_trainer.evaluate_model(DEVICE, use_alignment=False, test=True)
    logger.info(f"Mixed Model Accuracy w/ UNET: {round(mixed_acc*100, 2)}%")

    _, contrast_acc = contrast_model_trainer.classifier_trainer.evaluate_model(DEVICE, use_alignment=False, test=True)
    logger.info(f"Contrastive Model Accuracy w/ UNET: {round(contrast_acc*100, 2)}%")
    runlog.event("test_accuracy", stage="after_shiftnet", base=base_acc, mixed=mixed_acc, contrast=contrast_acc)

    logger.info("Generating Image Example Plots")
    mixed_example_file = f"{IMAGE_FOLDER}/mixed_examples_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pdf"
    contrast_example_file = f"{IMAGE_FOLDER}/contrast_examples_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pdf"

    plotters.plot_examples(
        dataset=train_ds,
        alignment_model=mixed_model_trainer.alignment_model,
        filename=mixed_example_file,
        device=DEVICE
    )

    plotters.plot_examples(
        dataset=train_ds,
        alignment_model=contrast_model_trainer.alignment_model,
        filename=contrast_example_file,
        device=DEVICE
    )

    logger.info("Generating Alignment Shift Plots")
    for name, model_trainer in (("mixed", mixed_model_trainer), ("contrast", contrast_model_trainer)):
        plotters.plot_alignment_shift(
            dataset=val_ds,
            alignment_model=model_trainer.alignment_model,
            classifier=model_trainer.classifier,
            filename=f"{IMAGE_FOLDER}/{name}_shift_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pdf",
            device=DEVICE
        )

    logger.info("\nGenerating TSNE w/ UNET Plot")
    tsne_plot_file = f"{IMAGE_FOLDER}/TSNE_UNET_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pdf"

    model_set = type_defs.ModelSet(
        base=base_model_trainer.classifier,
        mixed=mixed_model_trainer.classifier,
        contrast=contrast_model_trainer.classifier
    )

    accuracies = type_defs.ModelSet(
        base=base_acc,
        mixed=mixed_acc,
        contrast=contrast_acc
    )

    alignment_models = type_defs.ModelSet(
        base=None,
        mixed=mixed_model_trainer.alignment_model,
        contrast=contrast_model_trainer.alignment_model
    )
    if TARGET_NUM_CLASSES == 10 and SOURCE_NUM_CLASSES == 10:
        tsne_plotter = plotters.TSNE_Plotter(
            dataloaders=cls_dl_set,
            embed_size=model.get_body_output_size(),
            bs=BATCH_SIZE
        )

        tsne_plotter.plot_tsne(
            models=model_set,
            unet_models=alignment_models,
            accuracies=accuracies,
            device=DEVICE,
            filename=tsne_plot_file,
            base=TARGET,
            aux=SOURCE
        )

    logger.info("Generating Energy-Based Wasserstein Distance Plot")
    ebsw_plot_file = f"{IMAGE_FOLDER}/DIV_UNET_{TARGET}={TARGET_TRAIN_SIZE}+{SOURCE}={SOURCE_TRAIN_SIZE}.pdf"

    ebsw_plotter = plotters.EBSW_Plotter(
        dataloaders=align_dl_set,
        batch_size=BATCH_SIZE
    )
    num_layers = base_model_trainer.classifier.get_num_layers()

    ebsw_plotter.plot_ebsw(
        models=model_set,
        alignment_models=alignment_models,
        layers=[i for i in range(num_layers)],
        device=DEVICE,
        filename=ebsw_plot_file,
        num_projections=256,
        loss=LOSS
    )

    # everything needed to rebuild the summary plots offline
    results = {
        "classifier_id": CLASSIFIER_ID,
        "config": CONFIG.model_dump(),
        "split_sizes": {
            "train": {"target": train_ds.get_target_size(), "source": train_ds.get_source_size()},
            "val": {"target": val_ds.get_target_size(), "source": val_ds.get_source_size()},
            "test": {"target": test_ds.get_target_size(), "source": test_ds.get_source_size()},
        },
        "contrast_temperature": best_temp,
        "test_acc_before_shiftnet": pre_shiftnet_test_accs,
        "test_acc_after_shiftnet": {"base": base_acc, "mixed": mixed_acc, "contrast": contrast_acc},
        "cascade": {
            "mixed": mixed_model_trainer.cascade_results,
            "contrast": contrast_model_trainer.cascade_results,
        },
    }
    if CONFIG.classifier.train_baseline:
        results["test_acc_autoencoder_baseline"] = baseline_acc

    with open(os.path.join(FILE_FOLDER, "results.json"), "w") as f:
        json.dump(trainer._jsonable(results), f, indent=2)

    logger.info(f"Finished {CLASSIFIER_ID} Dataset")
    runlog.finish("completed")

if __name__=="__main__":
    main()
