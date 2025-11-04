import os
import torch
import argparse
import timm
from torchvision import transforms
from slideflow.model.extractors._factory_torch import TorchFeatureExtractor
from sklearn.model_selection import GroupKFold, StratifiedKFold
from slideflow.model.extractors import register_torch
import slideflow as sf
import pandas as pd
from typing import Optional
import warnings
import shutil
import numpy as np
import random
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

warnings.filterwarnings("ignore", message="Importing from timm.models.helpers is deprecated")
warnings.filterwarnings("ignore", message="Importing from timm.models.layers is deprecated")

def main():
    # Parse command-line arguments for extractor and model
    parser = argparse.ArgumentParser(description="Train MIL Model with SlideFlow")
    parser.add_argument("--extractor", default="conch1", help="Feature extractor name")
    parser.add_argument("--model", default="clam_sb", help="MIL model configuration")
    parser.add_argument("--primary_metastasis", default="primary", help="Primary or metastasis samples")
    args = parser.parse_args()

    extractor = args.extractor
    model = args.model
    primary_metastasis = args.primary_metastasis

    script_dir = os.path.dirname(os.path.abspath(__file__))
    root = os.path.join(script_dir, '..', 'data', f'{primary_metastasis}_20x_tumor_only')
    root = os.path.normpath(root)

    # Load/Create a SlideFlow project
    try:
        P = sf.create_project(
            root = root,
            annotations = os.path.join(root, 'annotations.csv'),
            slides = os.path.join(root, 'ndpi'),
            tfrecords = os.path.join(root, 'tfrecords'),
        )
    except Exception as e:
        print(f"Project already exists, skipping creation: {e}")
    P = sf.load_project(root)

    from slideflow.mil import mil_config, train_mil

    # Open annotations file 
    annotation = pd.read_csv(os.path.join(root, 'annotations.csv'))

    # Configure the dataset
    dataset = sf.Dataset(
        annotations=os.path.join(root, 'annotations.csv'),
        slides=os.path.join(root, 'ndpi'),
        tfrecords=os.path.join(root, 'tfrecords'),
        tile_px=224,  # depends on feature extractor
        tile_um=103,  # depends on feature extractor
    )

    # Retrieve metadata (annotations) and group information
    annotations = dataset.annotations
    groups = annotations['hospital'].values

    # Outer cross-validation configuration: hospital-based GroupKFold (11 folds)
    k = 11
    group_kfold = GroupKFold(n_splits=k)

    # Initial MIL configuration (will be updated later with inner fold results)
    config = mil_config(
        model=model,
        lr=1e-4,
        batch_size=32,
        epochs=10,
    )

    # Begin outer cross-validation loop
    for i, (train_idx, val_idx) in enumerate(group_kfold.split(annotations, groups=groups)):
        train_hospitals = annotations.iloc[train_idx]['hospital'].unique().tolist()
        train_hospitals = [str(h) for h in train_hospitals]

        val_hospitals = annotations.iloc[val_idx]['hospital'].unique().tolist()
        val_hospitals = [str(h) for h in val_hospitals]

        # Filter slides for training based on hospital
        train_slides = annotations[annotations['hospital'].isin(train_hospitals)]

        # Create datasets for training and validation based on hospital filters
        train_dataset = P.dataset(tile_px=224, tile_um=103, filters={'hospital': train_hospitals})
        val_dataset = P.dataset(tile_px=224, tile_um=103, filters={'hospital': val_hospitals})

        print(f"Training Fold {i+1}/{k}")
        # make outdir inside current dir
        outdir = os.path.join(root, f'{extractor}/{model}/outer_fold{i+1}')
        if not os.path.exists(outdir):
            os.makedirs(outdir)

        # check if outer fold is processed already by checking if the outdir exists
        outdir_predictions = os.path.join(outdir, f'00001-{model}/predictions.parquet')
        if os.path.exists(outdir_predictions):
            print(f"Outer fold {i+1} already processed, skipping...")
            continue

        else: 
            print(f"Outer fold {i+1} not processed yet, continuing...")

        # Inner cross-validation: random stratified KFold (5 folds)
        kfold_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        for j, (train_idx_inner, val_idx_inner) in enumerate(kfold_inner.split(train_slides, train_slides['orr'])):
            train_slides_inner = train_slides.iloc[train_idx_inner]['slide'].unique().tolist()
            train_slides_inner = [str(s) for s in train_slides_inner]

            val_slides_inner = train_slides.iloc[val_idx_inner]['slide'].unique().tolist()
            val_slides_inner = [str(s) for s in val_slides_inner]

            # Create inner datasets based on slide filters
            train_dataset_inner = P.dataset(tile_px=224, tile_um=103, filters={'slide': train_slides_inner})
            val_dataset_inner = P.dataset(tile_px=224, tile_um=103, filters={'slide': val_slides_inner})

            print(f"# train_dataset_inner slides: {len(train_dataset_inner.slides())}")
            print(f"# val_dataset_inner slides: {len(val_dataset_inner.slides())}")

            print(train_dataset_inner.filtered_annotations['orr'].value_counts(normalize=True))
            print(val_dataset_inner.filtered_annotations['orr'].value_counts(normalize=True))

            inner_outdir = os.path.join(outdir, f'inner_fold{j+1}')
            if not os.path.exists(inner_outdir):
                os.makedirs(inner_outdir)

            config = mil_config(
                model=model,
                lr=1e-4,
                batch_size=32,
                epochs=10,
            )            

            print(f"Training Inner Fold {j+1}/5")
            P.train_mil(
                config=config,
                outdir=inner_outdir,
                outcomes=['orr'],
                train_dataset=train_dataset_inner,
                val_dataset=val_dataset_inner,
                bags=os.path.join(root, f'{extractor}/features_only_tumor')
            )

        # Determine the best epoch from inner folds by reading history files
        best_epoch = []
        for j in range(5):
            inner_outdir = os.path.join(root, f'{extractor}/{model}/outer_fold{i+1}/inner_fold{j+1}')
            history_csv = f'{inner_outdir}/00000-{model}-orr/history.csv'
            attention_scores = f'{inner_outdir}/00000-{model}-orr/attention'
            if os.path.exists(attention_scores):
                shutil.rmtree(attention_scores, ignore_errors=True)
            model_folder = f'{inner_outdir}/00000-{model}-orr/models'
            if os.path.exists(model_folder):
                shutil.rmtree(model_folder, ignore_errors=True)
            inner_fold_history = pd.read_csv(history_csv)
            best_epoch.append(inner_fold_history['valid_loss'].idxmin() + 1) # +1 because idxmin returns 0-based index

        mean_best_epoch_value = int(np.mean(best_epoch))

        # Update MIL configuration with the determined mean best epoch value
        config = mil_config(
            model=model,
            lr=1e-4,
            batch_size=32,
            epochs=mean_best_epoch_value,
        )

        # Train the MIL model on the outer fold's train dataset
        P.train_mil(
            config=config,
            outdir=outdir,
            outcomes=['orr'],
            train_dataset=train_dataset,
            val_dataset=None,
            bags=os.path.join(root, f'{extractor}/features_only_tumor')
        )
        # remove the attention scores from the outer fold
        attention_scores = os.path.join(outdir, f'00000-{model}-orr/attention')
        if os.path.exists(attention_scores):
            shutil.rmtree(attention_scores, ignore_errors=True)

        # Evaluate the trained MIL model on the outer fold's validation dataset
        P.evaluate_mil(
            model=os.path.join(outdir, f'00000-{model}-orr/'),
            dataset=val_dataset,
            outdir=outdir,
            outcomes=['orr'],
            bags=os.path.join(root, f'{extractor}/features_only_tumor')
        )

if __name__ == "__main__":
    main()