from __future__ import annotations

from dataclasses import dataclass

import torch
from gridforge.opt import Grid
from torch.utils.data import DataLoader, Subset

from utils.forecast_data import ContextWindowDataset, collate_forecast_samples
from utils.forecast_model import ContextForecastNet


@dataclass
class ExperimentData:
    grid: Grid
    rolling_dataset: ContextWindowDataset
    daily_dataset: ContextWindowDataset


@dataclass
class ExperimentSplits:
    # subsets of POSITIONAL indices in the datasets
    train_idx: list[int]
    val_idx: list[int]
    test_idx: list[int]
    daily_train_idx: list[int]
    daily_val_idx: list[int]
    daily_test_idx: list[int]
    dropped_rolling: int


@dataclass
class ExperimentLoaders:
    train: DataLoader
    daily_train: DataLoader
    val: DataLoader | None = None
    test: DataLoader | None = None
    daily_val: DataLoader | None = None
    daily_test: DataLoader | None = None


def split_indices(
    dataset: ContextWindowDataset,
    *,
    seed: int,
) -> tuple[list[int], list[int], list[int]]:
    n = len(dataset)
    n_train = int(0.7 * n)
    n_val = int(0.15 * n)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(n, generator=generator).tolist()
    train = indices[:n_train]
    val = indices[n_train:n_train + n_val]
    test = indices[n_train + n_val:]
    return train, val, test


def split_matched_rolling_and_daily(
    rolling_dataset: ContextWindowDataset,
    daily_dataset: ContextWindowDataset,
    *,
    seed: int,
) -> ExperimentSplits:
    
    # randomly split daily dataset into train, val, test
    daily_train, daily_val, daily_test = split_indices(daily_dataset, seed=seed)
    day_to_split: dict[int, str] = {}
    
    # the daily positional indices are exactly the day indices
    # map each day index to the split name
    for split_name, daily_indices in [
        ("train", daily_train),
        ("val", daily_val),
        ("test", daily_test),
    ]:
        for day_idx in daily_indices:
            day_to_split[day_idx] = split_name

    rolling_splits = {"train": [], "val": [], "test": []}
    dropped = 0
    # for the rolling dataset, it may contain two days' data
    # we need to remove the samples that contains days in different splits to avoid data leakage
    for rolling_idx, start in enumerate(rolling_dataset.sample_start_hour_indices):
        first_day = start // rolling_dataset.T
        last_day = (start + rolling_dataset.T - 1) // rolling_dataset.T
        touched_splits = {
            day_to_split.get(day) for day in range(first_day, last_day + 1)
        }
        if None in touched_splits or len(touched_splits) != 1:
            dropped += 1
            continue
        split_name = touched_splits.pop() 
        rolling_splits[split_name].append(rolling_idx) # append the rolling index to the set name

    return ExperimentSplits(
        # these are all positional indices that can be used to pick up the samples
        train_idx=rolling_splits["train"],
        val_idx=rolling_splits["val"],
        test_idx=rolling_splits["test"],
        daily_train_idx=daily_train,
        daily_val_idx=daily_val,
        daily_test_idx=daily_test,
        dropped_rolling=dropped,
    )


def apply_dfl_smoke_subset(
    splits: ExperimentSplits,
    rolling_dataset: ContextWindowDataset,
    daily_dataset: ContextWindowDataset,
    *,
    dfl_batch_size: int,
) -> ExperimentSplits:
    daily_train_idx = splits.daily_train_idx[:dfl_batch_size]
    rolling_start_to_idx = {
        start: rolling_idx
        for rolling_idx, start in enumerate(rolling_dataset.sample_start_hour_indices)
    }
    train_idx = [
        rolling_start_to_idx[daily_dataset.sample_start_hour_indices[daily_idx]]
        for daily_idx in daily_train_idx
    ]
    return ExperimentSplits(
        train_idx=train_idx,
        val_idx=[],
        test_idx=[],
        daily_train_idx=daily_train_idx,
        daily_val_idx=[],
        daily_test_idx=[],
        dropped_rolling=splits.dropped_rolling,
    )


def make_loader(
    dataset: ContextWindowDataset,
    indices: list[int],
    *,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        Subset(dataset, indices), # only return the samples by the new positional indices
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_forecast_samples,
    )


def make_model(
    grid: Grid,
    dataset: ContextWindowDataset,
    *,
    T: int,
    hidden_dim: int,
    num_layers: int = 2,
) -> ContextForecastNet:
    return ContextForecastNet(
        T=T,
        n_context_bus=dataset.context.shape[1],
        n_context_feature=dataset.context.shape[2],
        n_load=grid.load.n,
        n_solar=grid.solar.n,
        n_wind=grid.wind.n,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
    ).double()


def build_experiment_data(args) -> ExperimentData:
    grid = Grid(args.grid_xlsx_path, verbose=0)
    rolling_dataset = ContextWindowDataset(args.grid_xlsx_path, args.data_dir, T=args.T, rolling=True)
    daily_dataset = ContextWindowDataset(args.grid_xlsx_path, args.data_dir, T=args.T, rolling=False)
    return ExperimentData(grid=grid, rolling_dataset=rolling_dataset, daily_dataset=daily_dataset)


def build_experiment_loaders(
    data: ExperimentData,
    splits: ExperimentSplits,
    args,
    *,
    include_eval: bool,
) -> ExperimentLoaders:
    train_loader = make_loader(
        data.rolling_dataset,
        splits.train_idx,
        batch_size=args.batch_size,
        shuffle=True,
    )
    daily_train_loader = make_loader(
        data.daily_dataset,
        splits.daily_train_idx,
        batch_size=args.dfl_batch_size,
        shuffle=True,
    )
    loaders = ExperimentLoaders(train=train_loader, daily_train=daily_train_loader)
    if include_eval:
        loaders.val = make_loader(
            data.rolling_dataset,
            splits.val_idx,
            batch_size=args.batch_size,
            shuffle=False,
        )
        loaders.test = make_loader(
            data.rolling_dataset,
            splits.test_idx,
            batch_size=args.batch_size,
            shuffle=False,
        )
        loaders.daily_val = make_loader(
            data.daily_dataset,
            splits.daily_val_idx,
            batch_size=args.dfl_batch_size,
            shuffle=False,
        )
        loaders.daily_test = make_loader(
            data.daily_dataset,
            splits.daily_test_idx,
            batch_size=args.dfl_batch_size,
            shuffle=False,
        )
    return loaders
