"""Framework-aware flow-matching collation for rigid MFI methane."""

from __future__ import annotations

import hydra
import torch
from torch.utils.data import DataLoader

from grand_canonical_generator.dataset.core.atomic_data import chembatch_from_graphs
from grand_canonical_generator.dataset.core.count_balanced_sampler import StratifiedCountBatchSampler
from grand_canonical_generator.dataset.core.flow_matching_wrapper import (
    FlowMatchingDatasetWrapper,
    eval_collate_fn,
    train_collate_fn,
    worker_init_fn,
)
from grand_canonical_generator.dataset.core.lightning_datamodule import LightningDataModule


class MfiFlowMatchingWrapper(FlowMatchingDatasetWrapper):
    """Attach one shared rigid framework reference to every interpolated graph."""

    def _shared_framework(self):
        host = getattr(self, "_shared_framework_graph", None)
        if host is None:
            host = self.base_dataset.get_framework(0)
            self._shared_framework_graph = host
        return host

    def __getitem__(self, index):
        result = super().__getitem__(index)
        framework = self._shared_framework()
        condition = self.base_dataset[index]

        def attach(entry, host):
            for key in ("state_condition", "pressure_bar", "temperature_K"):
                value = getattr(condition, key)
                entry[0].add_system_property(key, value)
                entry[1].add_system_property(key, value)
            entry[0].framework_data = host

        if isinstance(result, list):
            for entry in result:
                attach(entry, framework)
        else:
            attach(result, framework)
        return result


def _flatten(batch):
    flat = []
    for item in batch:
        flat.extend(item if isinstance(item, list) else [item])
    return flat


def _shared_framework_batch(frameworks):
    """Pack a single rigid host. All MFI samples share the same crystal."""
    if not frameworks:
        raise ValueError("MFI collation requires a rigid framework graph")
    return chembatch_from_graphs([frameworks[0]])


def mfi_train_collate_fn(batch):
    flat = _flatten(batch)
    collated = train_collate_fn(flat)
    mols_t = collated[0]
    mols_t.framework = _shared_framework_batch(
        [entry[0].framework_data for entry in flat]
    )
    return collated


def mfi_eval_collate_fn(batch):
    mols_t, mols_1 = eval_collate_fn(batch)
    mols_t.framework = _shared_framework_batch(
        [entry[0].framework_data for entry in batch]
    )
    return mols_t, mols_1


class MfiMethaneLightningDataModule(LightningDataModule):
    """Standard datamodule with nested rigid-framework batches."""

    def __init__(
        self,
        *args,
        balance_batch_counts: bool = True,
        count_balance_buckets: int = 8,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.balance_batch_counts = bool(balance_batch_counts)
        self.count_balance_buckets = int(count_balance_buckets)
        if self.count_balance_buckets < 1:
            raise ValueError(
                "count_balance_buckets must be >= 1, "
                f"got {self.count_balance_buckets}"
            )

    def _wrapper(self, base, stage: str):
        return MfiFlowMatchingWrapper(
            base_dataset=base,
            distributions=self.distributions,
            interpolator=self.interpolator,
            vocab=self.vocab,
            representation=self.representation,
            n_atoms_strategy=self.n_atoms_strategy,
            time_dist=self.time_dist,
            stage=stage,
            rotate=False,
            n_augmentations=self.n_augmentations if stage == "train" else 1,
            augmentation_mode=self.augmentation_mode if stage == "train" else None,
            return_clean_target=self.return_clean_target if stage == "train" else False,
            prior_coupling=self.prior_coupling,
        )

    def setup(self, stage=None):
        del stage
        train = hydra.utils.instantiate(
            self.datasets.train,
            vocab=self.vocab,
            distributions=self.distributions,
            split="train",
        )
        self.train_dataset = self._wrapper(train, "train")
        self.val_datasets = [
            self._wrapper(
                hydra.utils.instantiate(
                    cfg,
                    vocab=self.vocab,
                    distributions=self.distributions,
                    split="val",
                ),
                "val",
            )
            for cfg in self.datasets.val
        ]
        self.test_datasets = [
            self._wrapper(
                hydra.utils.instantiate(
                    cfg,
                    vocab=self.vocab,
                    distributions=self.distributions,
                    split="test",
                ),
                "test",
            )
            for cfg in self.datasets.test
        ]

    def train_dataloader(self):
        workers = self.num_workers.train
        batch_size = self.batch_size.train // self.n_augmentations
        loader_kwargs = dict(
            num_workers=workers,
            persistent_workers=workers > 0,
            pin_memory=True,
            collate_fn=mfi_train_collate_fn,
            worker_init_fn=worker_init_fn,
            prefetch_factor=self.prefetch_factor if workers > 0 else None,
        )
        if self.balance_batch_counts:
            return DataLoader(
                self.train_dataset,
                batch_sampler=StratifiedCountBatchSampler(
                    self.train_dataset.base_dataset.frame_counts(),
                    batch_size=batch_size,
                    num_buckets=self.count_balance_buckets,
                    drop_last=True,
                ),
                **loader_kwargs,
            )
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            batch_size=batch_size,
            drop_last=True,
            **loader_kwargs,
        )

    def _eval_loaders(self, datasets, workers, batch_size):
        return [
            DataLoader(
                dataset,
                shuffle=False,
                batch_size=batch_size,
                num_workers=workers,
                persistent_workers=workers > 0,
                pin_memory=True,
                drop_last=True,
                collate_fn=mfi_eval_collate_fn,
                worker_init_fn=worker_init_fn,
                prefetch_factor=self.prefetch_factor if workers > 0 else None,
            )
            for dataset in datasets
        ]

    def val_dataloader(self):
        return self._eval_loaders(
            self.val_datasets, self.num_workers.val, self.batch_size.val
        )

    def test_dataloader(self):
        return self._eval_loaders(
            self.test_datasets, self.num_workers.test, self.batch_size.test
        )

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        """Move the mobile batch and its nested rigid framework together."""
        del dataloader_idx

        def _movable(item):
            return (
                isinstance(item, torch.Tensor)
                or hasattr(item, "stores")
                or hasattr(item, "_storage")
            )

        def _move(item):
            if not _movable(item):
                return item
            if hasattr(item, "to_inplace"):
                moved = item.to_inplace(device)
            else:
                moved = item.to(device, non_blocking=True)
            framework = getattr(moved, "framework", None)
            if framework is not None:
                if hasattr(framework, "to_inplace"):
                    moved.framework = framework.to_inplace(device)
                else:
                    moved.framework = framework.to(device, non_blocking=True)
            return moved

        if isinstance(batch, (tuple, list)):
            return type(batch)(_move(item) for item in batch)
        return _move(batch)
