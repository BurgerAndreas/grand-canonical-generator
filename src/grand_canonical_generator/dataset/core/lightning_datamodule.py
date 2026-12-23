import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf
import hydra

from grand_canonical_generator.dataset.core.flow_matching_wrapper import (
    FlowMatchingDatasetWrapper,
    train_collate_fn,
    eval_collate_fn,
    worker_init_fn,
)
from grand_canonical_generator.dataset.core.representation import Representation


class LightningDataModule(pl.LightningDataModule):
    def __init__(
        self,
        vocab: DictConfig,
        distributions: DictConfig,
        datasets: DictConfig,
        interpolator: DictConfig,
        num_workers: DictConfig,
        batch_size: DictConfig,
        prefetch_factor: int = 1,
        representation: str | Representation = Representation.POINTCLOUD,
        n_atoms_strategy: str = "flexible",
        optimal_transport: str = "equivariant",
        time_dist: DictConfig = None,
        rotate: bool = False,
        n_augmentations: int = 1,
        augmentation_mode: str | None = None,
        return_clean_target: bool = False,
        prior_coupling: str = "sampled",
    ):
        self.vocab = vocab
        self.distributions = distributions
        self.datasets = datasets
        self.interpolator = interpolator
        self.num_workers = num_workers
        self.batch_size = batch_size
        self.prefetch_factor = int(prefetch_factor)
        if self.prefetch_factor < 1:
            raise ValueError("prefetch_factor must be at least 1")
        self.representation = Representation(representation)
        self.n_atoms_strategy = n_atoms_strategy
        self.optimal_transport = optimal_transport
        self.rotate = rotate
        self.augmentation_mode = augmentation_mode
        self.n_augmentations = max(1, int(n_augmentations))
        self.return_clean_target = bool(return_clean_target)
        self.prior_coupling = str(prior_coupling)

        if self.n_augmentations > 1 and self.batch_size.train % self.n_augmentations != 0:
            raise ValueError(
                f"batch_size.train ({self.batch_size.train}) must be divisible by "
                f"n_augmentations ({self.n_augmentations})."
            )

        if time_dist is None:
            time_dist = DictConfig(
                {
                    "_target_": "torch.distributions.Uniform",
                    "low": 0.0,
                    "high": 1.0,
                }
            )
        self.time_dist = hydra.utils.instantiate(time_dist)

        # Will be set via setter methods
        # will be set later
        self.train_dataset = None
        self.val_datasets = None
        self.test_datasets = None

        self.distributions.coordinate_std = (
            self.distributions.coordinate_std
            if self.distributions.coordinate_std is not None
            else None
        )

        self.interpolator = hydra.utils.instantiate(
            interpolator, distributions=self.distributions
        )

        super().__init__()

    def setup(self, stage=None):
        """Construct datasets and assign data scalers."""
        if self.vocab is None:
            raise ValueError(
                "vocab and distributions must be set before calling setup(). "
                "Call set_tokens_and_distributions() first."
            )

        # Inject tokens and distributions into dataset configs.
        # Hydra list overrides replace entire list entries, so a partial
        # ``val: [{num_samples: ...}]`` merge can drop ``_target_`` and leave
        # instantiate() returning a bare DictConfig (seen on mu-interp 5584514).
        def _require_dataset_target(cfg, split_name: str):
            if not OmegaConf.is_config(cfg) or cfg.get("_target_") is None:
                raise ValueError(
                    f"data.datamodule.datasets.{split_name} must declare "
                    f"_target_ (got {cfg}). Hydra list overrides replace whole "
                    "entries — include the full dataset config, not only "
                    "num_samples."
                )
            return cfg

        train_cfg = _require_dataset_target(self.datasets.train.copy(), "train")
        base_train = hydra.utils.instantiate(
            train_cfg, vocab=self.vocab, distributions=self.distributions, split="train"
        )
        self.train_dataset = FlowMatchingDatasetWrapper(
            base_dataset=base_train,
            distributions=self.distributions,
            interpolator=self.interpolator,
            vocab=self.vocab,
            representation=self.representation,
            n_atoms_strategy=self.n_atoms_strategy,
            time_dist=self.time_dist,
            stage="train",
            rotate=self.rotate,
            n_augmentations=self.n_augmentations,
            augmentation_mode=self.augmentation_mode,
            return_clean_target=self.return_clean_target,
            prior_coupling=self.prior_coupling,
        )

        self.val_datasets = []
        for dataset_idx, dataset_cfg in enumerate(self.datasets.val):
            val_cfg = _require_dataset_target(
                dataset_cfg.copy(), f"val[{dataset_idx}]"
            )
            base_val = hydra.utils.instantiate(
                val_cfg, vocab=self.vocab, distributions=self.distributions, split="val"
            )
            self.val_datasets.append(
                FlowMatchingDatasetWrapper(
                    base_dataset=base_val,
                    distributions=self.distributions,
                    interpolator=self.interpolator,
                    vocab=self.vocab,
                    representation=self.representation,
                    n_atoms_strategy=self.n_atoms_strategy,
                    time_dist=self.time_dist,
                    stage="val",
                    prior_coupling=self.prior_coupling,
                )
            )

        self.test_datasets = []
        for dataset_idx, dataset_cfg in enumerate(self.datasets.test):
            test_cfg = _require_dataset_target(
                dataset_cfg.copy(), f"test[{dataset_idx}]"
            )
            base_test = hydra.utils.instantiate(
                test_cfg,
                vocab=self.vocab,
                distributions=self.distributions,
                split="test",
            )
            self.test_datasets.append(
                FlowMatchingDatasetWrapper(
                    base_dataset=base_test,
                    distributions=self.distributions,
                    interpolator=self.interpolator,
                    vocab=self.vocab,
                    representation=self.representation,
                    n_atoms_strategy=self.n_atoms_strategy,
                    time_dist=self.time_dist,
                    stage="test",
                    prior_coupling=self.prior_coupling,
                )
            )

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        """Move batch to *device* with ``non_blocking=True``.

        Lightning's default path uses ``apply_to_collection`` keyed on
        ``Tensor``, which does not recurse into PyG ``Data``/``Batch`` or
        nvalchemi ``Batch`` objects.  We handle the concrete batch formats
        produced by ``train_collate_fn`` and ``eval_collate_fn`` explicitly so
        that every tensor attribute inside them benefits from the asynchronous
        DMA transfer enabled by ``pin_memory=True``. PyG batches expose
        ``stores``; nvalchemi ``Batch`` / ``ChemBatch`` expose ``_storage``.
        """

        def _movable(item):
            return (
                isinstance(item, torch.Tensor)
                or hasattr(item, "stores")
                or hasattr(item, "_storage")
            )

        def _move(item):
            if not _movable(item):
                return item
            # ChemBatch: move in place (skips the defensive CPU deep-clone that
            # ``Batch.to`` does every step -- safe, the dataloader batch is
            # single-use).
            if hasattr(item, "to_inplace"):
                return item.to_inplace(device, non_blocking=True)
            return item.to(device, non_blocking=True)

        if isinstance(batch, (tuple, list)):
            return type(batch)(_move(item) for item in batch)
        return _move(batch)

    def train_dataloader(self):
        nw = self.num_workers.train
        # Each __getitem__ produces n_augmentations training items, so we
        # request batch_size.train // n_augmentations unique molecules per
        # batch and the wrapper expands them to the configured effective size.
        per_load_batch_size = self.batch_size.train // self.n_augmentations
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            batch_size=per_load_batch_size,
            num_workers=nw,
            persistent_workers=nw > 0,
            pin_memory=True,
            drop_last=True,
            collate_fn=train_collate_fn,
            worker_init_fn=worker_init_fn,
            # A worker prefetches whole *batches*, not individual samples.  A
            # factor of four is pathological for our 1k+ graph batches: with
            # eight workers it constructs 32 enormous batches concurrently.
            prefetch_factor=self.prefetch_factor if nw > 0 else None,
        )

    def val_dataloader(self):
        nw = self.num_workers.val
        return [
            DataLoader(
                dataset,
                shuffle=False,
                batch_size=self.batch_size.val,
                num_workers=nw,
                persistent_workers=nw > 0,
                pin_memory=True,
                drop_last=True,
                collate_fn=eval_collate_fn,
                worker_init_fn=worker_init_fn,
                prefetch_factor=self.prefetch_factor if nw > 0 else None,
            )
            for dataset in self.val_datasets
        ]

    def test_dataloader(self):
        nw = self.num_workers.test
        return [
            DataLoader(
                dataset,
                shuffle=False,
                batch_size=self.batch_size.test,
                num_workers=nw,
                persistent_workers=nw > 0,
                pin_memory=True,
                collate_fn=eval_collate_fn,
                worker_init_fn=worker_init_fn,
                prefetch_factor=self.prefetch_factor if nw > 0 else None,
            )
            for dataset in self.test_datasets
        ]

    def predict_dataloader(self) -> list[DataLoader]:
        return self.test_dataloader()

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"{self.datasets=}, "
            f"{self.num_workers=}, "
            f"{self.batch_size=})"
        )
