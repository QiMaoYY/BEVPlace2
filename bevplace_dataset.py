import csv
import os
from os.path import join

import cv2
import faiss
import h5py
import numpy as np
import torch
import torch.utils.data as data


def _default_data_root():
    return os.path.abspath(join(os.path.dirname(__file__), "..", "data"))


def _default_tables_root(data_root):
    return join(data_root, "bevplace_tables")


def _parse_index_list(raw_value):
    raw_value = (raw_value or "").strip()
    if not raw_value:
        return np.empty(0, dtype=np.int64)
    return np.array([int(item) for item in raw_value.split(";") if item], dtype=np.int64)


def _read_csv_rows(csv_path):
    with open(csv_path, "r", newline="") as handle:
        return list(csv.DictReader(handle))


def _load_ordered_samples(csv_path):
    rows = _read_csv_rows(csv_path)
    rows = sorted(rows, key=lambda row: int(row["sample_index"]))

    for expected_index, row in enumerate(rows):
        sample_index = int(row["sample_index"])
        if sample_index != expected_index:
            raise ValueError(
                f"Unexpected sample_index order in {csv_path}: "
                f"got {sample_index}, expected {expected_index}"
            )
        row["sample_index"] = sample_index

    return rows


def _load_bev_image(image_path, apply_rotation=False):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Failed to read BEV image: {image_path}")

    if apply_rotation:
        angle = float(np.random.randint(0, 360))
        center = (image.shape[1] // 2, image.shape[0] // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        image = cv2.warpAffine(image, rotation_matrix, (image.shape[1], image.shape[0]))

    image = image.astype(np.float32) / 256.0
    image = np.repeat(image[np.newaxis, :, :], 3, axis=0)
    return image


class DatabaseImageDataset(data.Dataset):
    def __init__(self, data_root=None, tables_root=None):
        super().__init__()

        self.data_root = os.path.abspath(data_root or _default_data_root())
        self.tables_root = os.path.abspath(tables_root or _default_tables_root(self.data_root))
        self.rows = _load_ordered_samples(join(self.tables_root, "database_samples.csv"))
        self.imgs_path = [join(self.data_root, row["bev_rel_path"]) for row in self.rows]

    def __getitem__(self, index):
        image = _load_bev_image(self.imgs_path[index], apply_rotation=False)
        return image, index

    def __len__(self):
        return len(self.imgs_path)


class QueryImageDataset(data.Dataset):
    def __init__(self, data_root=None, tables_root=None):
        super().__init__()

        self.data_root = os.path.abspath(data_root or _default_data_root())
        self.tables_root = os.path.abspath(tables_root or _default_tables_root(self.data_root))
        self.rows = _load_ordered_samples(join(self.tables_root, "query_samples.csv"))
        self.imgs_path = [join(self.data_root, row["bev_rel_path"]) for row in self.rows]
        self.positives = [np.empty(0, dtype=np.int64) for _ in self.rows]

        gt_rows = sorted(
            _read_csv_rows(join(self.tables_root, "query_gt.csv")),
            key=lambda row: int(row["query_index"]),
        )

        for expected_index, row in enumerate(gt_rows):
            query_index = int(row["query_index"])
            if query_index != expected_index:
                raise ValueError(
                    f"Unexpected query_index order in query_gt.csv: "
                    f"got {query_index}, expected {expected_index}"
                )
            self.positives[query_index] = _parse_index_list(row["positive_db_indices"])

    def __getitem__(self, index):
        image = _load_bev_image(self.imgs_path[index], apply_rotation=False)
        return image, index

    def __len__(self):
        return len(self.imgs_path)


class TrainingDataset(data.Dataset):
    def __init__(self, data_root=None, tables_root=None, num_neg=10):
        super().__init__()

        self.data_root = os.path.abspath(data_root or _default_data_root())
        self.tables_root = os.path.abspath(tables_root or _default_tables_root(self.data_root))
        self.num_neg = num_neg

        self.rows = _load_ordered_samples(join(self.tables_root, "database_samples.csv"))
        self.imgs_path = [join(self.data_root, row["bev_rel_path"]) for row in self.rows]
        self.cache_dataset = DatabaseImageDataset(
            data_root=self.data_root,
            tables_root=self.tables_root,
        )

        self.positives = [np.empty(0, dtype=np.int64) for _ in self.rows]
        self.negatives = [np.empty(0, dtype=np.int64) for _ in self.rows]
        self.valid_anchor_indices = []

        label_rows = sorted(
            _read_csv_rows(join(self.tables_root, "train_labels.csv")),
            key=lambda row: int(row["sample_index"]),
        )

        for expected_index, row in enumerate(label_rows):
            sample_index = int(row["sample_index"])
            if sample_index != expected_index:
                raise ValueError(
                    f"Unexpected sample_index order in train_labels.csv: "
                    f"got {sample_index}, expected {expected_index}"
                )

            positives = _parse_index_list(row["positive_indices"])
            negatives = _parse_index_list(row["negative_indices"])

            self.positives[sample_index] = positives
            self.negatives[sample_index] = negatives

            if len(positives) > 0 and len(negatives) > 0:
                self.valid_anchor_indices.append(sample_index)

        self.mining = False
        self.cache = None
        self.h5feat = None

    def get_cache_dataset(self):
        return self.cache_dataset

    def refreshCache(self):
        with h5py.File(self.cache, mode="r") as handle:
            self.h5feat = np.array(handle.get("features"))

    def _sample_positive_negative(self, anchor_index):
        positives = self.positives[anchor_index]
        negatives = self.negatives[anchor_index]

        if self.mining and self.h5feat is not None:
            query_feat = self.h5feat[anchor_index]

            positive_feat = self.h5feat[positives]
            positive_dist = np.sqrt(np.sum((query_feat.reshape(1, -1) - positive_feat) ** 2, axis=1))
            _ = positive_dist  # keep parity with the original mining logic
            positive_index = np.random.choice(positives, 1)[0]

            negative_feat = self.h5feat[negatives]
            negative_dist = np.sqrt(np.sum((query_feat.reshape(1, -1) - negative_feat) ** 2, axis=1))
            negative_loss = (-negative_dist) + 0.3
            hard_order = negative_loss.argsort()[:-self.num_neg - 1:-1]
            negative_indices = negatives[hard_order[: self.num_neg]]
        else:
            positive_index = positives[0]
            replace = len(negatives) < self.num_neg
            negative_indices = np.random.choice(negatives, self.num_neg, replace=replace)

        if len(negative_indices) < self.num_neg:
            pad = np.random.choice(negatives, self.num_neg - len(negative_indices), replace=True)
            negative_indices = np.concatenate([negative_indices, pad])

        return int(positive_index), negative_indices.astype(np.int64)

    def __getitem__(self, dataset_index):
        anchor_index = self.valid_anchor_indices[dataset_index]
        positive_index, negative_indices = self._sample_positive_negative(anchor_index)

        query = _load_bev_image(self.imgs_path[anchor_index], apply_rotation=True)
        positive = _load_bev_image(self.imgs_path[positive_index], apply_rotation=True)

        negatives = [
            torch.from_numpy(_load_bev_image(self.imgs_path[neg_index], apply_rotation=True))
            for neg_index in negative_indices
        ]
        negatives = torch.stack(negatives, 0)

        return query, positive, negatives, anchor_index

    def __len__(self):
        return len(self.valid_anchor_indices)


def collate_fn(batch):
    batch = list(filter(lambda item: item is not None, batch))
    if len(batch) == 0:
        return None, None, None, None

    query, positive, negatives, indices = zip(*batch)

    query = data.dataloader.default_collate(query)
    positive = data.dataloader.default_collate(positive)
    negatives = torch.cat(negatives, 0)
    indices = list(indices)

    return query, positive, negatives, indices


def evaluate_results(database_descs, query_descs, query_dataset, topk=(1, 5, 10)):
    database_descs = np.asarray(database_descs, dtype=np.float32)
    query_descs = np.asarray(query_descs, dtype=np.float32)

    if database_descs.ndim != 2 or query_descs.ndim != 2:
        raise ValueError("Descriptors must be 2D arrays.")

    max_k = max(topk)
    faiss_index = faiss.IndexFlatL2(database_descs.shape[1])
    faiss_index.add(database_descs)
    _, predictions = faiss_index.search(query_descs, max_k)

    recalls = {k: 0 for k in topk}
    valid_queries = 0

    for query_index, prediction in enumerate(predictions):
        positives = query_dataset.positives[query_index]
        if len(positives) == 0:
            continue

        valid_queries += 1
        positive_set = set(positives.tolist())

        for k in topk:
            if any(int(candidate) in positive_set for candidate in prediction[:k]):
                recalls[k] += 1

    if valid_queries == 0:
        return {k: 0.0 for k in topk}

    return {k: recalls[k] / valid_queries for k in topk}
