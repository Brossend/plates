# =========================================================
# PlatesV2: финальный пайплайн
# 4-fold CV + OOF + ensemble + submission
# =========================================================
#
# Что делает этот скрипт:
# 1. Ищет архив plates.zip рядом со скриптом.
# 2. При необходимости распаковывает датасет в plates_data.
# 3. Собирает train/test DataFrame.
# 4. Выполняет EDA:
#    - распределение классов,
#    - примеры изображений,
#    - статистику размеров изображений.
# 5. Делит train на 4 стратифицированных фолда.
# 6. Для каждого фолда:
#    - обучает модель,
#    - сохраняет лучший чекпоинт,
#    - считает метрики,
#    - строит графики обучения,
#    - получает предсказания на validation и test.
# 7. Собирает OOF-предсказания по всем фолдам.
# 8. Подбирает лучший threshold на OOF.
# 9. Усредняет test-предсказания по фолдам.
# 10. Сохраняет:
#     - метрики,
#     - OOF,
#     - итоговые submission-файлы.
#
# Запуск:
# python plates_final_cv.py
# =========================================================

import os
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


# =========================================================
# Глобальные настройки эксперимента
# =========================================================

SEED = 42                    # seed для воспроизводимости
IMAGE_SIZE = 224             # размер входного изображения
BATCH_SIZE = 8               # размер батча
NUM_WORKERS = 0              # для Windows лучше 0
N_SPLITS = 4                 # число фолдов в кросс-валидации
EPOCHS = 6                   # число эпох на каждый фолд
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # устройство вычислений

# Пути проекта
BASE_DIR = Path(__file__).resolve().parent
ZIP_PATH = BASE_DIR / "plates.zip"
EXTRACT_DIR = BASE_DIR / "plates_data"
OUTPUT_DIR = BASE_DIR / "outputs_final"

# Создаём папку для результатов, если её ещё нет
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# Фиксация seed для воспроизводимости
# =========================================================

def seed_everything(seed: int = 42):
    """
    Фиксирует seed в random / numpy / torch.
    Это нужно, чтобы результаты были максимально повторяемыми.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        # На некоторых окружениях cudnn может быть недоступен
        pass


# =========================================================
# Dataset-класс
# =========================================================

class PlatesDataset(Dataset):
    """
    Кастомный Dataset для изображений тарелок.

    Если is_test=False:
        возвращает (image, label, image_id)

    Если is_test=True:
        возвращает (image, image_id)
    """

    def __init__(self, df: pd.DataFrame, transform=None, is_test: bool = False):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]

        # Загружаем изображение и приводим к RGB
        image = Image.open(row["image_path"]).convert("RGB")

        # Применяем трансформации, если они заданы
        if self.transform is not None:
            image = self.transform(image)

        # Для test метка не нужна
        if self.is_test:
            return image, row["image_id"]

        # Для train/valid возвращаем метку
        label = torch.tensor(row["label"], dtype=torch.float32)
        return image, label, row["image_id"]


# =========================================================
# Сбор train/test таблиц
# =========================================================

def build_dataframes():
    """
    1. Проверяет, что архив plates.zip существует.
    2. Если plates_data ещё не создана — распаковывает архив.
    3. Собирает train_df и test_df.

    Возвращает:
    - train_df
    - test_df
    """

    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"plates.zip not found: {ZIP_PATH}")

    # Распаковываем датасет только один раз
    if not EXTRACT_DIR.exists():
        EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            # Убираем служебные macOS-файлы, если они есть в архиве
            members = [
                m for m in zf.namelist()
                if "__MACOSX" not in m and ".DS_Store" not in m
            ]
            zf.extractall(EXTRACT_DIR, members)

    # Путь до train и test внутри распакованного архива
    root = EXTRACT_DIR / "plates"
    train_dir = root / "train"
    test_dir = root / "test"

    # Явное кодирование классов
    class_to_idx = {
        "cleaned": 0,
        "dirty": 1,
    }

    train_rows = []

    # Проходим по классам train
    for class_name, label in class_to_idx.items():
        class_dir = train_dir / class_name

        for img_path in sorted(class_dir.glob("*.jpg")):
            train_rows.append({
                "image_path": str(img_path),
                "image_id": img_path.stem,
                "class_name": class_name,
                "label": label,
            })

    # Таблица train
    train_df = pd.DataFrame(train_rows)

    # Таблица test — без label
    test_df = pd.DataFrame({
        "image_path": [str(p) for p in sorted(test_dir.glob("*.jpg"))],
    })
    test_df["image_id"] = test_df["image_path"].map(lambda x: Path(x).stem)

    return train_df, test_df


# =========================================================
# Добавление колонок fold через StratifiedKFold
# =========================================================

def add_folds(train_df: pd.DataFrame):
    """
    Добавляет колонку fold в train_df.
    Используется StratifiedKFold, чтобы каждый фолд сохранял баланс классов.
    """
    skf = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    train_df = train_df.copy()
    train_df["fold"] = -1

    for fold, (_, val_idx) in enumerate(skf.split(train_df, train_df["label"])):
        train_df.loc[val_idx, "fold"] = fold

    return train_df


# =========================================================
# EDA: распределение классов, примеры, размеры изображений
# =========================================================

def save_eda(train_df: pd.DataFrame):
    """
    Выполняет базовый разведочный анализ:
    - сохраняет график распределения классов,
    - сохраняет примеры изображений,
    - считает и сохраняет статистику размеров.
    """

    # ---------- 1. График распределения классов ----------
    plt.figure(figsize=(5, 3))
    train_df["class_name"].value_counts().plot(kind="bar")
    plt.title("Class distribution")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=150)
    plt.close()

    # ---------- 2. Примеры изображений ----------
    sample_clean = train_df[train_df["class_name"] == "cleaned"].sample(
        4, random_state=SEED
    )
    sample_dirty = train_df[train_df["class_name"] == "dirty"].sample(
        4, random_state=SEED
    )

    samples = pd.concat([sample_clean, sample_dirty]).reset_index(drop=True)

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, (_, row) in zip(axes.flatten(), samples.iterrows()):
        img = Image.open(row["image_path"]).convert("RGB")
        ax.imshow(img)
        ax.set_title(row["class_name"])
        ax.axis("off")

    plt.suptitle("Sample images")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "sample_images.png", dpi=150)
    plt.close()

    # ---------- 3. Статистика размеров ----------
    sizes = []
    for path in train_df["image_path"]:
        w, h = Image.open(path).size
        sizes.append((w, h))

    size_df = pd.DataFrame(sizes, columns=["width", "height"])
    size_df.describe().to_csv(OUTPUT_DIR / "image_size_stats.csv")


# =========================================================
# Трансформации
# =========================================================

def get_transforms():
    """
    Возвращает:
    - train_transform: с аугментациями
    - valid_transform: только resize + normalize
    """

    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    # Для train используем аугментации
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.85, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=8),
        transforms.ColorJitter(
            brightness=0.12,
            contrast=0.12,
            saturation=0.08,
            hue=0.01,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    # Для valid/test — без случайных искажений
    valid_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    return train_transform, valid_transform


# =========================================================
# Создание модели
# =========================================================

def build_model():
    """
    Создаёт EfficientNet-B0.

    Логика:
    - пытаемся загрузить pretrained ImageNet веса;
    - замораживаем backbone;
    - размораживаем только последний блок features[7];
    - заменяем классификатор на Dropout + Linear(1).

    Это частичный fine-tuning:
    модель не обучается полностью с нуля,
    а подстраивает только верхнюю часть признаков.
    """

    try:
        weights = EfficientNet_B0_Weights.DEFAULT
        model = efficientnet_b0(weights=weights)
        print("Loaded EfficientNet-B0 with pretrained weights")
    except Exception as e:
        print(f"Could not load pretrained weights: {e}")
        print("Initializing EfficientNet-B0 without pretrained weights")
        model = efficientnet_b0(weights=None)

    # Сначала замораживаем все feature-блоки
    for param in model.features.parameters():
        param.requires_grad = False

    # Затем размораживаем только последний блок
    for param in model.features[7].parameters():
        param.requires_grad = True

    # Меняем классификатор под бинарную классификацию
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.35),
        nn.Linear(in_features, 1),
    )

    return model.to(DEVICE)


# =========================================================
# Построение DataLoader-ов
# =========================================================

def build_loaders(train_fold_df, valid_fold_df, test_df):
    """
    Строит:
    - train_loader
    - valid_loader
    - test_loader
    для одного конкретного фолда.
    """
    train_transform, valid_transform = get_transforms()

    train_dataset = PlatesDataset(
        train_fold_df,
        transform=train_transform,
        is_test=False,
    )
    valid_dataset = PlatesDataset(
        valid_fold_df,
        transform=valid_transform,
        is_test=False,
    )
    test_dataset = PlatesDataset(
        test_df,
        transform=valid_transform,
        is_test=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, valid_loader, test_loader


# =========================================================
# Обучение одной эпохи
# =========================================================

def train_one_epoch(model, loader, optimizer, criterion):
    """
    Обучает модель одну эпоху и возвращает средний train loss.
    """
    model.train()
    running_loss = 0.0

    for images, labels, _ in tqdm(loader, desc="train", leave=False):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE).unsqueeze(1)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    return running_loss / len(loader.dataset)


# =========================================================
# Предсказания и метрики на validation
# =========================================================

@torch.no_grad()
def predict_valid(model, loader, criterion, threshold=0.5):
    """
    Считает:
    - val_loss
    - accuracy
    - precision
    - recall
    - f1
    - confusion_matrix

    Также возвращает пообъектные:
    - labels
    - preds
    - probs
    - image_ids
    """
    model.eval()

    running_loss = 0.0
    all_labels, all_probs, all_preds, all_ids = [], [], [], []

    for images, labels, image_ids in tqdm(loader, desc="valid", leave=False):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE).unsqueeze(1)

        logits = model(images)
        loss = criterion(logits, labels)

        # Вероятности класса dirty
        probs = torch.sigmoid(logits)

        # Перевод вероятности в бинарный класс
        preds = (probs >= threshold).float()

        running_loss += loss.item() * images.size(0)

        all_labels.extend(labels.cpu().numpy().ravel().tolist())
        all_probs.extend(probs.cpu().numpy().ravel().tolist())
        all_preds.extend(preds.cpu().numpy().ravel().tolist())
        all_ids.extend(list(image_ids))

    epoch_loss = running_loss / len(loader.dataset)

    return {
        "val_loss": epoch_loss,
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, zero_division=0),
        "recall": recall_score(all_labels, all_preds, zero_division=0),
        "f1": f1_score(all_labels, all_preds, zero_division=0),
        "confusion_matrix": confusion_matrix(all_labels, all_preds),
        "labels": all_labels,
        "preds": all_preds,
        "probs": all_probs,
        "image_ids": all_ids,
    }


# =========================================================
# Предсказания вероятностей на test
# =========================================================

@torch.no_grad()
def predict_test_probs(model, loader):
    """
    Делает предсказания на test-наборе.
    Возвращает DataFrame:
    - image_id
    - prob_dirty
    """
    model.eval()
    all_probs, all_ids = [], []

    for images, image_ids in tqdm(loader, desc="test", leave=False):
        images = images.to(DEVICE)
        logits = model(images)
        probs = torch.sigmoid(logits).cpu().numpy().ravel().tolist()

        all_probs.extend(probs)
        all_ids.extend(list(image_ids))

    return pd.DataFrame({
        "image_id": all_ids,
        "prob_dirty": all_probs,
    })


# =========================================================
# Поиск лучшего threshold на OOF
# =========================================================

def search_best_threshold(y_true, y_prob):
    """
    Подбирает threshold по OOF-предсказаниям.

    Правило выбора:
    1. максимальный accuracy
    2. если accuracy одинаковый — максимальный f1
    3. если и acc, и f1 одинаковые — threshold ближе к 0.5

    Также сохраняет таблицу всех проверенных threshold.
    """
    best_thr = 0.5
    best_acc = -1.0
    best_f1 = -1.0
    rows = []

    for thr in np.arange(0.30, 0.96, 0.01):
        y_pred = (np.array(y_prob) >= thr).astype(int)

        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        prec = precision_score(y_true, y_pred, zero_division=0)

        rows.append({
            "threshold": round(float(thr), 2),
            "accuracy": acc,
            "f1": f1,
            "precision": prec,
            "recall": rec,
        })

        better = (
            acc > best_acc
            or (acc == best_acc and f1 > best_f1)
            or (
                acc == best_acc
                and f1 == best_f1
                and abs(thr - 0.5) < abs(best_thr - 0.5)
            )
        )

        if better:
            best_acc = acc
            best_f1 = f1
            best_thr = float(thr)

    threshold_df = pd.DataFrame(rows).sort_values(
        ["accuracy", "f1", "threshold"],
        ascending=[False, False, True],
    )
    threshold_df.to_csv(OUTPUT_DIR / "threshold_search.csv", index=False)

    return best_thr, best_acc, threshold_df


# =========================================================
# Графики обучения для одного фолда
# =========================================================

def plot_fold_history(history, fold):
    """
    Строит и сохраняет графики для одного фолда:
    - train_loss / val_loss
    - accuracy / f1 / recall
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # График loss
    axes[0].plot(history["train_loss"], label="train_loss")
    axes[0].plot(history["val_loss"], label="val_loss")
    axes[0].set_title(f"Fold {fold} Loss")
    axes[0].legend()

    # График метрик
    axes[1].plot(history["accuracy"], label="accuracy")
    axes[1].plot(history["f1"], label="f1")
    axes[1].plot(history["recall"], label="recall")
    axes[1].set_title(f"Fold {fold} Validation metrics")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"fold_{fold}_curves.png", dpi=150)
    plt.close()


# =========================================================
# Главная функция
# =========================================================

def main():
    # Фиксируем seed перед началом эксперимента
    seed_everything(SEED)

    print("DEVICE:", DEVICE)
    print("BASE_DIR:", BASE_DIR)
    print("ZIP_PATH:", ZIP_PATH)

    # Собираем train/test таблицы
    train_df, test_df = build_dataframes()

    # Добавляем фолды
    train_df = add_folds(train_df)

    print("train shape:", train_df.shape)
    print(train_df.head())
    print("test shape:", test_df.shape)
    print(train_df["class_name"].value_counts())
    print(train_df.groupby(["fold", "class_name"]).size())

    # Сохраняем таблицу с фолдами
    train_df.to_csv(OUTPUT_DIR / "train_df_with_folds.csv", index=False)

    # Выполняем EDA
    save_eda(train_df)

    # Таблица для OOF-предсказаний
    oof_df = train_df[
        ["image_id", "class_name", "label", "fold", "image_path"]
    ].copy()
    oof_df["prob_dirty"] = np.nan

    # Список предсказаний test по каждому фолду
    test_probs_per_fold = []

    # Список словарей с метриками по фолдам
    fold_metrics = []

    # =====================================================
    # Обучение по всем фолдам
    # =====================================================
    for fold in range(N_SPLITS):
        print("\n" + "=" * 80)
        print(f"FOLD {fold}")
        print("=" * 80)

        # Делим на train/valid для текущего фолда
        train_fold_df = train_df[train_df["fold"] != fold].copy()
        valid_fold_df = train_df[train_df["fold"] == fold].copy()

        print("train fold:", train_fold_df.shape)
        print(train_fold_df["class_name"].value_counts())
        print("valid fold:", valid_fold_df.shape)
        print(valid_fold_df["class_name"].value_counts())

        # Строим DataLoader-ы
        train_loader, valid_loader, test_loader = build_loaders(
            train_fold_df,
            valid_fold_df,
            test_df,
        )

        # Создаём модель и loss
        model = build_model()
        criterion = nn.BCEWithLogitsLoss()

        # Разделяем параметры:
        # - последний блок backbone
        # - классификационная голова
        backbone_params = list(model.features[7].parameters())
        head_params = list(model.classifier.parameters())

        # Для backbone и head задаём разные learning rate
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": 1e-5},
                {"params": head_params, "lr": 3e-4},
            ],
            weight_decay=1e-4,
        )

        # Scheduler уменьшает lr, если val_loss не улучшается
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=2,
        )

        # История обучения для графиков
        history = {
            "train_loss": [],
            "val_loss": [],
            "accuracy": [],
            "precision": [],
            "recall": [],
            "f1": [],
        }

        # Лучшая модель на фолде — по минимальному val_loss
        best_val_loss = float("inf")
        best_path = OUTPUT_DIR / f"best_effnet_b0_fold_{fold}.pth"

        # ------------------------- цикл эпох -------------------------
        for epoch in range(1, EPOCHS + 1):
            train_loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
            )

            valid_metrics = predict_valid(
                model,
                valid_loader,
                criterion,
                threshold=0.5,
            )

            scheduler.step(valid_metrics["val_loss"])

            # Сохраняем историю
            history["train_loss"].append(train_loss)
            history["val_loss"].append(valid_metrics["val_loss"])
            history["accuracy"].append(valid_metrics["accuracy"])
            history["precision"].append(valid_metrics["precision"])
            history["recall"].append(valid_metrics["recall"])
            history["f1"].append(valid_metrics["f1"])

            print(
                f"Epoch {epoch:02d}/{EPOCHS} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={valid_metrics['val_loss']:.4f} | "
                f"acc={valid_metrics['accuracy']:.4f} | "
                f"precision={valid_metrics['precision']:.4f} | "
                f"recall={valid_metrics['recall']:.4f} | "
                f"f1={valid_metrics['f1']:.4f}"
            )

            # Сохраняем лучшую модель фолда
            if valid_metrics["val_loss"] < best_val_loss:
                best_val_loss = valid_metrics["val_loss"]
                torch.save(model.state_dict(), best_path)
                print(f"Saved best model to {best_path}")

        # Сохраняем графики обучения по фолду
        plot_fold_history(history, fold)

        # =========================================================
        # Загружаем лучшую модель фолда и делаем предсказания
        # =========================================================
        best_model = build_model()
        state = torch.load(best_path, map_location=DEVICE)
        best_model.load_state_dict(state)

        # Метрики на validation для лучшей модели
        best_valid_metrics = predict_valid(
            best_model,
            valid_loader,
            criterion,
            threshold=0.5,
        )

        # Сохраняем OOF-вероятности для validation-части этого фолда
        val_fold_probs = pd.DataFrame({
            "image_id": best_valid_metrics["image_ids"],
            "prob_dirty": best_valid_metrics["probs"],
        })

        for _, row in val_fold_probs.iterrows():
            oof_df.loc[oof_df["image_id"] == row["image_id"], "prob_dirty"] = row["prob_dirty"]

        # Предсказания на test от текущего фолда
        test_fold_probs = predict_test_probs(best_model, test_loader).rename(
            columns={"prob_dirty": f"prob_dirty_fold_{fold}"}
        )
        test_probs_per_fold.append(test_fold_probs)

        # Сохраняем метрики фолда в список
        fold_row = {
            "fold": fold,
            "best_val_loss": best_valid_metrics["val_loss"],
            "accuracy_05": best_valid_metrics["accuracy"],
            "precision_05": best_valid_metrics["precision"],
            "recall_05": best_valid_metrics["recall"],
            "f1_05": best_valid_metrics["f1"],
            "confusion_matrix": json.dumps(
                best_valid_metrics["confusion_matrix"].tolist()
            ),
        }
        fold_metrics.append(fold_row)

        print(f"Fold {fold} best val_loss: {best_valid_metrics['val_loss']:.4f}")
        print(
            f"Fold {fold} metrics @0.5: "
            f"acc={best_valid_metrics['accuracy']:.4f}, "
            f"f1={best_valid_metrics['f1']:.4f}"
        )
        print("Fold confusion matrix:")
        print(best_valid_metrics["confusion_matrix"])

    # Проверяем, что все OOF-вероятности заполнены
    if oof_df["prob_dirty"].isna().any():
        raise ValueError("Some OOF probabilities are missing.")

    # =====================================================
    # Подбор лучшего threshold на OOF
    # =====================================================
    best_thr, best_acc, _ = search_best_threshold(
        oof_df["label"].values,
        oof_df["prob_dirty"].values,
    )

    # Предсказания при threshold = 0.5
    oof_df["pred_label_05"] = (oof_df["prob_dirty"] >= 0.5).astype(int)

    # Предсказания при лучшем OOF-threshold
    oof_df["pred_label_best_thr"] = (oof_df["prob_dirty"] >= best_thr).astype(int)

    # Текстовый класс для best threshold
    oof_df["pred_class_best_thr"] = oof_df["pred_label_best_thr"].map({
        0: "cleaned",
        1: "dirty",
    })

    # Флаг ошибки
    oof_df["is_error_best_thr"] = oof_df["label"] != oof_df["pred_label_best_thr"]

    # Сохраняем OOF-предсказания
    oof_df.to_csv(OUTPUT_DIR / "oof_predictions.csv", index=False)

    # =====================================================
    # Итоговые OOF-метрики
    # =====================================================
    oof_metrics = {
        "threshold_0.5": {
            "accuracy": float(
                accuracy_score(oof_df["label"], oof_df["pred_label_05"])
            ),
            "precision": float(
                precision_score(oof_df["label"], oof_df["pred_label_05"], zero_division=0)
            ),
            "recall": float(
                recall_score(oof_df["label"], oof_df["pred_label_05"], zero_division=0)
            ),
            "f1": float(
                f1_score(oof_df["label"], oof_df["pred_label_05"], zero_division=0)
            ),
            "confusion_matrix": confusion_matrix(
                oof_df["label"], oof_df["pred_label_05"]
            ).tolist(),
        },
        "best_threshold": float(best_thr),
        "best_threshold_accuracy": float(best_acc),
        "best_threshold_metrics": {
            "accuracy": float(
                accuracy_score(oof_df["label"], oof_df["pred_label_best_thr"])
            ),
            "precision": float(
                precision_score(
                    oof_df["label"],
                    oof_df["pred_label_best_thr"],
                    zero_division=0,
                )
            ),
            "recall": float(
                recall_score(
                    oof_df["label"],
                    oof_df["pred_label_best_thr"],
                    zero_division=0,
                )
            ),
            "f1": float(
                f1_score(
                    oof_df["label"],
                    oof_df["pred_label_best_thr"],
                    zero_division=0,
                )
            ),
            "confusion_matrix": confusion_matrix(
                oof_df["label"], oof_df["pred_label_best_thr"]
            ).tolist(),
        },
    }

    # Сохраняем OOF-метрики в json
    with open(OUTPUT_DIR / "oof_metrics.json", "w", encoding="utf-8") as f:
        json.dump(oof_metrics, f, ensure_ascii=False, indent=2)

    # Сохраняем таблицу метрик по фолдам
    pd.DataFrame(fold_metrics).to_csv(OUTPUT_DIR / "fold_metrics.csv", index=False)

    # =====================================================
    # Усреднение test-предсказаний по всем фолдам
    # =====================================================
    test_merged = test_probs_per_fold[0]

    for i in range(1, len(test_probs_per_fold)):
        test_merged = test_merged.merge(
            test_probs_per_fold[i],
            on="image_id",
            how="inner",
        )

    # Колонки вероятностей от каждого фолда
    prob_cols = [c for c in test_merged.columns if c.startswith("prob_dirty_fold_")]

    # Ensemble = средняя вероятность по фолдам
    test_merged["prob_dirty_mean"] = test_merged[prob_cols].mean(axis=1)

    # =====================================================
    # Два submission-файла
    # =====================================================

    # 1. Основной стабильный вариант с threshold = 0.5
    submission_05 = test_merged[["image_id"]].copy()
    submission_05["label"] = (test_merged["prob_dirty_mean"] >= 0.5).astype(int)
    submission_05 = submission_05.sort_values("image_id").reset_index(drop=True)
    submission_05.to_csv(OUTPUT_DIR / "submission_thr_050.csv", index=False)

    # 2. Вариант с лучшим threshold по OOF
    submission_best = test_merged[["image_id"]].copy()
    submission_best["label"] = (test_merged["prob_dirty_mean"] >= best_thr).astype(int)
    submission_best = submission_best.sort_values("image_id").reset_index(drop=True)
    submission_best.to_csv(OUTPUT_DIR / "submission_oof_best_thr.csv", index=False)

    # Сохраняем таблицу вероятностей по test
    test_merged.sort_values("image_id").to_csv(
        OUTPUT_DIR / "test_fold_probabilities.csv",
        index=False,
    )

    # Сохраняем только ошибки OOF для best threshold
    oof_df[oof_df["is_error_best_thr"]].to_csv(
        OUTPUT_DIR / "oof_errors_best_thr.csv",
        index=False,
    )

    # =====================================================
    # Финальный вывод в консоль
    # =====================================================
    print("\n" + "=" * 80)
    print("DONE")
    print("=" * 80)
    print("OOF metrics @0.5:")
    print(json.dumps(oof_metrics["threshold_0.5"], indent=2))
    print(f"Best threshold on OOF: {best_thr:.2f}")
    print("OOF metrics @best threshold:")
    print(json.dumps(oof_metrics["best_threshold_metrics"], indent=2))
    print(f"Submission 0.50 saved to: {OUTPUT_DIR / 'submission_thr_050.csv'}")
    print(f"Submission OOF-best-thr saved to: {OUTPUT_DIR / 'submission_oof_best_thr.csv'}")
    print(f"All files saved to: {OUTPUT_DIR}")


# =========================================================
# Точка входа
# =========================================================

if __name__ == "__main__":
    main()