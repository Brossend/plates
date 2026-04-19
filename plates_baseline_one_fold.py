# =========================================================
# PlatesV2: baseline-решение
# EDA + обучение одного фолда на EfficientNet-B0
# =========================================================
#
# Что делает этот скрипт:
# 1. Ищет архив plates.zip рядом со скриптом.
# 2. Распаковывает датасет в папку plates_data.
# 3. Строит train/test таблицы с путями к изображениям.
# 4. Выполняет EDA:
#    - распределение классов,
#    - примеры изображений,
#    - статистику размеров.
# 5. Делает StratifiedKFold-разбиение.
# 6. Берёт один выбранный фолд для baseline-обучения.
# 7. Обучает EfficientNet-B0 с pretrained-весами.
# 8. Сохраняет:
#    - лучшую модель,
#    - графики обучения,
#    - предсказания валидации,
#    - ошибки модели.
#
# Запуск:
# python plates_baseline_one_fold.py
#
# Архив plates.zip должен лежать рядом со скриптом.
# =========================================================

import os
import random
import zipfile
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm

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

SEED = 42                    # фиксируем seed для воспроизводимости
IMAGE_SIZE = 224             # размер изображения после resize
BATCH_SIZE = 8               # размер батча
NUM_WORKERS = 0              # для Windows лучше 0, чтобы не было повторного запуска скрипта
N_SPLITS = 4                 # количество фолдов в StratifiedKFold
CURRENT_FOLD = 0             # какой именно фолд использовать для baseline
EPOCHS = 12                  # число эпох обучения
LR = 1e-4                    # learning rate для optimizer
WEIGHT_DECAY = 1e-4          # L2-регуляризация в AdamW
SHOW_PLOTS = False           # если True, графики будут показываться на экране


# =========================================================
# Dataset-класс для загрузки изображений
# =========================================================

class PlatesDataset(Dataset):
    """
    Кастомный Dataset для работы с изображениями тарелок.

    На вход получает DataFrame, в котором уже есть:
    - image_path: путь к картинке
    - image_id: id изображения
    - label: метка класса (если это train/valid)

    Если is_test=True:
    - возвращает только изображение и image_id

    Если is_test=False:
    - возвращает изображение, label и image_id
    """

    def __init__(self, df: pd.DataFrame, transform=None, is_test: bool = False):
        # Сбрасываем индекс, чтобы безопасно брать строки по idx
        self.df = df.reset_index(drop=True)

        # Трансформации torchvision
        self.transform = transform

        # Флаг: это тестовый набор или нет
        self.is_test = is_test

    def __len__(self):
        # Длина датасета = число строк в таблице
        return len(self.df)

    def __getitem__(self, idx: int):
        # Берём одну строку таблицы
        row = self.df.iloc[idx]

        # Загружаем изображение и приводим к RGB
        image = Image.open(row["image_path"]).convert("RGB")

        # Если трансформации заданы — применяем
        if self.transform is not None:
            image = self.transform(image)

        # Для теста меток нет, возвращаем только изображение и id
        if self.is_test:
            return image, row["image_id"]

        # Для train/valid возвращаем ещё и label
        label = torch.tensor(row["label"], dtype=torch.float32)
        return image, label, row["image_id"]


# =========================================================
# Фиксация seed для воспроизводимости
# =========================================================

def seed_everything(seed: int = 42):
    """
    Фиксирует random seed во всех основных библиотеках,
    чтобы результаты были максимально воспроизводимыми.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.manual_seed(seed)

    # Если есть CUDA — фиксируем ещё и там
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Настройки cudnn для воспроизводимости
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =========================================================
# Вспомогательная функция для сохранения/показа графиков
# =========================================================

def plot_or_save(fig, save_path: Path, show_plots: bool = False):
    """
    Сохраняет matplotlib figure в файл.
    При show_plots=True дополнительно показывает график.
    """
    fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show_plots:
        plt.show()
    else:
        plt.close(fig)


# =========================================================
# Построение train/test DataFrame
# =========================================================

def build_dataframes(train_dir: Path, test_dir: Path):
    """
    Формирует два DataFrame:
    - train_df: пути к train-изображениям + label
    - test_df: пути к test-изображениям без label
    """

    # Явно задаём соответствие класса и числовой метки
    class_to_idx = {
        "cleaned": 0,
        "dirty": 1,
    }

    train_rows = []

    # Проходим по train-классам
    for class_name, label in class_to_idx.items():
        class_dir = train_dir / class_name

        # Берём все jpg-файлы в папке класса
        for img_path in sorted(class_dir.glob("*.jpg")):
            train_rows.append(
                {
                    "image_path": str(img_path),  # полный путь до картинки
                    "image_id": img_path.stem,    # id картинки = имя файла без расширения
                    "class_name": class_name,     # текстовый класс
                    "label": label,               # числовая метка
                }
            )

    # Собираем train DataFrame
    train_df = pd.DataFrame(train_rows)

    # Для test собираем только пути
    test_df = pd.DataFrame(
        {
            "image_path": [str(p) for p in sorted(test_dir.glob("*.jpg"))]
        }
    )

    # image_id для test тоже достаём из имени файла
    test_df["image_id"] = test_df["image_path"].map(lambda x: Path(x).stem)

    return train_df, test_df


# =========================================================
# EDA: распределение классов, примеры, размеры изображений
# =========================================================

def save_eda(train_df: pd.DataFrame, output_dir: Path, show_plots: bool = False):
    """
    Выполняет базовый разведочный анализ данных:
    1. Строит график распределения классов.
    2. Сохраняет примеры изображений.
    3. Считает размеры изображений и сохраняет в CSV.
    """

    # ---------- 1. Распределение классов ----------
    fig = plt.figure(figsize=(5, 3))
    train_df["class_name"].value_counts().plot(kind="bar")
    plt.title("Class distribution")
    plt.xticks(rotation=0)
    plot_or_save(fig, output_dir / "class_distribution.png", show_plots)

    # ---------- 2. Примеры изображений ----------
    # Берём 4 случайных cleaned и 4 случайных dirty
    sample_clean = train_df[train_df["class_name"] == "cleaned"].sample(
        4, random_state=SEED
    )
    sample_dirty = train_df[train_df["class_name"] == "dirty"].sample(
        4, random_state=SEED
    )

    # Объединяем в одну таблицу для удобного показа
    samples = pd.concat([sample_clean, sample_dirty]).reset_index(drop=True)

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, (_, row) in zip(axes.flatten(), samples.iterrows()):
        img = Image.open(row["image_path"]).convert("RGB")
        ax.imshow(img)
        ax.set_title(row["class_name"])
        ax.axis("off")

    plt.suptitle("Sample images")
    plt.tight_layout()
    plot_or_save(fig, output_dir / "sample_images.png", show_plots)

    # ---------- 3. Размеры изображений ----------
    sizes = []
    for path in train_df["image_path"]:
        w, h = Image.open(path).size
        sizes.append((w, h))

    size_df = pd.DataFrame(sizes, columns=["width", "height"])

    # Сохраняем размеры в CSV
    size_df.to_csv(output_dir / "image_size_stats.csv", index=False)

    # Печатаем статистику размеров в консоль
    print(size_df.describe())


# =========================================================
# Разметка фолдов через StratifiedKFold
# =========================================================

def make_folds(train_df: pd.DataFrame):
    """
    Создаёт колонку fold в train_df.
    Используется StratifiedKFold, чтобы в каждом фолде
    сохранялся баланс классов.
    """
    skf = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    train_df = train_df.copy()
    train_df["fold"] = -1

    # split возвращает индексы train/valid, нам нужны val_idx
    for fold, (_, val_idx) in enumerate(skf.split(train_df, train_df["label"])):
        train_df.loc[val_idx, "fold"] = fold

    return train_df


# =========================================================
# Трансформации для train и validation
# =========================================================

def get_transforms():
    """
    Возвращает две цепочки трансформаций:
    - train_transform: с аугментациями
    - valid_transform: без аугментаций, только resize + normalize
    """

    # Статистики ImageNet для нормализации
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    # Аугментации для train
    train_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=12),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.15,
                hue=0.02,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )

    # Для validation никаких случайных искажений не делаем
    valid_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )

    return train_transform, valid_transform


# =========================================================
# Создание модели EfficientNet-B0
# =========================================================

def create_model(device: str):
    """
    Создаёт EfficientNet-B0.
    Пытается загрузить pretrained-веса ImageNet.
    Если не получилось — использует случайную инициализацию.

    Голова классификации меняется на один выходной логит,
    потому что задача бинарная.
    """
    try:
        weights = EfficientNet_B0_Weights.DEFAULT
        model = efficientnet_b0(weights=weights)
        print("Loaded EfficientNet-B0 with pretrained weights")
    except Exception as e:
        print(f"Could not load pretrained weights: {e}")
        print("Falling back to random initialization")
        model = efficientnet_b0(weights=None)

    # У EfficientNet-B0 классификатор — это Sequential,
    # второй слой там Linear. Меняем его на Linear(..., 1)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 1)

    return model.to(device)


# =========================================================
# Обучение одной эпохи
# =========================================================

def train_one_epoch(model, loader, optimizer, criterion, device, scaler, use_amp: bool):
    """
    Обучает модель одну эпоху.

    Параметры:
    - model: модель
    - loader: train DataLoader
    - optimizer: оптимизатор
    - criterion: функция потерь
    - device: cpu/cuda
    - scaler: GradScaler для mixed precision
    - use_amp: использовать ли autocast и GradScaler
    """
    model.train()
    running_loss = 0.0

    for images, labels, _ in tqdm(loader, desc="train", leave=False):
        images = images.to(device)
        labels = labels.to(device).unsqueeze(1)  # делаем shape [batch, 1]

        optimizer.zero_grad(set_to_none=True)

        # Если есть CUDA, можно использовать mixed precision
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", enabled=True)
            if use_amp
            else nullcontext()
        )

        with amp_ctx:
            logits = model(images)
            loss = criterion(logits, labels)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * images.size(0)

    # Средний loss по эпохе
    return running_loss / len(loader.dataset)


# =========================================================
# Валидация одной эпохи
# =========================================================

@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device, use_amp: bool):
    """
    Считает метрики на validation-наборе:
    - val_loss
    - accuracy
    - precision
    - recall
    - f1
    - confusion matrix

    Также возвращает вероятности и предсказания по каждому объекту.
    """
    model.eval()

    running_loss = 0.0
    all_labels = []
    all_probs = []
    all_preds = []
    all_ids = []

    for images, labels, image_ids in tqdm(loader, desc="valid", leave=False):
        images = images.to(device)
        labels = labels.to(device).unsqueeze(1)

        amp_ctx = (
            torch.amp.autocast(device_type="cuda", enabled=True)
            if use_amp
            else nullcontext()
        )

        with amp_ctx:
            logits = model(images)
            loss = criterion(logits, labels)

        # Вероятность положительного класса (dirty)
        probs = torch.sigmoid(logits)

        # Порог 0.5 для перевода вероятности в класс
        preds = (probs >= 0.5).float()

        running_loss += loss.item() * images.size(0)

        all_labels.extend(labels.cpu().numpy().ravel().tolist())
        all_probs.extend(probs.cpu().numpy().ravel().tolist())
        all_preds.extend(preds.cpu().numpy().ravel().tolist())
        all_ids.extend(image_ids)

    return {
        "val_loss": running_loss / len(loader.dataset),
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
# Сохранение графиков обучения
# =========================================================

def save_training_curves(history: dict, output_dir: Path, show_plots: bool = False):
    """
    Строит и сохраняет графики:
    - train_loss / val_loss
    - accuracy / f1 / recall
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # График loss
    axes[0].plot(history["train_loss"], label="train_loss")
    axes[0].plot(history["val_loss"], label="val_loss")
    axes[0].set_title("Loss")
    axes[0].legend()

    # График метрик
    axes[1].plot(history["accuracy"], label="accuracy")
    axes[1].plot(history["f1"], label="f1")
    axes[1].plot(history["recall"], label="recall")
    axes[1].set_title("Validation metrics")
    axes[1].legend()

    plt.tight_layout()
    plot_or_save(fig, output_dir / "training_curves.png", show_plots)


# =========================================================
# Сохранение предсказаний и ошибок валидации
# =========================================================

def save_validation_errors(
    valid_fold_df: pd.DataFrame,
    best_valid_metrics: dict,
    output_dir: Path,
    show_plots: bool = False,
):
    """
    Сохраняет:
    - все предсказания на validation
    - только ошибки модели
    - примеры ошибочных изображений

    Это полезно для анализа того, где именно модель ошибается.
    """
    idx_to_class = {0: "cleaned", 1: "dirty"}

    valid_results = valid_fold_df.copy().reset_index(drop=True)
    valid_results["prob_dirty"] = best_valid_metrics["probs"]
    valid_results["pred_label"] = [int(x) for x in best_valid_metrics["preds"]]
    valid_results["pred_class"] = valid_results["pred_label"].map(idx_to_class)
    valid_results["is_error"] = valid_results["label"] != valid_results["pred_label"]

    # Сохраняем все предсказания
    valid_results.to_csv(output_dir / "valid_predictions.csv", index=False)

    # Отбираем только ошибки
    errors_df = valid_results[valid_results["is_error"]].copy()
    errors_df.to_csv(output_dir / "validation_errors.csv", index=False)

    print("Validation errors:", len(errors_df))

    if len(errors_df) > 0:
        # Печатаем первые ошибки в консоль
        print(
            errors_df[
                ["image_id", "class_name", "pred_class", "prob_dirty"]
            ].head(10).to_string(index=False)
        )

        # Визуализируем несколько ошибок
        show_n = min(6, len(errors_df))
        fig, axes = plt.subplots(1, show_n, figsize=(4 * show_n, 4))

        if show_n == 1:
            axes = [axes]

        for ax, (_, row) in zip(axes, errors_df.head(show_n).iterrows()):
            img = Image.open(row["image_path"]).convert("RGB")
            ax.imshow(img)
            ax.set_title(
                f"true={row['class_name']}\npred={row['pred_class']}\np={row['prob_dirty']:.2f}"
            )
            ax.axis("off")

        plt.tight_layout()
        plot_or_save(fig, output_dir / "validation_error_examples.png", show_plots)


# =========================================================
# Главная функция
# =========================================================

def main():
    # Фиксируем seed в самом начале
    seed_everything(SEED)

    # Определяем устройство
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # AMP используем только на CUDA
    use_amp = torch.cuda.is_available()

    # Пытаемся получить путь до текущего файла
    # Если скрипт запускается в нестандартной среде — используем cwd
    try:
        base_dir = Path(__file__).resolve().parent
    except NameError:
        base_dir = Path.cwd()

    # Пути проекта
    zip_path = base_dir / "plates.zip"
    extract_dir = base_dir / "plates_data"
    output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("DEVICE:", device)
    print("BASE_DIR:", base_dir)
    print("ZIP_PATH:", zip_path)

    # Проверяем, что архив существует
    if not zip_path.exists():
        raise FileNotFoundError(f"Archive not found: {zip_path}")

    # Если данные ещё не распакованы — распаковываем
    if not extract_dir.exists():
        extract_dir.mkdir(parents=True, exist_ok=True)
        print("Extracting archive...")

        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [
                m for m in zf.namelist()
                if "__MACOSX" not in m and ".DS_Store" not in m
            ]
            zf.extractall(extract_dir, members)

        print("Extraction finished")

    # Путь до корня датасета
    root = extract_dir / "plates"
    train_dir = root / "train"
    test_dir = root / "test"

    # Проверяем, что нужные папки есть
    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(
            f"Dataset folders not found. Expected: {train_dir} and {test_dir}"
        )

    # Собираем таблицы train/test
    train_df, test_df = build_dataframes(train_dir, test_dir)

    print("train shape:", train_df.shape)
    print(train_df.head())
    print("test shape:", test_df.shape)
    print(train_df["class_name"].value_counts())

    # Выполняем EDA и сохраняем артефакты
    save_eda(train_df, output_dir, SHOW_PLOTS)

    # Размечаем фолды
    train_df = make_folds(train_df)
    print(train_df.groupby(["fold", "class_name"]).size())

    # Сохраняем таблицу с фолдами
    train_df.to_csv(output_dir / "train_df_with_folds.csv", index=False)

    # Берём один фолд как validation, остальные — как train
    train_fold_df = train_df[train_df["fold"] != CURRENT_FOLD].copy()
    valid_fold_df = train_df[train_df["fold"] == CURRENT_FOLD].copy()

    print("train fold:", train_fold_df.shape)
    print(train_fold_df["class_name"].value_counts())
    print("valid fold:", valid_fold_df.shape)
    print(valid_fold_df["class_name"].value_counts())

    # Трансформации
    train_transform, valid_transform = get_transforms()

    # Датасеты
    train_dataset = PlatesDataset(train_fold_df, transform=train_transform)
    valid_dataset = PlatesDataset(valid_fold_df, transform=valid_transform)

    # DataLoader для train
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    # DataLoader для valid
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    # Создаём модель
    model = create_model(device)

    # Для бинарной классификации используем BCEWithLogitsLoss:
    # модель выдаёт логиты, а loss сама применяет sigmoid внутри
    criterion = nn.BCEWithLogitsLoss()

    # AdamW — хороший baseline-оптимизатор для transfer learning
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    # Scheduler уменьшает learning rate, если F1 перестаёт улучшаться
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    # GradScaler нужен только для mixed precision на CUDA
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # История обучения для графиков
    history = {
        "train_loss": [],
        "val_loss": [],
        "accuracy": [],
        "precision": [],
        "recall": [],
        "f1": [],
    }

    best_f1 = -1.0
    best_valid_metrics = None
    best_path = output_dir / f"best_effnet_b0_fold_{CURRENT_FOLD}.pth"

    # =====================================================
    # Основной цикл обучения
    # =====================================================
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            scaler,
            use_amp,
        )

        valid_metrics = validate_one_epoch(
            model,
            valid_loader,
            criterion,
            device,
            use_amp,
        )

        # Обновляем scheduler по F1 validation
        scheduler.step(valid_metrics["f1"])

        # Сохраняем историю
        history["train_loss"].append(train_loss)
        history["val_loss"].append(valid_metrics["val_loss"])
        history["accuracy"].append(valid_metrics["accuracy"])
        history["precision"].append(valid_metrics["precision"])
        history["recall"].append(valid_metrics["recall"])
        history["f1"].append(valid_metrics["f1"])

        # Лог в консоль
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={valid_metrics['val_loss']:.4f} | "
            f"acc={valid_metrics['accuracy']:.4f} | "
            f"precision={valid_metrics['precision']:.4f} | "
            f"recall={valid_metrics['recall']:.4f} | "
            f"f1={valid_metrics['f1']:.4f}"
        )

        # Сохраняем лучшую модель по F1
        if valid_metrics["f1"] > best_f1:
            best_f1 = valid_metrics["f1"]
            best_valid_metrics = valid_metrics
            torch.save(model.state_dict(), best_path)
            print(f"Saved best model to {best_path}")

    # Защита от случая, если по каким-то причинам best_valid_metrics не сохранились
    if best_valid_metrics is None:
        raise RuntimeError("Training finished, but no best validation metrics were saved")

    print("Best F1:", best_f1)
    print("Best confusion matrix:\n", best_valid_metrics["confusion_matrix"])

    # Сохраняем графики обучения
    save_training_curves(history, output_dir, SHOW_PLOTS)

    # Сохраняем ошибки и примеры ошибочных изображений
    save_validation_errors(valid_fold_df, best_valid_metrics, output_dir, SHOW_PLOTS)

    print("Done. Files saved in:", output_dir)


# =========================================================
# Точка входа
# =========================================================

if __name__ == "__main__":
    main()