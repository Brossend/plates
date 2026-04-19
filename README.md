# PlatesV2 - классификация тарелок на чистые и грязные

Проект для задачи бинарной классификации изображений тарелок (`cleaned` / `dirty`) на основе датасета **PlatesV2**.

Отчет в файле `report.md`

В репозитории есть:
- baseline-скрипт для обучения **1 фолда**;
- финальный скрипт для **4-fold CV**, OOF-оценки и генерации submission-файлов;
- сохранение графиков, метрик и предсказаний в отдельные папки.

---

## 1. Структура проекта

```text
plates/
├── plates.zip
├── plates_data/                   # появится после распаковки архива
├── plates_baseline_one_fold.py    # baseline: EDA + 1 fold
├── plates_final_cv.py             # финальный запуск: 4 фолда + submission
├── requirements.txt
├── outputs/                       # baseline-результаты
├── outputs_final/                 # финальные результаты
├── report.md                      # отчет
└── README.md
```

---

## 2. Требования

- Python 3.10+
- Windows / Linux / macOS
- Рекомендуется запускать в виртуальном окружении

---

## 3. Установка окружения

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Windows (cmd)

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Если `requirements.txt` ещё не готов, можно установить зависимости вручную:

```bash
pip install torch torchvision scikit-learn pandas matplotlib pillow tqdm
```

---

## 4. Подготовка данных

Положите архив `plates.zip` в корень проекта.

Скрипты автоматически распакуют архив в папку `plates_data/`.

Ожидаемая структура после распаковки:

```text
plates_data/
└── plates/
    ├── train/
    │   ├── cleaned/
    │   └── dirty/
    └── test/
```

---

## 5. Быстрый запуск baseline

Baseline нужен для:
- первичной проверки пайплайна;
- EDA;
- обучения **1 фолда**;
- получения первых графиков и ошибок валидации.

Запуск:

```bash
python plates_baseline_one_fold.py
```

Что создастся:
- `outputs/class_distribution.png`
- `outputs/sample_images.png`
- `outputs/image_size_stats.csv`
- `outputs/train_df_with_folds.csv`
- `outputs/best_effnet_b0_fold_0.pth`
- `outputs/training_curves.png`
- `outputs/valid_predictions.csv`
- `outputs/validation_errors.csv`

---

## 6. Финальный запуск

Финальный скрипт делает:
- `StratifiedKFold` на 4 фолда;
- обучение 4 моделей;
- сохранение лучших весов по каждому фолду;
- сбор OOF-предсказаний;
- расчёт итоговых метрик;
- усреднение предсказаний по фолдам;
- генерацию submission-файлов.

Запуск:

```bash
python plates_final_cv.py
```

---

## 7. Что сохраняется после финального запуска

Все артефакты сохраняются в папку:

```text
outputs_final/
```

Основные файлы:

- `best_effnet_b0_fold_0.pth`
- `best_effnet_b0_fold_1.pth`
- `best_effnet_b0_fold_2.pth`
- `best_effnet_b0_fold_3.pth`
- `class_distribution.png`
- `sample_images.png`
- `fold_0_curves.png`
- `fold_1_curves.png`
- `fold_2_curves.png`
- `fold_3_curves.png`
- `fold_metrics.csv`
- `oof_predictions.csv`
- `oof_metrics.json`
- `oof_errors_best_thr.csv`
- `threshold_search.csv`
- `test_fold_probabilities.csv`
- `submission_thr_050.csv`
- `submission_oof_best_thr.csv`

---

## 8. Краткое описание модели

Используемая архитектура:
- `EfficientNet-B0` с предобученными весами `ImageNet`

Подход:
- transfer learning;
- частичная разморозка последнего блока `features[7]`;
- новая классификационная голова:
  - `Dropout(0.35)`
  - `Linear(..., 1)`

Обучение:
- 4-fold `StratifiedKFold`
- оптимизатор `AdamW`
- scheduler `ReduceLROnPlateau`
- аугментации:
  - `RandomResizedCrop`
  - `RandomHorizontalFlip`
  - `RandomRotation`
  - `ColorJitter`

---

## 9. Если что-то не запускается

### Проблема: повторный запуск кода на Windows
Для `DataLoader` на Windows установлен:

```python
NUM_WORKERS = 0
```

Это сделано специально, чтобы избежать повторного запуска верхнеуровневого кода.

### Проблема: не скачиваются pretrained weights
Скрипт попробует использовать предобученные веса.
Если это не получится, он запустится с `weights=None`, но качество обычно будет хуже.

### Проблема: нет GPU
Проект можно запускать на CPU.
Именно так он и тестировался.

---

## 10. Полезная последовательность запуска

Рекомендуемый порядок:

1. Проверить окружение и зависимости
2. Положить `plates.zip` в корень проекта
3. Запустить baseline:
   ```bash
   python plates_baseline_one_fold.py
   ```
4. Проверить, что `outputs/` создался корректно
5. Запустить финальный пайплайн:
   ```bash
   python plates_final_cv.py
   ```

---

## 11. Итог

Проект реализует полный ML-пайплайн:
- анализ данных;
- предобработка;
- обучение модели;
- кросс-валидация;
- оценка качества;
- анализ ошибок;
- генерация submission-файлов.

Основной запуск:

```bash
python plates_final_cv.py
```
