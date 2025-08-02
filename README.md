# Домашнее задание № 2: Первая модель — учимся оценивать качество

Построение pipeline для обучения классификационной модели, генерации торговых сигналов и оценки торговой стратегии на исторических данных.

## 🎯 Цель задания

Построить полный pipeline, включающий:
- ✅ Обучение классификационной модели на финансовых данных
- ✅ Генерацию торговых сигналов на основе прогноза модели  
- ✅ Оценку стратегии на исторических данных (бэктест)
- ✅ Расчет метрик качества: доходность, просадка, Sharpe Ratio и метрики классификации

## 📋 Структура решения

```
second_hw/
├── hw2_solution.py      # Полное решение задания
├── main.py              # Универсальная точка входа
├── data_loader.py       # Модуль загрузки данных
├── requirements.txt     # Python зависимости  
├── venv_second_hw/      # Virtual environment with dependencies
├── README.md            # Документация
├── QUICK_START.md       # Быстрый старт для руководителя
├── charts/              # Generated chart files (PNG)
└── materials/           # Course materials
```

## 🚀 Быстрый запуск

### Setup and Run
1. Navigate to project directory:
   ```bash
   cd second_hw
   ```

2. Activate virtual environment:
   ```bash
   source venv_second_hw/bin/activate  # On macOS/Linux
   # Or on Windows: venv_second_hw\Scripts\activate
   ```

3. Run the project:
   ```bash
   python main.py
   ```

4. When finished, deactivate virtual environment:
   ```bash
   deactivate
   ```

> **Note**: The virtual environment `venv_second_hw` is already created and configured with all dependencies.

## 📊 Реализованные компоненты

### Часть 1: Подготовка данных
- ✅ Самостоятельная загрузка данных OHLCV через yfinance
- ✅ Добавление технических индикаторов:
  - Скользящие средние (SMA, EMA)
  - RSI, MACD, Bollinger Bands
  - Фурье и Вейвлет сигналы
- ✅ Создание бинарного таргета с учетом порогового значения и комиссии

### Часть 2: Обучение модели
- ✅ Разделение на train/test с учетом временной последовательности
- ✅ Обучение классификационных моделей:
  - Logistic Regression
  - Random Forest Classifier
  - SVM Classifier
- ✅ Выбор лучшей модели по F1-score

### Часть 3: Построение стратегии
- ✅ Формирование торговых сигналов на основе прогноза
- ✅ Построение доходности с учетом комиссии
- ✅ Избежание lookahead bias (сдвиг сигналов)

### Часть 4: Оценка стратегии
- ✅ **Метрики стратегии**: Total Return, Sharpe Ratio, Max Drawdown
- ✅ **Метрики модели**: Accuracy, Precision, Recall, F1-score
- ✅ Сравнение с Buy-and-Hold стратегией

### Визуализация
- ✅ **Equity Curve**: сравнение ML стратегии с рынком
- ✅ **График цены с сигналами**: отображение точек покупки
- ✅ **Confusion Matrix**: оценка качества классификации

## 📈 Результаты

После выполнения скрипта вы получите:

1. **Итоговую таблицу метрик** с сравнением стратегии и рынка
2. **Графики**:
   - Equity curve (кумулятивная доходность)
   - Цена инструмента с торговыми сигналами
   - Confusion matrix лучшей модели
3. **Детальный отчет** с ключевыми показателями

## 🔧 Технические особенности

- **Данные**: Автоматическая загрузка данных AAPL (1 год) через yfinance
- **Резервный вариант**: При недоступности AAPL загружается BTC-USD
- **Таргет**: Бинарная классификация с формулой `target = (close[t+N]/close[t] - 1) > threshold + commission`
- **Горизонт прогноза**: 5 дней
- **Комиссия**: 0.1% за сделку
- **Пороговое значение**: 1% минимальная доходность

## 📚 Материалы

В папке `materials/` находятся:
- PDF с заданием
- Jupyter notebook с примерами
- Готовые скрипты для изучения
- Графики и диаграммы

## 🎓 OTUS ML Course

Проект создан в рамках курса Machine Learning от OTUS. 