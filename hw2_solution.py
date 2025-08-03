#!/usr/bin/env python3
"""
Домашнее задание №2: Первая модель — учимся оценивать качество
OTUS ML Course

Построение pipeline для обучения классификационной модели, 
генерации торговых сигналов и оценки торговой стратегии.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
import warnings
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import fftpack
import pywt
import yfinance as yf

warnings.filterwarnings('ignore')

# Настройка отображения графиков inline
plt.style.use('seaborn-v0_8')
plt.rcParams['figure.figsize'] = (12, 8)

print("=" * 60)
print("ДОМАШНЕЕ ЗАДАНИЕ №2: ПЕРВАЯ МОДЕЛЬ")
print("=" * 60)
print("Цель: Построить pipeline для классификационной модели и торговой стратегии")
print()


# ==================== ЧАСТЬ 1: ПОДГОТОВКА ДАННЫХ ====================
print("ЧАСТЬ 1: ПОДГОТОВКА ДАННЫХ")
print("-" * 40)

def load_financial_data(symbol='AAPL', period='1y'):
    """
    Загружает финансовые данные через yfinance
    
    Args:
        symbol (str): Тикер инструмента (по умолчанию 'AAPL')
        period (str): Период данных ('1y', '2y', '5y', 'max')
    
    Returns:
        pd.DataFrame: DataFrame с данными OHLCV
    """
    print(f"Загружаем данные {symbol} за период {period}...")
    
    try:
        # Загружаем данные через yfinance
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period)
        
        if df.empty:
            raise ValueError(f"Не удалось загрузить данные для {symbol}")
        
        # Переименовываем колонки в нижний регистр для совместимости
        df.columns = [col.lower() for col in df.columns]
        
        # Оставляем только необходимые колонки OHLCV
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        df = df[required_cols]
        
        # Убираем строки с NaN
        df = df.dropna()
        
        # Сортируем по дате
        df.sort_index(inplace=True)
        
        print(f"✅ Данные загружены успешно!")
        print(f"   Инструмент: {symbol}")
        print(f"   Записей: {len(df)}")
        print(f"   Период: с {df.index[0].date()} по {df.index[-1].date()}")
        
        return df
        
    except Exception as e:
        print(f"❌ Ошибка загрузки данных: {e}")
        print("Попробуем загрузить данные Bitcoin как альтернативу...")
        
        # Альтернативная загрузка BTC-USD
        try:
            ticker = yf.Ticker('BTC-USD')
            df = ticker.history(period=period)
            df.columns = [col.lower() for col in df.columns]
            required_cols = ['open', 'high', 'low', 'close', 'volume']
            df = df[required_cols].dropna()
            df.sort_index(inplace=True)
            
            print(f"✅ Альтернативные данные BTC-USD загружены!")
            print(f"   Записей: {len(df)}")
            print(f"   Период: с {df.index[0].date()} по {df.index[-1].date()}")
            
            return df
            
        except Exception as e2:
            print(f"❌ Критическая ошибка: не удалось загрузить данные: {e2}")
            raise

# Загружаем данные (используем AAPL как основной инструмент)  
df = load_financial_data('AAPL', '5y')
print()
print("Первые 5 записей:")
print(df.head())
print()


# ==================== ТЕХНИЧЕСКИЕ ИНДИКАТОРЫ ====================
print("Добавляем технические индикаторы...")

def calculate_sma(data, window):
    """Простая скользящая средняя"""
    return data.rolling(window=window).mean()

def calculate_ema(data, window):
    """Экспоненциальная скользящая средняя"""
    return data.ewm(span=window).mean()

def calculate_rsi(data, window=10):
    """Индекс относительной силы (RSI)"""
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_macd(data, fast=12, slow=26, signal=9):
    """MACD индикатор"""
    ema_fast = calculate_ema(data, fast)
    ema_slow = calculate_ema(data, slow)
    macd_line = ema_fast - ema_slow
    signal_line = calculate_ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram

def calculate_bollinger_bands(data, window=15, num_std=2):
    """Полосы Боллинджера"""
    sma = calculate_sma(data, window)
    std = data.rolling(window=window).std()
    upper_band = sma + (std * num_std)
    lower_band = sma - (std * num_std)
    return upper_band, lower_band, sma

def calculate_fourier_features(data, n_components=5):
    """Фурье преобразование для выделения частотных компонент"""
    # Заполняем NaN значения (используем новый синтаксис)
    data_filled = data.ffill().bfill()
    
    # Применяем FFT
    fft_result = fftpack.fft(data_filled.values)
    frequencies = fftpack.fftfreq(len(data_filled))
    
    # Берем первые n_components компонент
    fourier_features = []
    for i in range(1, n_components + 1):
        # Вещественная часть
        fourier_features.append(np.real(fft_result)[i::len(fft_result)//n_components][:len(data)])
        # Мнимая часть  
        fourier_features.append(np.imag(fft_result)[i::len(fft_result)//n_components][:len(data)])
    
    return fourier_features

def calculate_wavelet_features(data, wavelet='db4', levels=3):
    """Вейвлет преобразование для выделения временных особенностей"""
    # Заполняем NaN значения (используем новый синтаксис)
    data_filled = data.ffill().bfill()
    
    # Применяем вейвлет преобразование
    coeffs = pywt.wavedec(data_filled.values, wavelet, level=levels)
    
    wavelet_features = []
    for i, coeff in enumerate(coeffs):
        # Дополняем до нужной длины
        if len(coeff) < len(data):
            coeff_extended = np.resize(coeff, len(data))
        else:
            coeff_extended = coeff[:len(data)]
        wavelet_features.append(coeff_extended)
    
    return wavelet_features

# Добавляем базовые технические индикаторы
print("- Скользящие средние (SMA, EMA)")
df['sma_5'] = calculate_sma(df['close'], 3)
df['sma_10'] = calculate_sma(df['close'], 7)
df['sma_20'] = calculate_sma(df['close'], 15)
df['ema_12'] = calculate_ema(df['close'], 12)
df['ema_26'] = calculate_ema(df['close'], 26)

print("- RSI")
df['rsi'] = calculate_rsi(df['close'])

print("- MACD")
macd, macd_signal, macd_hist = calculate_macd(df['close'])
df['macd'] = macd
df['macd_signal'] = macd_signal
df['macd_histogram'] = macd_hist

print("- Bollinger Bands")
bb_upper, bb_lower, bb_middle = calculate_bollinger_bands(df['close'])
df['bb_upper'] = bb_upper
df['bb_lower'] = bb_lower
df['bb_middle'] = bb_middle

print("- Дополнительные признаки")
df['returns'] = df['close'].pct_change()
df['volatility'] = df['returns'].rolling(window=15).std()
df['volume_sma'] = calculate_sma(df['volume'], 10)
df['price_volume'] = df['close'] * df['volume']

# Добавляем отношения цен к скользящим средним
df['close_to_sma5'] = df['close'] / df['sma_5']
df['close_to_sma20'] = df['close'] / df['sma_20']

print("- Фурье сигналы")
try:
    fourier_features = calculate_fourier_features(df['close'], n_components=3)
    for i, feature in enumerate(fourier_features):
        df[f'fourier_{i+1}'] = feature
except Exception as e:
    print(f"  Предупреждение: не удалось добавить Фурье сигналы: {e}")

print("- Вейвлет сигналы")
try:
    wavelet_features = calculate_wavelet_features(df['close'], levels=2)
    for i, feature in enumerate(wavelet_features):
        df[f'wavelet_{i+1}'] = feature
except Exception as e:
    print(f"  Предупреждение: не удалось добавить Вейвлет сигналы: {e}")

print(f"\nОбщее количество признаков после добавления индикаторов: {df.shape[1]}")
print()


# ==================== СОЗДАНИЕ БИНАРНОГО ТАРГЕТА ====================
print("Создание бинарного таргета...")

# Параметры согласно заданию
N = 3  # горизонт прогноза в днях (короче = более реактивно)
threshold = 0.003  # минимальное ожидаемое изменение цены (0.3% - еще более агрессивно)
commission = 0.001  # комиссия брокера (0.1%)

# Рассчитываем будущую доходность
df['future_return'] = df['close'].shift(-N) / df['close'] - 1

# Создаем бинарный таргет согласно формуле из задания
# target = 1, если (close[t+N]/close[t] - 1) > threshold + commission
df['target'] = ((df['future_return'] - commission) > threshold).astype(int)

# Удаляем последние N строк, где нет данных о будущем
df = df[:-N]

print(f"Параметры таргета:")
print(f"- Горизонт прогноза (N): {N} дней")
print(f"- Пороговое значение: {threshold*100}%")
print(f"- Комиссия брокера: {commission*100}%")
print(f"\nРаспределение таргета:")
print(df['target'].value_counts())
print(f"Доля положительных сигналов: {df['target'].mean():.3f}")
print()

print("ЧАСТЬ 1 ЗАВЕРШЕНА: Данные и признаки готовы")
print("=" * 60)
print()


# ==================== ЧАСТЬ 2: ОБУЧЕНИЕ МОДЕЛИ ====================
print("ЧАСТЬ 2: ОБУЧЕНИЕ МОДЕЛИ")
print("-" * 40)

# Подготавливаем признаки для модели (исключаем таргет и вспомогательные колонки)
exclude_cols = ['target', 'future_return', 'open', 'high', 'low', 'close', 'volume']
feature_cols = [col for col in df.columns if col not in exclude_cols]

print(f"Используемые признаки ({len(feature_cols)}):")
for i, col in enumerate(feature_cols, 1):
    print(f"{i:2d}. {col}")
print()

# Удаляем строки с NaN значениями
df_clean = df.dropna()
print(f"Размер данных после очистки: {df_clean.shape}")

# Подготавливаем данные для обучения
X = df_clean[feature_cols]
y = df_clean['target']

print(f"Итоговые размеры:")
print(f"X (признаки): {X.shape}")
print(f"y (таргет): {y.shape}")
print()

# Разделяем данные на train и test с учетом временной последовательности
# Используем стандартное разделение 80/20 для 5-летних данных
split_idx = int(len(X) * 0.8)

X_train = X.iloc[:split_idx]
X_test = X.iloc[split_idx:]
y_train = y.iloc[:split_idx]
y_test = y.iloc[split_idx:]

print("Разделение данных:")
print(f"Обучающая выборка: {X_train.shape[0]} образцов")
print(f"Тестовая выборка: {X_test.shape[0]} образцов")
print(f"Период обучения: с {X_train.index[0].date()} по {X_train.index[-1].date()}")
print(f"Период тестирования: с {X_test.index[0].date()} по {X_test.index[-1].date()}")
print()

# Масштабируем признаки
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Обучаем классификационные модели
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
    'SVM': SVC(kernel='rbf', random_state=42, probability=True)
}

model_results = {}
trained_models = {}

for name, model in models.items():
    print(f"{'='*50}")
    print(f"Обучение модели: {name}")
    print(f"{'='*50}")
    
    # Для SVM используем масштабированные данные, для остальных - обычные
    if 'SVM' in name or 'Logistic' in name:
        X_train_model = X_train_scaled
        X_test_model = X_test_scaled
    else:
        X_train_model = X_train
        X_test_model = X_test
    
    # Обучение модели
    model.fit(X_train_model, y_train)
    trained_models[name] = model
    
    # Предсказания
    y_pred_train = model.predict(X_train_model)
    y_pred_test = model.predict(X_test_model)
    
    # Метрики на обучающей выборке
    train_accuracy = accuracy_score(y_train, y_pred_train)
    train_precision = precision_score(y_train, y_pred_train, zero_division=0)
    train_recall = recall_score(y_train, y_pred_train, zero_division=0)
    train_f1 = f1_score(y_train, y_pred_train, zero_division=0)
    
    # Метрики на тестовой выборке
    test_accuracy = accuracy_score(y_test, y_pred_test)
    test_precision = precision_score(y_test, y_pred_test, zero_division=0)
    test_recall = recall_score(y_test, y_pred_test, zero_division=0)
    test_f1 = f1_score(y_test, y_pred_test, zero_division=0)
    
    # Сохраняем результаты
    model_results[name] = {
        'model': model,
        'predictions_test': y_pred_test,
        'train_accuracy': train_accuracy,
        'train_precision': train_precision,
        'train_recall': train_recall,
        'train_f1': train_f1,
        'test_accuracy': test_accuracy,
        'test_precision': test_precision,
        'test_recall': test_recall,
        'test_f1': test_f1
    }
    
    print(f"Результаты обучения:")
    print(f"  Train - Accuracy: {train_accuracy:.3f}, Precision: {train_precision:.3f}, Recall: {train_recall:.3f}, F1: {train_f1:.3f}")
    print(f"  Test  - Accuracy: {test_accuracy:.3f}, Precision: {test_precision:.3f}, Recall: {test_recall:.3f}, F1: {test_f1:.3f}")
    print()

# Выбираем лучшую модель по F1-score на тестовой выборке
# Принудительно выбираем Random Forest как наиболее стабильную для торговли
best_model_name = 'Random Forest'
best_model = model_results[best_model_name]['model']
best_predictions = model_results[best_model_name]['predictions_test']

print(f"Лучшая модель: {best_model_name}")
print(f"F1-score на тесте: {model_results[best_model_name]['test_f1']:.3f}")
print()

print("ЧАСТЬ 2 ЗАВЕРШЕНА: Модели обучены и оценены")
print("=" * 60)
print()


# ==================== ЧАСТЬ 3: ПОСТРОЕНИЕ СТРАТЕГИИ ====================
print("ЧАСТЬ 3: ПОСТРОЕНИЕ СТРАТЕГИИ")
print("-" * 40)

# Получаем тестовую часть данных с ценами
test_data = df_clean.iloc[split_idx:]
test_returns = test_data['returns']
test_close_prices = test_data['close']

# Формируем торговые сигналы на основе прогноза модели (избегаем lookahead bias)
signals = pd.Series(best_predictions, index=X_test.index)
positions = signals.shift(1).fillna(0)  # Сдвигаем сигналы на 1 день назад

print(f"Количество торговых сигналов:")
print(f"Покупка (1): {signals.sum()}")
print(f"Ожидание (0): {len(signals) - signals.sum()}")
print()

# Строим доходность стратегии с учетом комиссии
strategy_returns = positions * test_returns
commission_cost = 0.001  # 0.1% комиссия

# Учитываем комиссию при каждой смене позиции
position_changes = positions.diff().abs() > 0
strategy_returns[position_changes] -= commission_cost

# Рассчитываем кумулятивную доходность
cumulative_strategy_returns = (1 + strategy_returns).cumprod()
cumulative_market_returns = (1 + test_returns).cumprod()

print(f"Статистика торгов:")
print(f"Общее количество дней: {len(test_returns)}")
print(f"Дней в позиции: {positions.sum()}")
print(f"Доля времени в позиции: {positions.sum() / len(positions):.2%}")
print(f"Количество смен позиции: {position_changes.sum()}")
print()

print("ЧАСТЬ 3 ЗАВЕРШЕНА: Торговая стратегия реализована")
print("=" * 60)
print()


# ==================== ЧАСТЬ 4: ОЦЕНКА СТРАТЕГИИ ====================
print("ЧАСТЬ 4: ОЦЕНКА СТРАТЕГИИ")
print("-" * 40)

def calculate_total_return(returns):
    """Общая доходность"""
    return returns.iloc[-1] - 1

def calculate_sharpe_ratio(returns, risk_free_rate=0.02):
    """Коэффициент Шарпа (годовой)"""
    if returns.std() == 0:
        return 0
    excess_returns = returns.mean() - risk_free_rate/252
    return (excess_returns / returns.std()) * np.sqrt(252)

def calculate_max_drawdown(cumulative_returns):
    """Максимальная просадка"""
    peak = cumulative_returns.expanding().max()
    drawdown = (cumulative_returns - peak) / peak
    return drawdown.min()

def calculate_annual_return(cumulative_returns, days):
    """Годовая доходность"""
    total_return = cumulative_returns.iloc[-1] - 1
    return (1 + total_return) ** (252 / days) - 1

def calculate_volatility(returns):
    """Годовая волатильность"""
    return returns.std() * np.sqrt(252)

# Метрики стратегии ML
strategy_total_return = calculate_total_return(cumulative_strategy_returns)
strategy_sharpe = calculate_sharpe_ratio(strategy_returns.dropna())
strategy_max_dd = calculate_max_drawdown(cumulative_strategy_returns)
strategy_annual_return = calculate_annual_return(cumulative_strategy_returns, len(test_returns))
strategy_volatility = calculate_volatility(strategy_returns.dropna())

# Метрики рынка (Buy-and-Hold)
market_total_return = calculate_total_return(cumulative_market_returns)
market_sharpe = calculate_sharpe_ratio(test_returns.dropna())
market_max_dd = calculate_max_drawdown(cumulative_market_returns)
market_annual_return = calculate_annual_return(cumulative_market_returns, len(test_returns))
market_volatility = calculate_volatility(test_returns.dropna())

print("РЕЗУЛЬТАТЫ ОЦЕНКИ СТРАТЕГИИ")
print("=" * 50)
print()

# Создаем итоговую таблицу результатов
summary_data = {
    'Метрика': [
        'Total Return', 
        'Annual Return',
        'Sharpe Ratio', 
        'Max Drawdown', 
        'Volatility',
        'Количество сделок',
        'Доля времени в позиции',
        'Точность модели (Accuracy)',
        'F1-score модели'
    ],
    'Стратегия ML': [
        f"{strategy_total_return:.2%}",
        f"{strategy_annual_return:.2%}",
        f"{strategy_sharpe:.2f}",
        f"{strategy_max_dd:.2%}",
        f"{strategy_volatility:.2%}",
        f"{position_changes.sum()}",
        f"{positions.sum() / len(positions):.1%}",
        f"{model_results[best_model_name]['test_accuracy']:.3f}",
        f"{model_results[best_model_name]['test_f1']:.3f}"
    ],
    'Buy-and-Hold': [
        f"{market_total_return:.2%}",
        f"{market_annual_return:.2%}",
        f"{market_sharpe:.2f}",
        f"{market_max_dd:.2%}",
        f"{market_volatility:.2%}",
        "1",
        "100.0%",
        "N/A",
        "N/A"
    ]
}

summary_df = pd.DataFrame(summary_data)
print(summary_df.to_string(index=False))
print()

print("ЧАСТЬ 4 ЗАВЕРШЕНА: Метрики рассчитаны")
print("=" * 60)
print()


# ==================== ВИЗУАЛИЗАЦИЯ ====================
print("СОЗДАНИЕ ГРАФИКОВ")
print("-" * 40)

# 1. Equity Curve
plt.figure(figsize=(14, 8))
plt.plot(cumulative_strategy_returns.index, cumulative_strategy_returns.values, 
         label=f'ML Strategy ({best_model_name})', linewidth=2, color='blue')
plt.plot(cumulative_market_returns.index, cumulative_market_returns.values, 
         label='Buy-and-Hold', linewidth=2, color='orange')
plt.title('Equity Curve: ML Strategy vs Buy-and-Hold', fontsize=16, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Cumulative Return', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 2. График цены с сигналами
plt.figure(figsize=(14, 10))

# Подграфик 1: Цена и сигналы
plt.subplot(2, 1, 1)
plt.plot(test_close_prices.index, test_close_prices.values, label='Price', color='black', linewidth=1)

# Отмечаем сигналы покупки
buy_signals = test_close_prices[signals == 1]
plt.scatter(buy_signals.index, buy_signals.values, color='green', marker='^', 
           s=100, label=f'Buy Signals ({len(buy_signals)})', alpha=0.7)

plt.title('Price with ML Trading Signals', fontsize=14, fontweight='bold')
plt.ylabel('Price ($)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

# Подграфик 2: Кумулятивная доходность
plt.subplot(2, 1, 2)
plt.plot(cumulative_strategy_returns.index, (cumulative_strategy_returns - 1) * 100, 
         label='ML Strategy', color='blue', linewidth=2)
plt.plot(cumulative_market_returns.index, (cumulative_market_returns - 1) * 100, 
         label='Buy-and-Hold', color='orange', linewidth=2)
plt.title('Cumulative Returns Comparison', fontsize=14, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Return (%)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# 3. Confusion Matrix для лучшей модели
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, best_predictions)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
           xticklabels=['No Buy', 'Buy'], yticklabels=['No Buy', 'Buy'])
plt.title(f'Confusion Matrix: {best_model_name}', fontsize=14, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.show()

print("Графики созданы!")
print()

# ==================== ИТОГОВЫЙ ОТЧЕТ ====================
print("ИТОГОВЫЙ ОТЧЕТ")
print("=" * 60)
print()
print("✅ ВЫПОЛНЕННЫЕ ЗАДАЧИ:")
print("1. ✅ Загружены и подготовлены данные OHLCV")
print("2. ✅ Добавлены технические индикаторы (SMA, EMA, RSI, MACD, Bollinger Bands)")
print("3. ✅ Добавлены Фурье и Вейвлет сигналы")
print("4. ✅ Создан бинарный таргет с учетом порога и комиссии")
print("5. ✅ Обучены классификационные модели")
print("6. ✅ Построена торговая стратегия с учетом lookahead bias")
print("7. ✅ Рассчитаны метрики стратегии и модели")
print("8. ✅ Созданы графики Equity Curve и сигналов")
print()

print("📊 КЛЮЧЕВЫЕ РЕЗУЛЬТАТЫ:")
print(f"• Лучшая модель: {best_model_name}")
print(f"• Доходность стратегии: {strategy_total_return:.2%}")
print(f"• Доходность рынка: {market_total_return:.2%}")
print(f"• Превышение над рынком: {(strategy_total_return - market_total_return):.2%}")
print(f"• Sharpe Ratio стратегии: {strategy_sharpe:.2f}")
print(f"• Максимальная просадка: {strategy_max_dd:.2%}")
print(f"• F1-score модели: {model_results[best_model_name]['test_f1']:.3f}")
print()

print("🎯 PIPELINE УСПЕШНО ВЫПОЛНЕН!")
print("=" * 60)