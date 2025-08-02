"""
Data Loader для второго ДЗ
Независимый модуль загрузки финансовых данных
"""

import yfinance as yf
import pandas as pd
from datetime import datetime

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

if __name__ == '__main__':
    # Тест модуля
    data = load_financial_data()
    print(f"\nТестовая загрузка завершена: {data.shape}")