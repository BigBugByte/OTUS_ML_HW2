#!/usr/bin/env python3
"""
ДОМАШНЕЕ ЗАДАНИЕ №2: Первая модель — учимся оценивать качество
OTUS ML Course

🎯 БЫСТРЫЙ ЗАПУСК: python main.py
"""

import subprocess
import sys
import os

def main():
    """Запуск ДЗ №2 с автоматической настройкой виртуального окружения"""
    
    # Получаем директорию, где находится main.py
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Создаем виртуальное окружение если не существует
    venv_path = os.path.join(script_dir, '.venv')
    if not os.path.exists(venv_path):
        print("📦 Создание виртуального окружения...")
        subprocess.run([sys.executable, '-m', 'venv', venv_path], check=True)
        print("✅ Виртуальное окружение создано")
    
    # Определяем путь к Python в виртуальном окружении
    if os.name == 'nt':  # Windows
        venv_python = os.path.join(venv_path, 'Scripts', 'python.exe')
    else:  # Linux/Mac
        venv_python = os.path.join(venv_path, 'bin', 'python')
    
    # Путь к основному скрипту
    hw2_solution_path = os.path.join(script_dir, 'hw2_solution.py')
    requirements_path = os.path.join(script_dir, 'requirements.txt')
    
    # Если мы не в виртуальном окружении, перезапускаемся
    if not (hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix)):
        print("🔄 Настройка окружения...")
        
        # Устанавливаем зависимости
        subprocess.run([venv_python, '-m', 'pip', 'install', '--upgrade', 'pip'], 
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run([venv_python, '-m', 'pip', 'install', '-r', requirements_path], 
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        # Перезапускаем в виртуальном окружении
        subprocess.run([venv_python, hw2_solution_path], check=True)
        return
    
    # Если уже в виртуальном окружении, запускаем напрямую
    subprocess.run([sys.executable, hw2_solution_path], check=True)

if __name__ == '__main__':
    main() 