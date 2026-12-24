# UR10e · Шахматы

**Владислав Кузнецов самостоятельно разработал всю систему роботизированных шахмат** — от распознавания позиции и планирования захватов до управления рукой и шахматными часами.

В режиме **игры с человеком** UR10e делает свой ход и ждёт ответа за доской. В режиме **движок против движка** одна рука играет за обе стороны. Третий режим — **воспроизведение готовой партии**. В ролике ниже робот повторяет 50 полуходов шестой партии Гукеша и Синдарова по записи PGN.

<!-- film-start -->
<p align="center"><a href="https://github.com/AnanasLab/ur10e-chess/releases/download/gallery-v1/game6-8x.mp4"><img src="media/demo.gif" alt="Шестая партия · монтаж трёх записей, повтор ×8"></a><br><sub>Шестая партия · монтаж трёх записей, повтор ×8</sub></p>

**[▶ Скачать демо](https://github.com/AnanasLab/ur10e-chess/releases/download/gallery-v1/game6-8x.mp4)** &nbsp; · &nbsp; **[Галерея · 16 видео](GALLERY.md)** &nbsp; · &nbsp; [Все файлы](https://github.com/AnanasLab/ur10e-chess/releases/tag/gallery-v1)

<sub>ANANASLAB &nbsp; / &nbsp; UR10e</sub> &nbsp; [Цифровой двойник](https://github.com/AnanasLab/ur10e-sim) &nbsp; · &nbsp; [Зимний хакатон](https://github.com/AnanasLab/ur10e-winter) &nbsp; · &nbsp; [Настольный теннис](https://github.com/AnanasLab/ur10e-pingpong)
<!-- film-end -->

Один манипулятор играет за обе стороны, переносит фигуры, нажимает часы и восстанавливает позицию по изображениям. Для симуляции используются MuJoCo, Cycles и Isaac Sim. Отдельный контроллер управляет физическим стендом.

[Симуляция и тесты](chess/README.md) · [Эксперимент на стенде](real/README.md) · [Версия axis-1213-v1](stand/README.md)

[PGN шестой партии](chess-design/game6.pgn) · Монтаж объединяет фрагменты трёх записей реального стенда. Для каждого хода можно сверить [исходный фрагмент и границы кадров](chess-design/edit.json). [Полная версия](https://github.com/AnanasLab/ur10e-chess/releases/download/gallery-v1/game6.mp4) длится 28 мин 45 с.

## С чего начать

| Вопрос | Материалы |
|---|---|
| Как устроены робот, захват и доска? | [Кинематика](chess/ARM.md) · [Геометрия фигур](chess/ASSETS.md) · [Траектории](chess/MOTION.md) |
| Как проверить решение по снимку? | [Зрение](chess/VISION.md) · [Фотореалистичная камера](chess/PHOTO.md) · [LightFit](chess/variable/v2/README.md) |
| Как повторить партию? | [Isaac Sim · партия 6](chess/isaac/README.md) · [Партия 11](chess/match11/README.md) · [Партия 12](chess/match12/README.md) |
| Что измеряли? | [Скорость](chess/speedstudy/README.md) · [Ориентация коня](chess/knight_axis/README.md) · [Протокол](chess/RESULTS.md) |

## Один эпизод под микроскопом

В симуляции Stockfish 19 играл за обе стороны с глубиной 6 и 1. Партия закончилась матом на 61-м полуходе. Для проверки восприятия решения восстановили повторно по изображениям. В [отчёте сравнения](chess/evidence/photo-duel/comparison.json) совпали 80 переносов. Медианное время принятия решения составило 1,26 с. Это измерение одной партии в симуляторе.

[![Позиция и классы фигур](chess/recognition.png)](chess/evidence/photo-duel/view-026.png)

[Запись PGN](chess/evidence/photo-duel/game.pgn) · [Проверка контактов](chess/evidence/photo-duel/contact-audit.json) · [Снимок и рендер](chess/photo_compare.jpg)

## Локальная проверка без робота

```bash
cd chess
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
```

Для тестов выше подключение к стенду не требуется. Физический запуск через `play` может сразу привести руку в движение. Используйте его только на подготовленном стенде после проверки калибровки и освобождения рабочей зоны. Архивные команды и адреса привязаны к исходной установке.

`chess/` содержит проект разработки. В `stand/` сохранены отличия развёрнутой версии. Для обучения и воспроизведения отдельных отчётов нужны исходные записи, Blender и внешние окружения. Полный архив камер и временные файлы в Git не входят.


## LightFit · обучение зрения

[Описание конвейера](chess/perception3/README.md) · [Метрики обучения A](experiment/weights/A/metrics.csv) · [Регрессия направления коня](chess/knight_axis/README.md)

Финальные веса лежат в [релизе](https://github.com/AnanasLab/ur10e-chess/releases/tag/gallery-v1). Скачайте [checkpoint_best_total.pth](https://github.com/AnanasLab/ur10e-chess/releases/download/gallery-v1/checkpoint_best_total.pth) в `experiment/weights/A/` и [B.pt](https://github.com/AnanasLab/ur10e-chess/releases/download/gallery-v1/B.pt) в `experiment/weights/`. Проверьте их из корня командой `shasum -a 256 -c experiment/weights.sha256`. Для обучения и применения этих моделей нужны отдельные зависимости, включая PyTorch. Скрипты из `experiment/` документируют серверный эксперимент. Для собственного сервера задайте `CHESS_SSH_HOST` в соответствии с конфигурацией SSH.

Лицензионные файлы геометрии робота, захвата и камер сохранены в [arm_licenses](chess/arm_licenses/).


## Настройка путей

В открытой версии `robot-lab`, `/home/robot` и `/Users/user` служат примерами. Укажите собственные пути и псевдонимы в локальной конфигурации. Офлайн-проверки не требуют доступа к стенду. Переменная `UR10E_HOST` задаёт адрес контроллера для драйвера стенда. По умолчанию указан неразрешимый домен `ur10e.invalid`.
