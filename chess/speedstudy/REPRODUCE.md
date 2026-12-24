# Как повторить исследование

Команды выполняются из outputs/chess в окружении шахматного проекта. Нужны данные и зависимости из [описания 11-й партии](../match11/REPRODUCE.md). Для исходных планов распакуйте match11/replay.zip в work/g11, если там ещё нет файлов latchCross. Сырые кадры и трассы нового прогона хранятся там же под именем latchFast. Для повторного запуска используйте отдельную копию каталога с пустым журналом. Иначе full.py возобновляет предыдущий эксперимент.

## Стенд

Используется тот же офлайн-рендер Cycles, что в 11-й партии. Исходный офлайн-планировщик в /tmp/chess-flow-check нужен для высокого маршрута. Для короткого маршрута создайте отдельный каталог /tmp/chess-speed-study на robot-lab. Из /tmp/chess-flow-check скопируйте туда edges.py, speed.py, flow.py, home.json, pre.json, world.json и real_clock.json. Из speedstudy добавьте shorter.py, clock_motion.py, batch_plan.py и offline_batch.py. В этом каталоге запускается только расчёт планов. Не копируйте экспериментальные модули в каталог управления рукой.

```sh
export PYTHONPATH="$PWD/match11"
python speedstudy/full.py latchFast stereo
python speedstudy/validate.py latchFast > speedstudy/latchFast-check.jsonl
for n in latchCross latchFast; do
  python speedstudy/switch.py "$n" > "speedstudy/clock-$n.jsonl"
done
python speedstudy/metrics.py
python speedstudy/video.py
python speedstudy/report.py
```

Видео требует FFmpeg и графического контекста MuJoCo. Программа validate.py повторно интегрирует динамику с начальной расстановки, сверяет каждую записанную конфигурацию и итог каждой перестановки. В switch.py момент механического переключения определяется по последнему входу клавиши в правильное состояние с углом более 0,045 рад. Электроника часов не моделируется.

## Изолированные проверки

```sh
export PYTHONPATH="$PWD/match11"
python speedstudy/vision_bench.py > speedstudy/vision.jsonl
python speedstudy/real_bench.py > speedstudy/real.jsonl
python speedstudy/paired.py > speedstudy/paired.jsonl
python speedstudy/overlap.py latchCross > speedstudy/overlap-base.jsonl
python speedstudy/limits.py
```

Для трёх проверок зрения нужен каталог work/speed для профилей. В paired.py оба варианта получают идентичные реальные пиксели. Кэш результатов для клеток очищается перед каждой обработкой. Сравнение включает координаты, состояние часов и запас фигур. threaded.py — изолированный прототип для однопоточного вызывающего кода. Перед интеграцией лучше явно передавать задачи вычисления в refine, чтобы избежать повторной нарезки кадра и временной подмены функции.

Для сравнения планировщиков передайте compare.py на стенде по stdin строки JSON вида [индекс, список заданий job из файла .plan]. Использованы индексы 0, 4, …, 132 исходного latchCross. Сравниваются все сериализованные поля, включая путь и рассчитанные зазоры. Время считается внутри процесса. В основном прогоне проверка полной сцены в real_plan.audit остаётся включённой.

Виртуальное совмещение движения руки и губок реализовано в combined.py. Динамика интегрируется с шагом 2 мс. Это другой режим исполнения, чем стационарная команда URCap на стенде. Проверки динамических контактов здесь не заменяют проверку изменяющегося раскрытия планировщиком перед реальным исполнением.
