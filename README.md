# Physical_AI-course

## Перенос чашки на тарелку с помощью UR5e

Итоговый проект курса Physical AI. В симуляторе MuJoCo робот захватывает чашку, переносит её на тарелку, отпускает и отводит захват. Эксперт PPO учится по состоянию симулятора. Три модели имитационного обучения (BC) учатся по его демонстрациям.

**[Отчёт с графиками и выводами](REPORT.md)** · **[Скачать готовый архив](https://github.com/DmitryNai/Physical_AI-course/raw/main/dist/ur5e_cup_plate.zip)** · **[Список моделей](submission.json)** · **[Видео работы робота](runs/ur5e/cup_plate/videos/)**

![Начальное положение робота, чашки и тарелки в MuJoCo](runs/scene.png)

### Результаты

Каждую модель проверили на 50 одинаковых начальных состояниях исходной сцены с номерами от 60000 до 60049. Успех требует, чтобы чашка устойчиво стояла в целевой области восемь шагов подряд после отпускания.

| Модель | Наблюдения | Успешные эпизоды |
|---|---|---:|
| [Эксперт PPO](runs/ppo_normal_resets/experts/ur5e/cup_plate/) | Состояние симулятора | [50/50](runs/ur5e/cup_plate/rl_eval_60000.json) |
| [Визуальная BC](runs/ur5e/cup_plate/bc_image/) | Кадр RGB | [50/50](runs/ur5e/cup_plate/bc_image_60000.json) |
| [Мультимодальная BC](runs/ur5e/cup_plate/bc_multimodal/) | RGB и состояние суставов | [50/50](runs/ur5e/cup_plate/bc_multimodal_60000.json) |
| [BC с аугментациями](runs/ur5e/cup_plate/bc_multimodal_augmented/) | RGB и состояние суставов | [50/50](runs/ur5e/cup_plate/bc_multimodal_augmented_60000.json) |

Самым трудным изменением сцены оказалось поле зрения камеры. При угле 44° мультимодальная модель выполнила задачу [1 раз из 50](runs/ur5e/cup_plate/robustness_test_camera_base.json), а модель с аугментациями — [2 раза из 50](runs/ur5e/cup_plate/robustness_test_camera_augmented.json). При изменении освещения и трения обе модели сохранили результат 50/50 в каждом испытании.

### Быстрая проверка

В Linux или WSL с Docker можно запустить один эпизод с готовым экспертом. Команды сохранят результат в `reproduced/` отдельно от опубликованных измерений.

```bash
git clone https://github.com/DmitryNai/Physical_AI-course.git
cd Physical_AI-course
docker build -t physical-ai-final .
docker run --rm -v "$PWD:/workspace" physical-ai-final \
  python -m physical_ai.evaluate --robot ur5e --task cup_plate --kind rl \
  --checkpoint runs/ppo_normal_resets/experts/ur5e/cup_plate/last.zip \
  --episodes 1 --seed 60000 --out reproduced/rl.json
```

Для проверки кода выполните `docker run --rm physical-ai-final python -m pytest -q`. Инструкции по [установке без Docker](SETUP.md) и [повторению экспериментов](REPORT.md#воспроизведение) приведены отдельно.

### Состав проекта

- [Исходный код](physical_ai/), [сценарии экспериментов](scripts/), [конфигурации](configs/), [сцены](scenes/) и [тесты](tests/).
- [Данные LeRobot v3](data/ur5e/cup_plate/) содержат 100 обучающих, 20 валидационных и 100 дополнительных демонстраций с изменениями сцены.
- [Запуски обучения](runs/), [результаты оценки в JSON и CSV](runs/ur5e/cup_plate/), графики и видео.
- [Архив для проверки](dist/ur5e_cup_plate.zip) содержит готовые модели, данные, код и отчёт. В репозитории дополнительно сохранены промежуточные веса обучения.

SHA-256 архива `dist/ur5e_cup_plate.zip` — `40608e943e671786edc6c44398d682943b54df8497f6b12dcd67e0563358c410`.

Проект основан на [шаблоне Яндекс Практикума](https://github.com/yandex-praktikum/ap-physicalai-final/tree/413f46b). [Условия задания](ASSIGNMENT.md) · [Лицензия](LICENSE) · [Источники и лицензии моделей роботов](THIRD_PARTY_NOTICES.md).
