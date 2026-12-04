# ГоршокAI

<img src="web/avatar.png" width="120">

Маленькая языковая модель, обученная с нуля. Без API-ключей, без готовых моделей, работает без интернета.

## Скачать приложение (Android)
Открой [Releases](../../releases/latest), скачай `GorshokAI.apk` и установи.
Если стоит старая версия и новая не ставится, сначала удали старую.

## Научить новому
Впиши свой текст в `data/my_text.txt`: одна фраза на строку, каждая следующая строка это ответ на предыдущую.
Разные диалоги лучше добавлять в `data/dialogs.py`. После сохранения GitHub сам обучит модель и соберет новый APK.

## Как устроено
- `model/train.py`: посимвольный GPT (PyTorch), обучается с нуля на GitHub Actions в 3 этапа примерно по 5 часов, после каждого выходит новый APK
- Данные: [d0rj/ru-instruct](https://huggingface.co/datasets/d0rj/ru-instruct) (Apache-2.0), [Den4ikAI/russian_dialogues](https://huggingface.co/datasets/Den4ikAI/russian_dialogues) (MIT), русская Википедия ([wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), CC BY-SA) и диалоги из `data/`
- `web/engine.js`: модель на устройстве, придумывает 3 варианта ответа и выбирает самый уверенный
- `android/`: приложение

Модель маленькая: может ошибаться и выдумывать.
