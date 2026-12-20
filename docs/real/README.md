# Камеры реального UR10e

На столе лежат детали снеговика. Каждая пара RGB и глубины получена из одного снимка в буфере стенда. Камеры сняты в разные моменты. Используйте эти файлы для проверки обработки изображений и глубины одной камеры. Синхронизации между ракурсами нет.

Нажмите на цветную карту, чтобы открыть исходную глубину. Браузер может показать её почти чёрной. В файле хранятся миллиметры в формате PNG `uint16`, ноль означает отсутствие измерения. На превью чёрные пиксели соответствуют пропускам, красные ближе к камере, синие дальше. Шкала ограничена 2,5 м.

| Камера | RGB, PNG | Глубина, PNG 16 бит |
|---|---|---|
| Слева · `left`<br>1280×800 | [![Слева](left-rgb.png)](left-rgb.png) | [![Глубина слева](left-colors.jpg)](left-depth-mm.png) |
| Справа · `right`<br>1280×800 | [![Справа](right-rgb.png)](right-rgb.png) | [![Глубина справа](right-colors.jpg)](right-depth-mm.png) |
| Кисть · `wrist`<br>1280×720 | [![Кисть](wrist-rgb.png)](wrist-rgb.png) | [![Глубина с кисти](wrist-colors.jpg)](wrist-depth-mm.png) |
| Плечо вниз · `shoulder_down`<br>1920×1080 | [![Плечо вниз](shoulder_down-rgb.png)](shoulder_down-rgb.png) | [![Глубина с плеча](shoulder_down-colors.jpg)](shoulder_down-depth-mm.png) |
| Плечо вверх · `shoulder_up`<br>1280×720 | [![Плечо вверх](shoulder_up-rgb.png)](shoulder_up-rgb.png) | Только RGB для просмотра. Политика получает четыре камеры выше. |

## Чтение в формате SDK

Запустите из корня репозитория. Глубина уже совмещена с RGB. Поворачивать кадры не требуется.

```python
from pathlib import Path
import numpy as np
from PIL import Image

root = Path("docs/real")
for camera in ("left", "right", "wrist", "shoulder_down"):
    rgb = np.asarray(Image.open(root / f"{camera}-rgb.png").convert("RGB"))
    mm = np.asarray(Image.open(root / f"{camera}-depth-mm.png"), dtype=np.uint16)
    depth = mm.astype(np.float32) / 1000
    assert rgb.shape[:2] == depth.shape
    print(camera, depth.shape, f"{(depth > 0).mean():.1%}")
```

[Наблюдения SDK](../sdk.md) · [Облако точек и IK](../geometry.md)
