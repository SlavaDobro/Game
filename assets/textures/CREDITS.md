# Текстуры

Все наборы взяты с [Poly Haven](https://polyhaven.com) по лицензии
[CC0](https://polyhaven.com/license): можно использовать как угодно, указывать авторство не обязательно.
Указываем из уважения к авторам.

| Папка | Где в игре | Автор | Страница |
|---|---|---|---|
| `leafy_grass` | трава (подкрашивается в шейдере) | Charlotte Baglioni | https://polyhaven.com/a/leafy_grass |
| `dirt_floor` | земля на насыпях и выемках | eye-candy.xyz | https://polyhaven.com/a/dirt_floor |
| `aerial_rocks_02` | скалы | Rob Tuytel | https://polyhaven.com/a/aerial_rocks_02 |
| `coast_sand_01` | пляжи, берега, дно | Rob Tuytel | https://polyhaven.com/a/coast_sand_01 |
| `snow_02` | снег на вершинах | Rob Tuytel | https://polyhaven.com/a/snow_02 |
| `asphalt_02` | дороги, тротуары, разметка | Rob Tuytel | https://polyhaven.com/a/asphalt_02 |

В каждой папке: `diff.jpg` (цвет), `nor_gl.jpg` (нормали, OpenGL), `arm.jpg` (AO / шероховатость / металл), 2K.

## Деревья

Текстуры коры и атласы веток/листьев из моделей Poly Haven (тоже CC0). Сами модели не используются:
`tools/blender/trees_generate.py` вырезает из атласов отдельные веточки и листья, собирает из них
карточки `trees/cards/*.png` и строит свои деревья.

| Папка | Где в игре | Авторы | Страница |
|---|---|---|---|
| `trees/fir_tree_01` | ель: хвоя, кора | Rob Tuytel, Rico Cilliers | https://polyhaven.com/a/fir_tree_01 |
| `trees/pine_tree_01` | сосна: хвоя, кора | Rob Tuytel, Rico Cilliers | https://polyhaven.com/a/pine_tree_01 |
| `trees/tree_small_02` | дуб, берёза, кусты: листья, кора | Rico Cilliers | https://polyhaven.com/a/tree_small_02 |

## Жители

Модели собраны скриптом `tools/blender/people_generate.py` в расширении Blender
[MPFB](http://static.makehumancommunity.org/mpfb.html) из базовой модели и набора
**MakeHuman system assets** (MakeHuman Community, Data Collection AB, Joel Palmius, Jonas Hauquier),
лицензия [CC0](https://creativecommons.org/publicdomain/zero/1.0/) у всех ассетов набора.
Сам MPFB распространяется под GPL-3.0, но это инструмент: в игру попадают только сгенерированные
сетки и текстуры, на которые GPL не распространяется.

| Файлы | Что взято из набора |
|---|---|
| `models/people/man.glb`, `textures/people/man_*.png` | тело, кожа young_caucasian_male, куртка male_casualsuit05, ботинки shoes01, причёска short02, брови eyebrow001, глаза brown |
| `models/people/woman.glb`, `textures/people/woman_*.png` | тело, кожа young_caucasian_female, блузка с юбкой female_elegantsuit01, сапоги shoes03, причёска ponytail01, брови eyebrow010, глаза bluegreen |
| `models/people/child.glb`, `textures/people/child_*.png` | тело, кожа young_caucasian_male, футболка с джинсами male_casualsuit06, кеды shoes05, причёска short04, брови eyebrow001, глаза blue |

## Машины

`models/cars/*.glb`, `textures/cars/palette*.png` целиком созданы скриптом
`tools/blender/cars_generate.py` (геометрия, палитра цветов), без сторонних ассетов. Кузова — по мотивам
общих пропорций седанов разных лет, без марок, эмблем и надписей.
