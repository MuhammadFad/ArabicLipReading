# LRW-AR dataset audit

Data root: `LRW-AR\LRW-AR`

## 1. Counts

- Total clips found: **19962** (expected 20000; difference 38)
- Clips per split: {'train': 15975, 'val': 1997, 'test': 1990} (expected 16000/2000/2000)
- Words per split: {'train': 100, 'val': 100, 'test': 100}
- Word/split cells that deviate from 160/20/20: **35**

| word | split | count | expected |
|---|---|---|---|
| إن | train | 161 | 160 |
| الحكومة | test | 19 | 20 |
| الخارجية | test | 19 | 20 |
| الدفاع | test | 19 | 20 |
| الدولي | test | 19 | 20 |
| الذي | train | 159 | 160 |
| السلام | test | 19 | 20 |
| العاصمة | train | 159 | 160 |
| اللقاء | train | 159 | 160 |
| اللقاء | val | 19 | 20 |
| الله | train | 159 | 160 |
| المتحدة | train | 159 | 160 |
| المجلس | train | 159 | 160 |
| المجلس | test | 19 | 20 |
| الوزراء | val | 19 | 20 |
| اليمنية | test | 19 | 20 |
| بأن | train | 159 | 160 |
| بعد | train | 159 | 160 |
| تنظيم | train | 159 | 160 |
| رئيس | train | 159 | 160 |
| عدد | test | 19 | 20 |
| على | train | 159 | 160 |
| على | val | 19 | 20 |
| عليكم | train | 159 | 160 |
| عن | train | 158 | 160 |
| في | train | 159 | 160 |
| قتل | train | 159 | 160 |
| قوات | train | 159 | 160 |
| لم | train | 158 | 160 |
| ما | train | 158 | 160 |
| مجلس | test | 18 | 20 |
| مصادر | train | 159 | 160 |
| منطقة | train | 158 | 160 |
| وأصيب | train | 159 | 160 |
| وذلك | train | 159 | 160 |

## 2. Completeness

- Clips without CSV: **0**; without audio stream: **0** (ffprobe errors: 0); unreadable video: **0**
- Orphan CSVs / unexpected files: 0
- Filename label != folder name: 0
- Frame counts: {30: 9512, 31: 9413, 37: 419, 36: 358, 38: 122, 29: 66, 35: 61, 32: 6, 33: 3, 34: 2}; fps: {25.0: 18986, 29.97: 512, 30.0: 461, 23.98: 3}; resolution: {'256x256': 19831, '406x406': 2, '420x420': 1, '334x334': 2, '414x414': 2, '412x412': 2, '346x346': 3, '360x360': 7, '428x428': 2, '368x368': 4, '370x370': 4, '366x366': 1, '436x436': 1, '388x388': 3, '480x480': 1, '276x276': 1, '356x356': 6, '460x460': 1, '434x434': 1, '294x294': 1, '386x386': 2, '358x358': 3, '304x304': 1, '310x310': 3, '330x330': 3, '402x402': 1, '282x282': 3, '340x340': 2, '372x372': 1, '328x328': 3, '400x400': 2, '298x298': 1, '450x450': 3, '364x364': 2, '322x322': 2, '384x384': 1, '270x270': 2, '354x354': 3, '292x292': 1, '336x336': 3, '448x448': 1, '348x348': 2, '376x376': 1, '312x312': 1, '338x338': 1, '394x394': 2, '318x318': 2, '300x300': 1, '410x410': 2, '258x258': 3, '320x320': 2, '418x418': 2, '438x438': 1, '452x452': 1, '374x374': 2, '344x344': 1, '380x380': 3, '456x456': 1, '352x352': 2, '342x342': 2, '316x316': 2, '302x302': 1, '432x432': 1, '478x478': 2, '404x404': 1, '396x396': 1, '332x332': 1, '306x306': 1, '350x350': 1}
- Audio sample rates: {44100: 14654, 48000: 5308}

## 3. Annotation check (target word occurrences per CSV, exact match like the official loader)

| split | clips | 0x | 1x (kept) | >1x | dropped | dropped % |
|---|---|---|---|---|---|---|
| train | 15975 | 1011 | 14949 | 15 | 1026 | 6.42 |
| val | 1997 | 123 | 1873 | 1 | 124 | 6.21 |
| test | 1990 | 128 | 1861 | 1 | 129 | 6.48 |
| all | 19962 | 1262 | 18683 | 17 | 1279 | 6.41 |

- Words with most dropped clips: [('إن', 82), ('للجزيرة', 62), ('الموجز', 54), ('مراسل', 53), ('عسكرية', 40), ('الإسرائيلي', 39), ('الإيراني', 38), ('الأنباء', 35), ('التركي', 31), ('طائرات', 29), ('ما', 29), ('جهته', 27), ('غارات', 26), ('الدولي', 23), ('جنوب', 22)]
- Kept clips with odd timing (end beyond video / end<=start): 0
- Target word duration (s), kept clips: {'min': 0.05999999999999994, 'p5': 0.18, 'median': 0.40893, 'p95': 0.87, 'max': 1.139383}

## 4. Duplicates

- Exact md5 duplicate groups: 0
- Visual near-duplicate pairs (candidates): 5668 (cross-split: **1253**, of which same word: 4)
- Cross-split breakdown: {'train-val': 544, 'test-train': 468, 'test-val': 241}
- Thresholds: {'hamming_max_of_320': 24, 'thumb_mad_max': 6.0, 'note': 'visual duplicates are candidates (cheap fingerprint); inspect duplicate_pairs.csv'}

Files: `audit_summary.json`, `clip_table.csv`, `duplicate_pairs.csv`.