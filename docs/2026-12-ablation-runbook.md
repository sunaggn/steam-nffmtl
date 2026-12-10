# Ablasyon kontrolleri — Colab çalıştırma kılavuzu (v0.4)

Plan: `docs/2026-12-ablation-preregistration.md`. **Önce o dosyayı içeren commit GitHub'a
gönderilmeli (push), sonra eğitim başlamalı.** Commit tarihi, kuralların sonuçlardan önce
sabitlendiğinin kanıtı.

Toplam GPU süresi: 2 varyant × 5 tohum × ~75 dk ≈ **12–13 saat** (L4) + test değerlendirmeleri.
Colab oturumu kopabileceği için her varyantı ayrı oturumda çalıştırmak güvenli. Bütün çıktılar
Drive'daki `runs_final` klasörüne yazılır; yarıda kalan tohum yeniden başlatılabilir.

## 0. Kurulum (her oturumda)

```python
from google.colab import drive; drive.mount('/content/drive')
!git clone -b ablation-controls https://github.com/sunaggn/steam-nffmtl.git /content/steam-nffmtl
%cd /content/steam-nffmtl
!pip install -q -r requirements-colab.txt && pip install -q -e .
!python -m steam_nffmtl.cli preflight --require-cuda
!python -m pytest -q tests/test_ablation_controls.py tests/test_analysis_scripts.py
```

## 1. Orijinal koşularla birebir aynı ayarları kullan

Yeni varyantlar, orijinal tam modelin (seed 0) **kendi kaydettiği** `config.yaml` ile eğitilir.
Böylece öğrenme oranı, weight decay, α, epoch sınırı ve erken durdurma birebir aynı kalır.

```python
import subprocess, re, json
from pathlib import Path
RUNS = Path('/content/drive/MyDrive/steamRS/runs_final')
# Orijinal NFF-MTL (full) seed 0 eğitim klasörü — adını kendi Drive'ınızdan kontrol edin:
ORIG_FULL_SEED0 = sorted(RUNS.glob('*-final-train-full-seed0'))[-1]
CFG = ORIG_FULL_SEED0 / 'config.yaml'
print(CFG)

def run(*args):
    """Komutu çalıştırır, hata olursa durur, RUN_DIR satırlarını döndürür."""
    p = subprocess.run(['python', '-m', 'steam_nffmtl.cli', *args], capture_output=True, text=True)
    print(p.stdout[-3000:]); print(p.stderr[-3000:])
    p.check_returncode()
    return re.findall(r'^RUN_DIR=(.+)$', p.stdout, flags=re.M)
```

## 2. Saat alanı kontrolü (GPU gerekmez, ~5 dk)

```python
!python scripts/hours_wrap_check.py --recs /content/drive/MyDrive/steamRS/recommendations.csv \
    --out /content/drive/MyDrive/steamRS/ablation_v04/hours_wrap
```

## 3. Eğitim — Oturum A: `shuffled_content` (~6 saat)

```python
train_shuf = run('train', '--config', str(CFG), '--variant', 'shuffled_content', '--seeds', '0', '1', '2', '3', '4')
print(train_shuf)
```

Oturum koparsa: tamamlanan tohumların klasörlerinde `checkpoint_best.pt` ve `training.json`
vardır. Kalan tohumları `--seeds 3 4` gibi yeniden başlatın.

## 4. Eğitim — Oturum B: `clean_target` (~6 saat)

```python
train_clean = run('train', '--config', str(CFG), '--variant', 'clean_target', '--seeds', '0', '1', '2', '3', '4')
# Kaç oyunun ve satırın dışarıda kaldığı (makaleye girecek):
print(json.dumps(json.loads((Path(train_clean[0]) / 'training.json').read_text())['regression_filter'], indent=1))
```

## 5. Test değerlendirmesi (her checkpoint yalnızca bir kez)

```python
train_dirs = sorted(RUNS.glob('*-final-train-shuffled_content-seed*')) + sorted(RUNS.glob('*-final-train-clean_target-seed*'))
eval_new = []
for d in train_dirs:
    eval_new += run('evaluate', '--config', str(CFG), '--split', 'test', '--run', str(d))
print(eval_new)
```

## 6. Analiz (CPU, birkaç dakika)

Orijinal 15 koşunun (full, no_content, single_task × 5 tohum) **test değerlendirme**
klasörleri de verilir:

```python
eval_dirs = sorted(RUNS.glob('*-final-evaluate-test-*'))
eval_dirs = [str(d) for d in eval_dirs if any(v in d.name for v in
             ['-full-seed', '-no_content-seed', '-single_task-seed', '-shuffled_content-seed', '-clean_target-seed'])]
print(len(eval_dirs), 'klasör (25 olmalı)')
OUT = '/content/drive/MyDrive/steamRS/ablation_v04'
!python scripts/analyze_ablation.py --runs {' '.join(eval_dirs)} --split test-positive \
    --metrics ndcg@20 recall@20 --out {OUT}/ablation_test-positive
!python scripts/analyze_ablation.py --runs {' '.join(eval_dirs)} --split test-interaction \
    --metrics ndcg@20 --out {OUT}/ablation_test-interaction
```

Betik; farklı veri, farklı protokol, varyant dışında farklı eğitim ayarı veya aynı model/tohumun
iki kez bulunması durumunda **durur**. Bu bir korumadır, atlanmamalıdır.

## 7. Geri gönderilecek dosyalar

`ablation_v04/` klasöründeki `ablation_test-positive.{md,json}`, `ablation_test-interaction.{md,json}`,
`hours_wrap.{md,json,png}` ve bir `clean_target` koşusunun `training.json` dosyası.

## Kural: C3 "inconclusive" çıkarsa

Ön-kayıttaki gibi yalnızca `clean_target` ve `single_task` için tohum 5–9 eğitilir (~12 saat daha),
hem 5 hem 10 tohumlu sonuç raporlanır. Başka varyant veya hedef tanımı eklenmez.
