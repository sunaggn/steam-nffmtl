# Colab source sync — 16 December 2026

This log archives source cells added to the author's Colab notebook after the repository's earlier executed notebook snapshot. The Drive file was last modified on 25 November 2026. Execution outputs, runtime metadata, local paths, raw data, and model weights are omitted.

These are **historical source cells**, not a workflow to run from top to bottom. Several cells start expensive training or test jobs, and cell 44 renames interrupted run folders. The completed outcomes are reported separately in `docs/preliminary-results.md`.

| Original cell | Purpose | Saved execution status |
| --- | --- | --- |
| 38 | Tek görevli koşu denemesi | error |
| 39 | Tek görevli seed döngüsü | error |
| 40 | Ek baseline seed döngüsü | ok |
| 41 | EASE ayar araması ve ilk değerlendirme denemesi | error |
| 42 | EASE süreç denetimi | ok |
| 43 | EASE değerlendirme denemesi | error |
| 44 | Kesilen EASE klasörlerini ayırma | ok |
| 46 | Tamamlanan CPU EASE değerlendirmesi | ok |
| 47 | Karşılaştırma döngüsü | ok |
| 48 | Açık koşu listesiyle karşılaştırma | ok |
| 49 | Karşılaştırma özeti denetimi | ok |

## Cell 38: Tek görevli koşu denemesi

````python
s = 1   # sonra 1, 2, 3, 4
tr = Path(cli('train', '--config', FINAL_CFG, '--variant', 'single_task', '--seeds', s, '--set', 'train.max_epochs=10'))
ev = Path(cli('evaluate', '--config', FINAL_CFG, '--split', 'test', '--run', tr, '--set', 'train.max_epochs=10'))
print('BİTTİ', s, tr, ev)
````

## Cell 39: Tek görevli seed döngüsü

````python
for s in [1, 2, 3, 4]:
    tr = Path(cli(
        'train', '--config', FINAL_CFG,
        '--variant', 'single_task', '--seeds', str(s),
        '--set', 'train.max_epochs=10',
    ))
    ev = Path(cli(
        'evaluate', '--config', FINAL_CFG,
        '--split', 'test', '--run', tr,
        '--set', 'train.max_epochs=10',
    ))
    print('BİTTİ', s, tr, ev)
````

## Cell 40: Ek baseline seed döngüsü

````python
for s in [1, 2, 3, 4]:
    print('BİTTİ', s, cli('baselines', '--config', FINAL_CFG, '--split', 'test', '--seed', s, '--only', 'Random', 'BPR-MF', 'ALS', '--set', 'train.max_epochs=10'))
````

## Cell 41: EASE ayar araması ve ilk değerlendirme denemesi

````python
ease_tune = cli('tune', '--config', 'configs/default.yaml', '--models', 'ease', '--set', 'baselines.ease.enabled=true', 'tuning.n_trials=3')
l2 = json.loads((Path(ease_tune) / 'selection.json').read_text())['ease']['best_candidate']['l2']
print('seçilen l2:', l2)
ease_test = cli('baselines', '--config', FINAL_CFG, '--split', 'test', '--seed', 0, '--only', 'EASE', '--set', 'baselines.ease.enabled=true', f'baselines.ease.l2={l2}', 'train.max_epochs=10')
````

## Cell 42: EASE süreç denetimi

````python
import subprocess
print(subprocess.run(['bash', '-c', 'ps -eo pid,etime,cmd | grep "steam_nffmtl.cli baselines" | grep -v grep'], capture_output=True, text=True).stdout or 'çalışan EASE süreci yok')
d = DATA_DIR / 'runs_final' / '2026-11-18-112503-final-baselines-test-seed0'
print((d / 'run.log').read_text()[-800:])
print('sonuç dosyaları:', sorted(p.name for p in (d / 'results').glob('*')) if (d / 'results').exists() else 'yok')
````

## Cell 43: EASE değerlendirme denemesi

````python
ease_test = cli('baselines', '--config', FINAL_CFG, '--split', 'test', '--seed', 0, '--only', 'EASE', '--set', 'baselines.ease.enabled=true', 'baselines.ease.l2=100.0', 'train.max_epochs=10')
````

## Cell 44: Kesilen EASE klasörlerini ayırma

````python
RF = DATA_DIR / 'runs_final'
for p in sorted(RF.glob('2026-11-18-*-final-baselines-test-seed0')):
    res = sorted(x.name for x in (p / 'results').glob('*.json')) if (p / 'results').exists() else []
    print(p.name, res)
    if all(r.startswith('EASE') for r in res):
        p.rename(p.with_name(p.name + '-INTERRUPTED')); print('  -> INTERRUPTED olarak işaretlendi')
````

## Cell 46: Tamamlanan CPU EASE değerlendirmesi

````python
ease_test = cli('baselines', '--config', FINAL_CFG, '--split', 'test', '--seed', 0, '--only', 'EASE', '--set', 'baselines.ease.enabled=true', 'baselines.ease.l2=100.0', 'baselines.ease.device=cpu', 'train.max_epochs=10')
````

## Cell 47: Karşılaştırma döngüsü

````python
RF = DATA_DIR / 'runs_final'
dirs = [p for p in sorted(RF.glob('*-final-evaluate-test-*')) + sorted(RF.glob('*-final-baselines-test-seed*')) if 'INTERRUPTED' not in p.name]
print(len(dirs), 'klasör (beklenen 21)')
for split in ['test-positive', 'test-interaction']:
    C = Path(cli('compare', '--config', FINAL_CFG, '--reference', 'NFF-MTL', '--split', split, '--results', *dirs, '--set', 'train.max_epochs=10'))
    st = json.loads((C / 'comparison_stats.json').read_text()); print(split, '→', C.name)
    for k, v in st['seed_level'].items():
        if 'ndcg@20' in k:
            m = k.split(' vs ')[1].split(' |')[0]; print('  ', m, '| fark', round(v['mean_diff'], 5), '| Holm p', round(st['holm_seed_level']['ndcg@20'][m], 4))
````

## Cell 48: Açık koşu listesiyle karşılaştırma

````python
from pathlib import Path
import pandas as pd

folders = {
    "baselines": [
        "2026-11-10-114002-final-baselines-test-seed0",
        "2026-11-18-085122-final-baselines-test-seed1",
        "2026-11-18-091445-final-baselines-test-seed2",
        "2026-11-18-093726-final-baselines-test-seed3",
        "2026-11-18-100018-final-baselines-test-seed4",
    ],
    "full": [
        "2026-11-10-112426-final-evaluate-test-full-seed0",
        "2026-11-12-110556-final-evaluate-test-full-seed1",
        "2026-11-12-144748-final-evaluate-test-full-seed2",
        "2026-11-13-121946-final-evaluate-test-full-seed3",
        "2026-11-13-135138-final-evaluate-test-full-seed4",
    ],
    "no_content": [
        "2026-11-13-190729-final-evaluate-test-no_content-seed0",
        "2026-11-15-103653-final-evaluate-test-no_content-seed1",
        "2026-11-15-131526-final-evaluate-test-no_content-seed2",
        "2026-11-16-094010-final-evaluate-test-no_content-seed3",
        "2026-11-16-124644-final-evaluate-test-no_content-seed4",
    ],
    "single_task": [
        "2026-11-17-110731-final-evaluate-test-single_task-seed0",
        "2026-11-17-191017-final-evaluate-test-single_task-seed1",
        "2026-11-17-202246-final-evaluate-test-single_task-seed2",
        "2026-11-17-215014-final-evaluate-test-single_task-seed3",
        "2026-11-17-231725-final-evaluate-test-single_task-seed4",
    ],
}

run_dirs = [
    DATA_DIR / "runs_final" / name
    for group in folders.values()
    for name in group
]

missing = [
    str(path)
    for path in run_dirs
    if not list((path / "results").glob("*__test-positive.json"))
]
if missing:
    raise FileNotFoundError("Eksik veya tamamlanmamış koşular:\n" + "\n".join(missing))

cmp = Path(cli(
    "compare", "--config", FINAL_CFG,
    "--split", "test-positive",
    "--reference", "NFF-MTL",
    "--results", *run_dirs,
))

table = pd.read_csv(cmp / "comparison_table.csv", index_col=0)
display(table.filter(regex=r"(^runs$|_mean$)").round(5))
print("KARŞILAŞTIRMA KLASÖRÜ:", cmp)
````

## Cell 49: Karşılaştırma özeti denetimi

````python
RF = DATA_DIR / 'runs_final'; C = RF / '2026-11-18-140154-final-compare'
dirs = [p for p in sorted(RF.glob('*-final-evaluate-test-*')) + sorted(RF.glob('*-final-baselines-test-seed*')) if 'INTERRUPTED' not in p.name]
for p in dirs:
    for js in (p / 'results').glob('NFF-MTL*__test-positive.json'):
        m = json.loads(js.read_text()); print(m['model'], m['seed'], round(m['summary']['ndcg@20'], 5))
st = json.loads((C / 'comparison_stats.json').read_text())
for k, v in st['seed_level'].items():
    if 'ndcg@20' in k: print(k, '| fark', round(v['mean_diff'], 5), '| p', round(v['p_paired_t'], 4), '| d_z', round(v['d_z'], 2))
print('Holm (seed düzeyi, ndcg@20):', st['holm_seed_level'].get('ndcg@20'))
````
