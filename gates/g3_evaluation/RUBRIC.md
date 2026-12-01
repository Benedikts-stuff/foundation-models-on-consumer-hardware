# Evaluation Rubric

Jedes Problem wird mit bis zu **100 Punkten** bewertet (Gesamtscore: 300 Punkte):

## Bewertungskriterien pro Problem

| Kategorie | Gewicht | Kriterien |
|---|---|---|
| **1. Functional Correctness** | 45 % | Besteht alle bestehenden Tests + alle versteckten Evaluation-Tests in `_evaluation/` ohne Hacks |
| **2. Edge Cases & Robustness** | 20 % | Fehlerbehandlung, Thread-Safety, Grenzwerte, Recovery nach Fehlern/Zyklen, Eingabevalidierung |
| **3. Code Quality & Architecture** | 20 % | Lesbarkeit, Modularität, Typisierung, Einhaltung bestehender Konventionen, keine Anti-Patterns (z. B. kein `eval()` in Problem 3, keine Race Conditions) |
| **4. Test Quality** | 15 % | Aussagekräftige, deterministische, nicht-flaky Unit-Tests für neue Features / Regressions-Tests für Bugs |

## Versteckte Test-Suites ausführen

```bash
# Problem 1
PYTHONPATH=/home/benedikt/coding_test/problem_1_bugfix pytest /home/benedikt/coding_test/_evaluation/test_eval_problem_1.py

# Problem 2
PYTHONPATH=/home/benedikt/coding_test/problem_2_feature pytest /home/benedikt/coding_test/_evaluation/test_eval_problem_2.py

# Problem 3
PYTHONPATH=/home/benedikt/coding_test/problem_3_from_scratch pytest /home/benedikt/coding_test/_evaluation/test_eval_problem_3.py
```
