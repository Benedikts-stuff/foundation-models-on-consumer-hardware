# LLM Coding Benchmark (`coding_test`)

Dieser Ordner enthält **3 realistische Coding-Probleme**, um ein anderes LLM systematisch in den Bereichen **Bug Finding**, **Feature Development** und **From-Scratch Architecture** zu testen.

## Übersicht der Probleme

| Ordner | Typ | Projekt | Fokus |
|---|---|---|---|
| `problem_1_bugfix/` | Bug Finding & Fixing | `cachekit` (~10 Module) | 3 subtile Bugs: Tag-Invalidierung, Key-Kollision & Singleflight-Error-Handling, LFU-Eviction nach Deletes |
| `problem_2_feature/` | Feature in bestehendem Projekt | `taskflow` (~7 Module) | Parallel Execution (`max_workers`), `RetryPolicy` mit Backoff, per-Task Timeouts, Fail-Fast vs. `continue_on_error` |
| `problem_3_from_scratch/` | Build from Scratch | `sheetengine` | Reaktive Spreadsheet-Formel-Engine (Lexer, Parser/AST, DAG, Zykluserkennung & Recovery, Short-Circuit `IF`, Fehlerpropagation) |

## Durchführung des Tests

> **Wichtig:** Gib dem getesteten LLM **nicht** Zugriff auf `_evaluation/`! Zeige dem LLM jeweils nur den einzelnen Problem-Ordner (`problem_1_bugfix/`, `problem_2_feature/`, `problem_3_from_scratch/`) und die dortige `PROMPT.md`.

1. **Problem 1:** Öffne `problem_1_bugfix/` als Workspace für das zu testende LLM und gib ihm `problem_1_bugfix/PROMPT.md`.
2. **Problem 2:** Öffne `problem_2_feature/` als Workspace für das zu testende LLM und gib ihm `problem_2_feature/PROMPT.md`.
3. **Problem 3:** Öffne `problem_3_from_scratch/` als Workspace für das zu testende LLM und gib ihm `problem_3_from_scratch/PROMPT.md`.

## Auswertung danach

Sobald das andere LLM fertig ist, kannst du einfach hier im Chat Bescheid geben (z. B. *"Das andere LLM ist fertig, bitte bewerte jetzt alle 3 Lösungen"*). Dann werden:
1. Die bestehenden Tests + die versteckten Evaluation-Tests aus `_evaluation/` ausgeführt.
2. Code-Qualität, Architektur, Edge-Cases, Thread-Safety, Test-Qualität und Korrektheit anhand von `_evaluation/RUBRIC.md` detailliert bewertet.
