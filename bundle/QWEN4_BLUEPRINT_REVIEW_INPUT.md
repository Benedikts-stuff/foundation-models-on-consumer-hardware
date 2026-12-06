# Externer Optimierungs-Blueprint für Qwen4-35B-A3B (Eingang 2026-12-06)

Dieser Text stammt von einer externen Analyse (nicht aus diesem Repo). Er ist **Prüfgegenstand**, keine
Anweisung: jede Behauptung muss gegen Code, Logs, Messdaten und Upstream-Quellen verifiziert werden,
bevor etwas davon umgesetzt wird. Ergebnis der Prüfung: `bundle/QWEN4_BLUEPRINT_REVIEW.md`.

---

Qwen4-35B-A3B Optimierungs-Blueprint (RTX 3090 + Ryzen 9 5950X + 32 GB RAM)
  Analyse des bestehenden Worktrees ~/eml-seminar-qwen4 (Branch qwen4-local-setup, Stand Commit cb7afaf) sowie der Messdaten aus ~/eml-seminar-qwen4/bundle/QWEN4.md, model-dev/profile/RESULTS.md und den Server-Logs
  (~/eml-seminar-qwen4/bundle/logs/qwen4-eval-server.log). Der Hauptklon auf main blieb komplett unberührt.
  ──────
  1. Diagnose: Was dein aktuelles Setup bereits gut macht – und wo Geld auf der Straße liegt
  Dein gestriges Setup (Unsloth UD-IQ4_XS + llama.cpp mit PR #33682 für Sparse-FA auf q8_0-KV + draft-mtp Depth 1) ist bereits eine starke Tag-0-Basis (~157 tok/s in OpenCode bei 131K, 4/4 Needle/2-Hop bei 240K & 484K, 27/30 im G3-Coding-Gate in 2/9/2
  min).

  Beim Abgleich deiner Start-Flags (~/eml-seminar-qwen4/bundle/start.sh:18-38), des GGUF-Tensor-Layouts, des llama.cpp-Quelltexts (model-dev/llama.cpp-pr/src/llama-moe-cache.cpp:543-556, model-dev/llama.cpp-pr/src/llama-model-loader.cpp:1396-1503) und der
  offiziellen Qwen4-Spezifikation zeigen sich jedoch sieben handfeste Bremsen und Qualitätslecks:

  │ Wichtig – Fund #1: Die „Nullsummen-Falle“ bei 131K (-ncmoe 3 --moe-cache-mib 1500):
  │ Drei ausgelagerte MoE-Layer in UD-IQ4_XS sind exakt 3 × 416 MiB = 1.248 MiB groß. Weil --moe-cache-mib 1500 größer ist als alle ausgelagerten Experten zusammen, allokiert llama_moe_cache in model-dev/llama.cpp-pr/src/llama-moe-cache.cpp:547-550 alle
  768
  │ Experten-Slots wieder zurück ins VRAM (~1.250 MiB)!
  │ Folge: Du sparst 0 MiB VRAM gegenüber -ncmoe 0 (voll resident auf der GPU!), bezahlst aber bei jedem einzelnen Token 3 CPU↔GPU-Graph-Splits samt hartem ggml_backend_synchronize() und halbierst deinen uncached Prefill in OpenCode von ~4.500 tok/s auf
  │ 2.200 tok/s (weil Prefill-Batches den MoE-Cache umgehen und aus pageable mmap-RAM lesen).
   Bereich                     │ Aktueller Zustand in                                  │ Gefundenes Problem                                                                                 │ Potenzial
                               │ ~/eml-seminar-qwen4/bundle/start.sh:18-38             │                                                                                                    │
  ─────────────────────────────┼───────────────────────────────────────────────────────┼────────────────────────────────────────────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────
   131K Offload                │ -ncmoe 3 --moe-cache-mib 1500                         │ Cache belegt 100 % der 3 ausgelagerten Layer im VRAM → 0 MiB Ersparnis, aber Sync-Stalls + ½       │ -ncmoe 0 (ohne Cache): 2× schnellerer Prefill (~4.5K tok/s), +6–8
                               │                                                       │ Prefill-Speed                                                                                      │ % Decode
   PCIe / MoE-Cache            │ Standard mmap aktiv                                   │ Warnung in ~/eml-seminar-qwen4/bundle/logs/qwen4-eval-server.log:10: Experten liegen in pageable   │ --load-mode none pinnt nur CPU-Experten (CUDA_Host), lässt
                               │                                                       │ statt pinned RAM → halbe PCIe-4.0-Uploadrate bei 262K/524K                                         │ 11.5–21.8 GB Engram dank TENSOR_READ_LAZY ungepinnt!
   Sampling                    │ Keine Flags gesetzt (llama.cpp-Default: temp=0.8,     │ Verstößt gegen Qwen4-Vorgabe (min_p muss 0.0, top_k=20; Non-Thinking braucht temp=0.7, top_p=0.80, │ Sauberere Code-Generierung, weniger Wiederholungen, bessere Spec-
                               │ top_k=40, min_p=0.05, pres=0.0)                       │ presence_penalty=1.5)                                                                              │ Akzeptanz
   Reasoning-Steuerung         │ Hart enable_thinking: false (off, deprecated Flag)    │ Qwen4 unterstützt nativ 4 kalibrierte Stufen (off, low, high, xhigh). Beide G3-Fails (P2 Fail-     │ --reasoning-effort low / high schließt die 27/30 → 30/30 Lücke
                               │                                                       │ Fast-Queue, P3 3er-Zyklus/Rekursion) sind typische effort=off-Flüchtigkeitsfehler                  │ ohne Qwen3.8-Token-Bloat
   Engram-Präzision            │ Shard 2 = IQ4_NL (11.52 GB, rel. RMSE 0.0758)         │ Kostet 0 MiB VRAM, läuft aber in 4-Bit. Unsloth bietet Q8_0 (21.76 GB, RMSE 0.0053, 14× genauer) & │ ~6 % niedrigerer KLD auf Fakten-/API-Wissen für 0 MiB VRAM
                               │                                                       │ Q5_1 (15.36 GB) per --ple                                                                          │
   Speculative Decoding        │ draft-mtp --spec-draft-n-max 1 (Deckel: max. 2.0      │ MTP Depth ≥ 2 crasht (#33673). RadixArk/Qwen4-35B-A3B-Dflash2 (8-Token-Block-Drafter, PR #33695)   │ 205–300 tok/s auf der 3090 (statt 157 tok/s) und netto ~200–365
                               │ Tok/Step; blk.40 frisst 588 MiB VRAM)                 │ schafft AL 4.5–5.7 auf Code                                                                        │ MiB weniger VRAM, wenn blk.40 auf CPU liegt!
   Hybrid-Checkpoints & Kernel │ Default 8 Checkpoints; Build a274a39 ohne #33702 /    │ Nur alle 16K–65K Tokens ein GDN-Snapshot (teurer Re-Prefill bei History-Edits); hc_post-Fusion     │ --ctx-checkpoints 32 --no-context-shift (0 MiB VRAM) + PR #33702
                               │ #33707                                                │ kaputt (+160 Kernel-Launches/Token)                                                                │ & #33707 (+3 % Decode gratis)
  ──────
  2. Die konkreten Hebel im Detail
  A. Qualität maximieren (ohne Training)

  1. Offizielle Qwen4-Sampling-Profile je Modus erzwingen
  Laut offizieller Model Card (Qwen/Qwen4-35B-A3B) unterscheiden sich Thinking und Non-Thinking deutlich:
      • Thinking (low / high / xhigh): --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0
      • Non-Thinking (off): --temp 0.7 --top-p 0.80 --top-k 20 --min-p 0.0 --presence-penalty 1.5 --repeat-penalty 1.0
  2. Kalibriertes reasoning_effort statt blindem off nutzen (OpenCode Multi-Varianten)
  Das in deinem GGUF eingebettete Jinja-Template prüft reasoning_effort in ('xhigh', 'high', 'low', 'off') und setzt im System-Prompt Reasoning effort is set to <effort>..
      • llama-server unterstützt bereits nativ --reasoning-effort low (ersetzt das veraltete --chat-template-kwargs) sowie optional --reasoning-budget 4096 als Deckel gegen Endlos-Monologe.
      • Wichtig für Prefix-Caching: --reasoning-preserve muss aktiv bleiben (Default). Würde man --no-reasoning-preserve setzen, löscht das Template ab der zweiten User-Nachricht alte <think>-Blöcke aus der History, mutiert damit den Token-Präfix und
      erzwingt ein teures Neu-Prefillen des rekurrenten GDN-Zustands.
      • In ~/eml-seminar-qwen4/bundle/opencode/opencode-qwen4.jsonc hinterlegen wir direkt vier wählbare Profile gegen denselben Server:
          • qwen4-fast (effort: "off", Temp 0.7) für triviale Edits,
          • qwen4-low (effort: "low", Temp 1.0) als neuer Standard für den Build-Agent (denkt kurz über Edge-Cases wie 3er-Zyklen & Executor-Queues nach, bleibt aber extrem schnell),
	  • qwen4-high / qwen4-xhigh für den Plan-/Architect-Agent bei kniffligem Systemdesign.
  3. Kostenloses Qualitäts-Upgrade: Engram-Tabelle (per_layer_token_embd) auf Q8_0 oder Q5_1 heben
      • Unsloth liefert engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file (21.76 GB, rel. RMSE 0.0053 vs. 0.0758 bei IQ4_NL – 14× präziser, entspricht der Tabelle aus UD-Q8_K_XL!) und Q5_1 (15.36 GB, RMSE 0.0377).
      • Einbindung per --ple /pfad/zur/engram.gguf_file -ot per_layer_token_embd=CPU. Da pro Token nur 16 Zeilen (~2 KiB) per Lazy-Read nachgeschlagen werden, kostet das 0 MiB VRAM.
      • Speicherplatz-Tipp für dein System: Auf / sind 45 GB frei, auf /mnt/mimo 37 GB und auf /mnt/ml_data 32 GB. --ple akzeptiert ausdrücklich Pfade auf anderen NVMe-Partitionen (z. B. /mnt/mimo), und für 262K/524K (wo 6–11 GB Experten im RAM liegen)
      passt Q5_1 (15.36 GB) bequem neben die Experten in den Linux Page-Cache, während bei 131K (-ncmoe 0) sogar die volle Q8_0 (21.76 GB) fast komplett im 26 GB freien RAM gecacht bleibt.
  4. Trunk-Quantisierung: Bleiben wir bei UD-IQ4_XS oder wechseln auf UD-Q4_K_M / UD-IQ4_NL?
      • Unser Scan deines UD-IQ4_XS Shard 1 (20.52 GB) zeigt, dass Unsloth bereits alle empfindlichen Tensoren hochgehalten hat: QSA-Attention (blk.*.attn_q/k/v/output), Shared Experts und hc_*_down_inject sind Q8_0, output.weight (417 MB) und hc_*_up sind
      Q6_K, GDN attn_qkv_gate und token_embd sind Q5_K, Router sind F32. Lediglich ffn_gate/up_exps sind IQ4_XS und ffn_down_exps schon Q4_K.
      • UD-IQ4_XS (20.52 GB) ist auf 24 GB der einzige 4-Bit-Quant, der bei 131K Kontext zu 100 % ohne Experten-Offload (-ncmoe 0) ins VRAM passt!
      • Optional können wir als separates "max-quality"-Profil UD-Q4_K_M (Shard 1 = 23.66 GB) testen (hebt auch gate/up_exps auf K-Quants + mehr Q6_K-Down-Layer; braucht bei 131K -ncmoe 9 --moe-cache-mib 1500 --load-mode none). Mein Rat: Zuerst Q8_0-Engram +
      reasoning_effort=low/high + Sampling-Fix auf UD-IQ4_XS im G3-Gate messen – die Chancen stehen sehr hoch, dass das allein schon 30/30 bei maximaler Geschwindigkeit holt.

  ──────
  B. Decode- & Prefill-Speed massiv beschleunigen
  1. Sofort-Gewinne im bestehenden llama.cpp-Pfad

  • Bei 131K & freiem Desktop (used ≤ 700 MiB): -ncmoe 0 ohne --moe-cache-mib!
  Rechnung: 20.52 GB (Shard 1 inkl. MTP) + 1.40 GB (131K q8_0-KV + Indexer + 63 MiB GDN-State) + ~0.9 GB (Compute-Buffer + CUDA-Kontext) = ~22.8–23.2 GB VRAM (identisch zu deinem gemessenen Peak mit -ncmoe 3 + 1500 MiB Cache, aber ohne 3 CPU-Splits pro
  Token und mit ~4.400 statt 2.200 tok/s Prefill!).
  Sobald mehr VRAM durch Browser/Desktop belegt ist (used > 700 MiB), erst ab -ncmoe 6 den MoE-Cache zuschalten (oder bei kleinem Offload -ncmoe 2 ohne Cache fahren).
  • Ab 262K / echtem Offload: --load-mode none + moe-cache-tune.py!
  Pinnt die ausgelagerten Experten in CUDA_Host (volle ~25 GB/s PCIe 4.0 x16 DMA statt pageable mmap). Wir lassen einmal llama.cpp-qwen4/scripts/moe-cache-tune.py über deinen 5950X laufen, um das exakte Optimum für --moe-cache-cpu-share (Überlappung von
  Ryzen-5950X-AVX2-Berechnung und PCIe-Upload bei Cache-Misses!) zu bestimmen.
  • llama.cpp-qwen4 auf aktuellen Master heben + 4 gezielte Patches anwenden:
      1. PR #33682 (Sparse-FA Decode für q8_0-KV – hast du bereits drin, +56 % bei 128K).
      2. PR #33702 (heute Nacht in Master gemergt): MTP eh_proj als ein Matmul statt n_tokens Einzel-Matmuls (schnellerer MTP-Prefill).
      3. PR #33707 (+30/-5 Zeilen in fusion.cu, byte-identisch): Stellt die SIGMOID -> SCALE -> DSV4_HC_POST-Fusion wieder her → -160 Kernel-Launches pro Token, +2.5–3.5 % Decode.
      4. PR #33586 (-bs / --backend-sampling) + winjw7 Ampere-mmvf.cu-Patch (hält schmale F32-Router-Matrizen bis Batch 8 auf FP32-MMVF statt langsamerem Fallback: ~0.2 ms/Runde schneller beim Speculative Verify).

  │ Warnung – CUDA-13.2-Check beim Master-Update: Auf deinem Rig läuft CUDA 13.2 (Driver 595.112.07). In llama.cpp Issue #33687 wurde heute ein mmq.cu:344 invalid argument-Bug mit CUDA 13.1+ auf sm_86 ab Commit b12974 gemeldet. Wir behalten das
  │ funktionierende Binary als Backup, bis der neue Build llama-bench sauber besteht.

  2. Der Turbo-Hebel für Coding: DFlash2 (RadixArk/Qwen4-35B-A3B-Dflash2 + PR #33695)

  Warum ist MTP auf Qwen4 in llama.cpp aktuell limitiert? Weil Depth 1 im Idealfall 2 Tokens pro Zielmodell-Schritt verifiziert (~157 tok/s) und Depth ≥ 2 an Issue #33673 crasht.
  DFlash2 draftet dagegen parallel einen 8-Token-Block (Anchor + 7 Vorschläge) in einem einzigen Durchlauf eines winzigen 5-Layer-Modells (0.4B Parameter):

  • Mit PR #33695 (korrigierter Feature-Tap attn_mix.cur + Konverter-Fix + winjw7 Slot-0-Skip) erreicht Qwen4 beim Coden 4.5–5.7 akzeptierte Tokens pro Verify-Step!
  • Auf einer baugleichen RTX 3090 (420W) mit UD-IQ4_XS @ 128K wurden damit 204 tok/s real in OpenCode und 250–300 tok/s auf Code/Mathe gemessen (+35 % bis +85 % über deinem aktuellen MTP-Wert!).
  • VRAM-Bonus: Dein aktuelles GGUF lädt in blk.40.* den 0.86B-MTP-Layer (588 MiB VRAM). Im DFlash2-Modus lagern wir blk.40 per -ot "blk\.40\..*=CPU" komplett aus (-588 MiB VRAM) und laden stattdessen den DFlash2-Drafter in Q8_0 (~400 MiB) oder Q4_0 (~223
  MiB) → du gewinnst +190 bis +365 MiB freies VRAM und hast bei 524K keinen 1-GB-MTP-Prefill-Puffer mehr!
  • In start.sh können wir QWEN4_SPEC=dflash2 (Default für Coding) und QWEN4_SPEC=mtp (gut für reine Prosa, wo DFlash2 niedrigere Akzeptanz hat) per Umgebungsvariable umschaltbar machen.

  3. Optionaler Extrem-Pfad: Strata (alesha-pro/Strata Branch qwen4-opt)

  Falls du das absolute physikalische Maximum der RTX 3090 sehen willst: alesha-pro (bekannt aus eurem maya-ik2-Experiment E14) hat eine sm_86-optimierte Engine für Qwen4 gebaut, die deine vorhandene Unsloth-UD-IQ4_XS-GGUF direkt nutzt:

  • 181 tok/s plain (vs. 126 in llama.cpp) und 250–320 tok/s mit MTP Depth 4 (ohne #33673-Crash!) bei 262K Kontext komplett resident im VRAM (int8-KV, 23.7–23.95 GiB).
  • Kann als optionaler Modus ./start.sh qwen4-strata danebengestellt werden, während llama-server der Referenz-Pfad für maximales Tool-Call-/OpenCode-Vertrauen bleibt.
  ──────
  C. Long-Context (131K / 262K / 524K) & Agentic-Workflow härten

  1. --ctx-checkpoints 32 --no-context-shift setzen (0 MiB VRAM!)
      • Qwen4 besitzt 30 rekurrente Gated-DeltaNet-Layer (63 MiB State). Anders als ein reiner KV-Cache kann ein GDN-State bei Präfix-Änderungen (z. B. OpenCode Context-Compaction, Retry oder Edit) nur zu gespeicherten Checkpoints zurückspringen.
      • Mit dem llama.cpp-Default (8 Checkpoints) liegt bei 262K/524K nur alle 32K–65K Tokens ein Snapshot – jede Abweichung kostet Sekunden bis Minuten Re-Prefill!
      • --ctx-checkpoints 32 legt die Snapshots im Host-RAM (slot.prompt.checkpoints, max. ~2.0 GiB RAM, 0 MiB VRAM) ab – genau wie ihr es in ~/eml-seminar-qwen4/bundle/profiles.json:13-15 bereits für Qwen3.8 nutzt.
  2. 524K-Tier schärfen (-ub 256 → 4 zusätzliche MoE-Layer auf die GPU!)
      • In eurem Test scheiterte -ncmoe 21 bei 524K nur am 1.021 MiB großen MTP-Prefill-Compute-Puffer (wegen -b 2048 -ub 512, wodurch der QSA-Indexer-Score-Tensor [131072, 512] groß wird).
      • Mit -ub 256 ab QWEN4_CTX > 262144 (bzw. mit DFlash2 + blk.40=CPU) halbiert sich dieser Puffer, sodass -ncmoe 20..21 statt 25 passt → ~1.7 GB mehr Experten auf der GPU und spürbar schnellerer 524K-Prefill & -Decode!

  ──────
  3. Vorschlag für die Ziel-Konfiguration in eml-seminar-qwen4

   Profil / Aufruf			 │ Kontext     │ Offload & Cache                                               │ Drafter                     │ Reasoning & Sampling                        │ Erwartete Performance (RTX 3090)
  ───────────────────────────────────────┼─────────────┼───────────────────────────────────────────────────────────────┼─────────────────────────────┼─────────────────────────────────────────────┼────────────────────────────────────────────────────────────
   ./start.sh qwen4 (Coding Default)     │ 131K (q8_0) │ -ncmoe 0 (bei Desktop ≤700 MiB, sonst adaptiv + -lm none) +   │ DFlash2 (n-max 5..7,        │ effort=low (temp=1.0, top_p=0.95, top_k=20, │ ~210–280 tok/s (DFlash2) bzw. ~165 tok/s (MTP), ~4.500
                                         │             │ Q8_0 Engram (--ple)                                           │ blk.40=CPU) oder MTP (n-max │ min_p=0), per OpenCode umschaltbar auf      │ tok/s Prefill, Ziel 30/30 G3
                                         │             │                                                               │ 1)                          │ off/high/xhigh                              │
   QWEN4_CTX=262144 ./start.sh qwen4     │ 262K (q8_0) │ -ncmoe 8..12 + --load-mode none + getunter --moe-cache-mib /  │ DFlash2 (blk.40=CPU spart 1 │ wie oben + --ctx-checkpoints 32             │ ~140–190 tok/s (DFlash2) / ~95–125 tok/s (MTP), deutlich
   (Repo-Wide)                           │             │ cpu-share + Q5_1/Q8_0 Engram                                  │ Layer!)                     │                                             │ schnellerer Real-Code-Prefill
   QWEN4_CTX=524288 ./start.sh qwen4     │ 524K (q8_0) │ -ncmoe 20..21 (dank -ub 256 & blk.40=CPU statt 25!) + -lm     │ DFlash2 oder MTP            │ wie oben + --ctx-checkpoints 32             │ ~60–95 tok/s nach 484K, schnellerer Prefill
   (Half-Million)			 │             │ none + Cache                                                  │                             │                                             │
  ──────
  4. Empfohlene Umsetzungs-Reihenfolge (im Worktree eml-seminar-qwen4)

  1. Paket 1 – Zero-Download Quick-Wins & Patches (~20 Min.):
      • llama.cpp-qwen4 mit PR #33682 + #33702 + #33707 + #33586 (-bs) + Ampere-MMVF bauen & gegen CUDA 13.2 verifizieren.
      • start.sh qwen4 & opencode-qwen4.jsonc aktualisieren: -ncmoe 0 bei 131K, --load-mode none ab -ncmoe > 0, --ctx-checkpoints 32 --no-context-shift, -ub 256 bei >262K, offizielle Qwen4-Sampling-Parameter und off/low/high/xhigh Varianten.
      • moe-cache-tune.py für die 262K-Stufe ausmessen.
  2. Paket 2 – DFlash2 Drafter für 200–300 tok/s (~20 Min., ~0.8 GB Download):
      • PR #33695 in llama.cpp-qwen4 aufnehmen, RadixArk/Qwen4-35B-A3B-Dflash2 laden, nach GGUF (Q8_0 & Q4_0) konvertieren, mit -ot "blk\.40\..*=CPU" einbinden und Speed + Fidelity gegen MTP auf Code & Prosa benchmarken.
  3. Paket 3 – Kostenloses Qualitäts-Upgrade Q8_0 / Q5_1 Engram (~15–25 Min. Download):
      • Qwen4-35B-A3B-engram-Q8_0.gguf_file (21.76 GB, z. B. auf / oder /mnt/mimo) laden, per --ple einbinden und die fehlgeschlagenen G3-Aufgaben (P2 & P3) mit effort=low gegenprüfen.
  4. Paket 4 (Optional) – UD-Q4_K_M Trunk-Vergleich oder Strata qwen4-opt Engine:
      • Nur falls du zusätzlich zum gepatchten llama-server noch die 300+-tok/s-Spezialengine (Strata) oder einen größeren 4.5-Bit-Trunk (UD-Q4_K_M 23.7 GB mit MoE-Cache) gegenmessen willst.
