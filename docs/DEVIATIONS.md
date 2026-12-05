# Deviations from PROTOCOL.md v1.1

| ID | Date | What changed | Reason | Effect |
|---|---|---|---|---|
| D1 | 2026-12-05 | AutoGluon and FLAML train on at most 750,000 sampled rows (protocol: 1,500,000). Candidate AutoML fits that are not selected are deleted from memory and disk after selection. | The Colab runtime (12.7 GB RAM) crashed while AutoGluon trained its second candidate on dengue 2010-2024; about 4.5 GB is taken by the dataset, and AutoGluon warned of insufficient memory. | Applies to every AutoML run in every dataset. Other trained models keep 1,500,000 rows, so AutoML has half their training budget; results are reported with this caveat. No completed result is affected (no AutoML result had been written). |
| D2 | 2026-12-05 | LSTM and TCN run only on a GPU runtime; on a CPU runtime they are skipped and run later in a GPU session. | Free Colab could not allocate a GPU after the first sessions. | Order of execution only; the models and protocol are unchanged. |
